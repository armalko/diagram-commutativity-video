"""Dynamic program for expected cross-path conflicts, ignoring lost targets if desired."""
import torch
from commtrack.paths import MomentPlan


class ConflictPlan(MomentPlan):
    """Distinct uniform paths, same endpoint weights as the DFS comparisons.

    B_jk = 1 when j and k are conflicting outcomes. For a path product P
    calculate E[P] and E[P B P^T]. The independence identity subtracts the
    diagonal (identical paths) in closed form. For soft maps this penalises
    entropy too, even when two distributions agree. This is NOT a metric.
    """
    def __init__(self,g,device="cpu",partial=True,dtype=torch.float32):
        super().__init__(g,device,'matched',dtype=dtype)
        self.partial=partial
        self.coefficients={}
        for s,out,edge,idx,w,coeff in self.steps:
            ends=[t for t in range(s+1,g.n) if g.count[s][t]]
            weights=[]
            for t in ends:
                n=g.count[s][t]
                checks=len(g.dfs.get((s,t),[]))
                weights.append([checks*n/(n-1),checks/(n-1)] if n>1 else [0.,0.])
            self.coefficients[s]=torch.tensor(weights,dtype=dtype,device=device)
        self.mults=sum(3*len(out)*w.shape[1] for s,out,edge,idx,w,coeff in self.steps)

    def __call__(self,kernels,n_src):
        if self.count==0:
            return kernels.sum()*0
        b,_,k,_=kernels.shape
        # Dropping bottom leaves substochastic transition matrices. As bottom
        # is absorbing, the real block of a product is the product of its blocks.
        if self.partial:
            kernels=kernels[:,:,:-1,:-1]
            k-=1
        I=torch.eye(k,dtype=kernels.dtype,device=kernels.device)[None,None].expand(b,1,k,k)
        B=1-I
        M={}; H={}; rows=[]
        for s,out,edge,idx,w,_ in self.steps:
            A=kernels.index_select(1,edge)[:,None]
            mu=torch.cat([I]+[M[v] for v in out if v in M],1).index_select(1,idx).reshape(b,-1,len(out),k,k)
            h=torch.cat([B]+[H[v] for v in out if v in H],1).index_select(1,idx).reshape_as(mu)
            M[s]=((A@mu)*w).sum(2)
            H[s]=((A@h@A.transpose(-1,-2))*w).sum(2)
            # tr(M B M^T) = sum_i[(sum_j M_ij)^2 - sum_j M_ij^2]
            independent=(M[s].sum(-1).square()-M[s].square().sum(-1)).sum(-1)
            same=H[s].diagonal(dim1=-2,dim2=-1).sum(-1)
            factors=self.coefficients[s]
            rows.append((independent*factors[:,0]-same*factors[:,1]).sum(-1)/n_src[:,s].clamp_min(1))
        return torch.stack(rows).sum(0).mean()/self.count
