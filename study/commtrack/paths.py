"""Differentiable path products. Input [batch, edge, k+1, k+1] row kernels."""
import torch


def ids(v, device):
    return torch.as_tensor(v, dtype=torch.long, device=device)


class PathPlan:
    """Prefix-sharing evaluation of a static list of path comparisons.

    Each distinct length > 1 prefix costs one matrix multiplication. Kernels
    are stacked in groups of equal path length so evaluations are vectorised.
    No multiplication by an identity is required for one-edge paths.
    """
    def __init__(self, graph, checks, device="cpu"):
        # Intern prefixes by hop count. DFS and Monte Carlo use the same code.
        levels = [{}, {(i,):i for i in range(graph.E)}]
        pairs, starts = [], []
        for (s,t), block in checks.items():
            for p,q in block:
                for path in (p,q):
                    for length in range(2,len(path)+1):
                        if len(levels)<=length:
                            levels.append({})
                        layer=levels[length]
                        layer.setdefault(path[:length],len(layer))
                pairs.append((p,q))
                starts.append(s)
        self.count=len(pairs)
        self.mults=sum(map(len,levels[2:]))
        self.levels=[]
        offsets=[0,0]
        for length in range(2,len(levels)):
            offsets.append(offsets[-1]+len(levels[length-1]))
            pp = [levels[length-1][p[:-1]] for p in levels[length]]
            ee = [p[-1] for p in levels[length]]
            self.levels.append((ids(pp, device),ids(ee, device)))
        def index(p):
            return offsets[len(p)]+levels[len(p)][p]
        self.left=ids([index(p) for p,q in pairs],device)
        self.right=ids([index(q) for p,q in pairs],device)
        self.starts=ids(starts,device)

    def products(self,kernels):
        out=[kernels]
        for pidx,eidx in self.levels:
            out.append(out[-1].index_select(1,pidx) @ kernels.index_select(1,eidx))
        return torch.cat(out,dim=1) if len(out)>1 else kernels

    def residuals(self,kernels,n_src):
        products=self.products(kernels)
        diff=products.index_select(1,self.left)-products.index_select(1,self.right)
        # Padding and the last row always map to bottom on both sides.
        return diff.square().sum(dim=(-2,-1))/n_src.index_select(1,self.starts).clamp_min(1)

    def __call__(self,kernels,n_src):
        if not self.count:
            return kernels.sum()*0
        return self.residuals(kernels,n_src).mean()


class MomentPlan:
    """Exact conditional expectation of the sampled squared path loss on a DAG.

    Work backwards with M = E[P] and V = E[(P-M)(P-M)^T] over uniform
    paths to each destination. Conditional on first edge e, the suffix
    is uniform. Group nodes by distance between endpoint indices for batching.
    For the training graph, the number of operations is polynomial in V and E.
    No all-path enumeration. Uses centered covariance to avoid cancellation.
    """
    def __init__(self,g,device="cpu",weighting="matched",dtype=torch.float32):
        if weighting not in ("matched", "all"):
            raise ValueError(weighting)
        self.count=sum(map(len,g.dfs.values())) if weighting=="matched" else g.all_pairs
        self.mults=0
        self.steps=[]
        self.n=g.n
        # Vectorise over destinations for each fixed start in reverse order.
        # Each stored M[s] has a slot for every reachable t>s. Row zero of
        # the concatenated lookup contains the identity for an empty suffix.
        reachable=[[t for t in range(s+1,g.n) if g.count[s][t]] for s in range(g.n)]
        for s in range(g.n-1,-1,-1):
            out=g.adj[s]
            ends=reachable[s]
            if not ends:
                continue
            slots={}
            offset=1
            for v in out:
                for t in reachable[v]:
                    slots[v,t]=offset
                    offset+=1
            # Lists padded to outdegree with zero mass on absent branches.
            suffix=[]; weights=[]; coeff=[]
            for t in ends:
                N=g.count[s][t]
                suffix.append([slots.get((v,t),0) for v in out])
                weights.append([g.count[v][t]/N for v in out])
                pairs=len(g.dfs.get((s,t),[])) if weighting=="matched" else N*(N-1)//2
                # Sample DISTINCT paths rather than two draws with replacement.
                coeff.append(2*N*pairs/(N-1) if pairs else 0.)
            edges=[g.idx[s,v] for v in out]
            self.steps.append((s,out,ids(edges,device),ids(suffix,device).flatten(),
                               torch.tensor(weights,device=device,dtype=dtype)[None,:,:,None,None],
                               torch.tensor(coeff,device=device,dtype=dtype)[None,:]))
            self.mults+=4*len(out)*len(ends)  # includes zero-mass padded branches

    def __call__(self,kernels,n_src):
        if not self.count:
            return kernels.sum()*0
        b,_,k,_=kernels.shape
        eye=torch.eye(k,device=kernels.device,dtype=kernels.dtype)[None,None].expand(b,1,k,k)
        zero=torch.zeros_like(eye)
        means={}; cov={}; losses=[]
        for s,out,edge,idx,w,coeff in self.steps:
            e=kernels.index_select(1,edge)[:,None]
            lookup=torch.cat([eye]+[means[v] for v in out if v in means],dim=1)
            vlookup=torch.cat([zero]+[cov[v] for v in out if v in cov],dim=1)
            child=lookup.index_select(1,idx).reshape(b,-1,len(out),k,k)
            child_cov=vlookup.index_select(1,idx).reshape_as(child)
            W=w.to(kernels.dtype)
            component=e @ child
            mean=(component*W).sum(2)
            delta=component-mean.unsqueeze(2)
            var=((e @ child_cov @ e.transpose(-1,-2) + delta @ delta.transpose(-1,-2))*W).sum(2)
            means[s],cov[s]=mean,var
            trace=var.diagonal(dim1=-2,dim2=-1).sum(-1)
            losses.append((trace*coeff.to(kernels.dtype)).sum(-1)/n_src[:,s].clamp_min(1))
        return torch.stack(losses).sum(0).mean()/self.count
