"""Differentiable serial and parallel implementations of the exact lag-graph DFS loss."""
import torch
from lag_plan import LagPlan

def scan_blocks(a,d):
    """Inclusive prefix states X_i = D_i + A_i^T X_{i-1} A_i, X_-1=0.
    The associative operation is composition of affine maps on matrices.
    O(B) matrix products and O(log B) sequential levels for B blocks.
    """
    n=d.shape[1]
    if n==1:
        return d
    half=n//2
    left=a[:,:2*half:2]
    right=a[:,1::2]
    aa=left@right
    dd=d[:,1::2]+right.transpose(-1,-2)@d[:,:2*half:2]@right
    odd=scan_blocks(aa,dd)
    rest=a[:,2::2]
    if rest.size(1):
        after=d[:,2::2]+rest.transpose(-1,-2)@odd[:,:rest.shape[1]]@rest
        even=torch.cat((d[:,:1],after),dim=1)
    else:
        even=d[:,:1]
    z=torch.stack((even[:,:half],odd),dim=2).flatten(1,2)
    return z if n%2==0 else torch.cat((z,even[:,-1:]),dim=1)

class LagLoss:
    def __init__(self,n,gaps=(2,3,5),device='cpu',parallel=False):
        self.lag=LagPlan(n,gaps)
        self.parallel=parallel
        self.count=self.lag.count
        self.index={h:torch.as_tensor(ix,device=device,dtype=torch.long) for h,ix in self.lag.by_gap.items()}
        # Number of products, including padded work for the parallel scan.
        p=set()
        for pair in self.lag.templates:
            for word in pair:
                p.update(word[:i] for i in range(2,len(word)+1))
        self.mults=sum(n-sum(w) for w in p)+sum(n-sum(w) for w,_ in self.lag.templates)
        L,m=self.lag.limit,self.lag.m
        if parallel:
            q=(L+m-1)//m
            while q>1:
                self.mults+=m*(3*(q//2)+2*((q-1)//2))
                q//=2
        else:
            self.mults+=2*max(L-m,0)
    def __call__(self,kernels,n_src):
        if not self.count:
            return kernels.sum()*0
        g=self.lag
        L,m=g.limit,g.m
        B,E,H,_=kernels.shape
        k=H-1
        prec={(h,):kernels.index_select(1,ix) for h,ix in self.index.items()}
        def product(word):
            if word not in prec:
                prec[word]=product(word[:-1])[:,:g.n-sum(word)] @ prec[(word[-1],)][:,sum(word[:-1]):]
            return prec[word]
        eye=torch.eye(k,device=kernels.device,dtype=kernels.dtype)
        d=eye[None,None]/n_src[:,:L,None,None].clamp_min(1)
        base=prec[(m,)][:,:,:k,:k]
        if L<=m:
            W=d
        elif self.parallel:
            pad=(-L)%m
            zeros=base.new_zeros((B,m,k,k))
            a=torch.cat((zeros,base[:,:L-m],zeros[:,:pad]),dim=1)
            dd=torch.cat((d,zeros[:,:pad]),dim=1)
            W=scan_blocks(a.reshape(B,-1,m,k,k),dd.reshape(B,-1,m,k,k)).flatten(1,2)[:,:L]
        else:
            rows=[d[:,:m]]
            for i in range(m,L,m):
                w=min(m,L-i)
                c=base[:,i-m:i-m+w]
                rows.append(d[:,i:i+w]+c.transpose(-1,-2)@rows[-1][:,:w]@c)
            W=torch.cat(rows,dim=1)
        terms=[]
        for p,q in g.templates:
            diff=(product(p)-product(q))[:,:,:k,:]
            terms.append(((W[:,:diff.shape[1]]@diff)*diff).sum())
        return torch.stack(terms).sum()/(B*self.count)
