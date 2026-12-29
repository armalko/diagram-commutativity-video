"""Quadratic DFS loss and branch scores for bounded sets of pending destinations.

See FRONTIER.md. A dense float64 reference, designed to test the recurrence.
Inputs are square matrices in the same order as the supplied edges.
"""
import torch

def trace(x):
    return x.diagonal(dim1=-2,dim2=-1).sum(-1)

def evaluate(plan, edges, sizes=None, votes=False):
    if edges.ndim!=4 or edges.shape[1]!=plan.E or edges.shape[-1]!=edges.shape[-2]:
        raise ValueError('edge matrix dimensions')
    b,_,k,_=edges.shape
    if not votes and (sizes is None or sizes.shape!=(b,plan.n)):
        raise ValueError('need per-frame sizes')
    def ids(a):
        return torch.as_tensor(a,device=edges.device,dtype=torch.long)
    unit=torch.eye(k,device=edges.device,dtype=edges.dtype)
    total=edges.sum()*0.
    if not plan.count:
        return total
    groups={}
    for u,layer in enumerate(plan.layers):
        if not layer:
            continue
        old={a.old:groups.pop(a.old) for a in layer if not a.birth}
        tx=torch.cat([unit[None,None].expand(b,1,k,k),
                      edges.index_select(1,ids(plan.indices[u]))],dim=1)
        for a in layer:
            i=a.first
            if a.birth:
                # All outgoing edges of a new source are distinct.
                A=tx[:,1:]
                G=A[:,:,None].transpose(-1,-2) @ A[:,None,:]
                if not votes:
                    G=G/sizes[:,u,None,None,None,None].clamp_min(1)
                H=torch.zeros_like(G)
                if not votes:
                    J=G.new_zeros((b,len(a.new),*G.shape[1:]))
                    Q=G.new_zeros((b,len(a.new)))
            else:
                G,H,*rest=old[a.old]
                if not votes:
                    J,Q=rest
                if a.checks:
                    dot=trace(H[:,i,i]).sum()
                    if votes:
                        total=total+dot
                    else:
                        total=total+trace(J[:,i,i,i]).sum()-2*dot+Q[:,i].sum()
                if not a.new:
                    continue
                p,h,q=ids(a.parent),ids(a.transform),ids(a.prior)
                l,f=ids(a.loser),ids(a.loser_transform)
                exists=ids(a.present).to(edges.dtype)
                tie=ids(a.collision).to(edges.dtype)
                A=tx.index_select(1,h)
                B=tx.index_select(1,f)
                left=A[:,:,None].transpose(-1,-2)
                right=A[:,None,:]
                if votes:
                    # Gradients stop at the last common prefix. The diagonal
                    # is never scored as a comparison to oneself.
                    diag=torch.eye(len(a.old),device=edges.device,dtype=torch.bool)
                    G=torch.where(diag[None,:,:,None,None],G.detach(),G)
                G1=left @ G[:,p[:,None],p[None,:]] @ right
                keep=H[:,p[:,None],q[None,:]]*exists[None,None,:,None,None]
                extra=(G[:,p[:,None],l[None,:]] @ B[:,None,:])*tie[None,None,:,None,None]
                H=left @ (keep+extra)
                if not votes:
                    # J[:,r,i,j] weights the winner cross-product by the
                    # number of losers at r, which may differ across sources.
                    oldJ=J[:,q[:,None,None],p[None,:,None],p[None,None,:]]
                    J=(left[:,None] @ oldJ @ right[:,None])*exists[None,:,None,None,None,None]
                    J=J+G1[:,None]*tie[None,:,None,None,None,None]
                    Q=Q[:,q]*exists+trace(B.transpose(-1,-2) @ G[:,l,l] @ B)*tie
                G=G1
            value=(G,H) if votes else (G,H,J,Q)
            if a.new in groups:
                value=tuple(x+y for x,y in zip(groups[a.new],value))
            groups[a.new]=value
    assert not groups
    return total if votes else total/(b*plan.count)

def branch_votes(plan, observed):
    with torch.enable_grad():
        unit=torch.ones(1,plan.E,1,1,dtype=torch.float64,requires_grad=True)
        count=torch.autograd.grad(evaluate(plan,unit,votes=True),unit)[0]
        counts=count.reshape(-1).round().long().to(observed.device)
        x=observed.detach().requires_grad_()
        num=torch.autograd.grad(evaluate(plan,x,votes=True),x)[0]
        return num/counts.clamp_min(1)[None,:,None,None],counts
