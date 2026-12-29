"""Dense pair moments, exact in real arithmetic. Float64 recommended.

L[i] contains the sums of X'X, X'Y and Y'Y over represented path pairs.
For votes only the middle block and its stopped-prefix derivative are needed.
"""
import torch

def evaluate(plan,edges,sizes=None,votes=False):
    if edges.ndim!=4 or edges.shape[1]!=plan.E or edges.shape[-1]!=edges.shape[-2]:
        raise ValueError('edge matrix dimensions')
    b,_,k,_=edges.shape
    if not votes and (sizes is None or sizes.shape!=(b,plan.n)):
        raise ValueError('need per-frame sizes')
    def ids(seq):
        return torch.as_tensor(seq,device=edges.device,dtype=torch.long)
    unit=torch.eye(k,device=edges.device,dtype=edges.dtype)
    total=edges.sum()*0
    if not plan.count:
        return total
    depth=1 if votes else 3
    data=edges.new_zeros(b,0,depth,k,k)
    birth=unit[None,None,None].expand(b,1,depth,k,k)
    for u,layer in enumerate(plan.layers):
        start=birth if votes else birth/sizes[:,u,None,None,None,None].clamp_min(1)
        data=torch.cat([data,start],dim=1)
        if layer.accept:
            closed=data.index_select(1,ids(layer.accept)).diagonal(dim1=-2,dim2=-1).sum((0,1,3))
            if votes:
                total=total+closed[0]
            else:
                total=total+closed[0]+closed[2]-2*closed[1]
        dest=edges.new_zeros(b,layer.size,depth,k,k)
        if layer.size:
            mats=torch.cat((unit[None,None].expand(b,1,k,k),edges.index_select(1,ids(layer.outgoing))),dim=1)
            a=mats.index_select(1,ids(layer.left))
            z=mats.index_select(1,ids(layer.right))
            src=data.index_select(1,ids(layer.parent))
            if votes:
                common=torch.as_tensor(layer.common,dtype=torch.bool,device=edges.device)
                src=torch.where(common[None,:,None,None,None],src.detach(),src)
                left,right=a[:,:,None],z[:,:,None]
            else:
                left,right=torch.stack((a,a,z),dim=2),torch.stack((a,z,z),dim=2)
            moved=left.transpose(-1,-2) @ src @ right
            dest=dest.index_add(1,ids(layer.child),moved)
        data=dest
    return total if votes else total/(b*plan.count)

def branch_votes(plan,observed):
    with torch.enable_grad():
        unit=torch.ones((1,plan.E,1,1),dtype=torch.float64,requires_grad=True)
        raw=torch.autograd.grad(evaluate(plan,unit,votes=True),unit)[0]
        counts=raw.reshape(-1).round().long().to(observed.device)
        x=observed.detach().requires_grad_()
        num=torch.autograd.grad(evaluate(plan,x,votes=True),x)[0]
        return num/counts.clamp_min(1)[None,:,None,None],counts
