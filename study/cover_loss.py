"""Reference arithmetic for the path-cover schedule. Inputs are batched."""
import torch


def objective(plan,A,weights,cross=False):
    """Sum raw checks across the batch. Stop shared-prefix gradients for votes."""
    if A.ndim!=4 or A.shape[1]!=plan.E or A.shape[2]!=A.shape[3]:
        raise ValueError('Expected (batch,edges,k,k)')
    if weights.shape!=(len(A),plan.n):
        raise ValueError('Expected (batch,vertices) weights')
    unit=torch.eye(A.shape[-1],dtype=A.dtype,device=A.device)[None,:,:]
    ans=A.sum()*0.
    for tree in plan.trees:
        r=tree.root
        W={r:weights[:,r,None,None]*unit}
        for x in tree.order[1:]:
            R=A[:,tree.via[x]]
            if cross:
                R=R.detach()
            z=R.transpose(-1,-2)@(W[tree.parent[x]]@R)
            if tree.owner[x]==r:
                z=z+weights[:,x,None,None]*unit
            W[x]=z
        vals={}
        def val(i):
            return A[:,i] if i<plan.E else unit if i==plan.E else vals[i]
        for i,(a,b) in enumerate(tree.products,plan.E+1):
            vals[i]=val(a)@val(b)
        for z,a,b in tree.queries:
            if cross:
                ans=ans+(val(a)*(W[z]@val(b))).sum()
            else:
                delta=val(a)-val(b)
                ans=ans+(delta*(W[z]@delta)).sum()
    return ans


def evaluate(plan,kernels,n_src):
    """Original squared mean, including every repeated check and prefix derivative."""
    weights=n_src.to(kernels.dtype).clamp_min(1).reciprocal()
    return objective(plan,kernels,weights)/(len(kernels)*max(plan.count,1))


def branch_votes(plan,observed):
    """Input has only observed rows and columns. Output is the mean eligible vote."""
    with torch.enable_grad():
        v=observed.detach().requires_grad_(True)
        x=objective(plan,v,v.new_ones((len(v),plan.n)),cross=True)
        grad=torch.autograd.grad(x,v)[0]
    count=torch.as_tensor(plan.ballots,dtype=v.dtype,device=v.device)
    return grad/count.clamp_min(1)[None,:,None,None]
