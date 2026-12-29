"""Differentiable reference implementation of the bounded-cut sweep.

This version favors clarity over device launch efficiency. Use float64 for
small residuals, as a Gram expansion can suffer subtractive cancellation.
"""
import torch

def both_select(x, ii):
    return x.index_select(1, ii).index_select(2, ii)

def evaluate(plan, edges, sizes=None, votes=False):
    """Input [batch, edge, k, k] in plan order. Sum branch affinity or mean DFS loss."""
    if edges.ndim != 4 or edges.shape[1]!=plan.E or edges.shape[2]!=edges.shape[3]:
        raise ValueError("mismatched edge matrix dimensions")
    b, _, k, _ = edges.shape
    if not votes and (sizes is None or sizes.shape != (b,plan.n)):
        raise ValueError("provide per-clip frame sizes")
    def idx(ii):
        return torch.as_tensor(ii,device=edges.device,dtype=torch.long)
    total = edges.sum()*0
    if not plan.count:
        return total
    blocks = {}
    for u,layer in enumerate(plan.layers):
        if not layer:
            continue
        child = edges.index_select(1,idx(plan.indices[u]))
        old = {a.before:blocks.pop(a.before) for a in layer if not a.birth}
        for a in layer:
            if a.birth:
                out = child[:,:,None].transpose(-1,-2) @ child[:,None,:]
                if not votes:
                    out = out / sizes[:,u,None,None,None,None].clamp_min(1)
            else:
                G = old[a.before]
                i = a.first
                if a.candidates > 1:
                    js = slice(i+1, i+a.candidates)
                    # All three terms use the same weighted block sums over sources.
                    xy = G[:,i,js].diagonal(dim1=-2,dim2=-1).sum()
                    if votes:
                        total = total + xy
                    else:
                        xx = G[:,i,i].diagonal(dim1=-2,dim2=-1).sum()
                        yy = G[:,js,js].diagonal(dim1=1,dim2=2).diagonal(dim1=1,dim2=2).sum()
                        total = total + ((a.candidates-1)*xx + yy - 2*xy)
                if not a.after:
                    continue
                keep = idx(a.keep)
                if not plan.indices[u]:
                    out = both_select(G, keep)
                else:
                    parent = G[:,i,i]
                    if votes:
                        # All edges before the split occur on both paths.
                        parent = parent.detach()
                    right = parent[:,None] @ child
                    out = child[:,:,None].transpose(-1,-2) @ right[:,None,:]
                    if a.keep:
                        oldold = both_select(G,keep)
                        cross = G[:,:,i].index_select(1,keep)[:,:,None] @ child[:,None,:]
                        top = torch.cat((oldold,cross),dim=2)
                        bottom = torch.cat((cross.transpose(1,2).transpose(-1,-2),out),dim=2)
                        out = torch.cat((top,bottom),dim=1)
                if a.reorder != tuple(range(len(a.reorder))):
                    out = both_select(out,idx(a.reorder))
            if a.after in blocks:
                out = out+blocks[a.after]
            blocks[a.after] = out
    assert not blocks
    return total if votes else total/(b*plan.count)

def branch_votes(plan, observed):
    """Return per-edge average votes and counts without explicit paths.

    Inputs are observed-to-observed blocks only, without no-match. The
    returned scores are for offline inference and do not retain a gradient.
    """
    with torch.enable_grad():
        unit = torch.ones((1, plan.E, 1, 1), dtype=torch.float64, requires_grad=True)
        counts = torch.autograd.grad(evaluate(plan, unit, votes=True),unit)[0].reshape(-1)
        counts = counts.round().long().to(observed.device)
        x = observed.detach().requires_grad_()
        num = torch.autograd.grad(evaluate(plan,x,votes=True),x)[0]
        return num / counts.clamp_min(1)[None,:,None,None], counts
