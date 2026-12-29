"""Link-level metrics, excluding padding and true negatives. No input to training."""
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

THRESHOLDS=(.05,.15,.25,.35,.40,.45,.50,.55,.65,.75)


def assign(prob, threshold):
    """Maximum-weight partial assignment. Each accepted link pays a fixed penalty.

    The last column of prob is bottom; true target scores are unconditional.
    k extra columns allow any number of unmatched detections. Padded rows or
    columns have real-link probability zero and cannot earn a positive reward.
    """
    k=prob.shape[-1]-1
    scores=np.ascontiguousarray(prob[...,:k]).reshape(-1,k,k)
    output=np.full(scores.shape[:2],k,dtype='int16')
    gain=np.zeros((k,k+k),'float64')
    for i,s in enumerate(scores):
        gain[:,:k]=s
        gain[:,:k]-=threshold
        row,col=linear_sum_assignment(gain,maximize=True)
        # Strictly positive matches. Scipy returns sorted indices for all rows.
        output[i]=np.where(gain[row,col]>0,col,k)
    return output.reshape(prob.shape[:-1])


def f1(counts):
    t,p,r=np.moveaxis(np.asarray(counts,dtype=float),-1,0)
    return np.divide(2*t,p+r,out=np.zeros_like(t),where=p+r>0)


def counts(pred,y,rows):
    """Last dimension is TP, number of predicted links, number of real links."""
    k=y.shape[-1]
    linked=(pred!=k)&rows
    true=(y!=k)&rows
    good=(pred==y)&linked
    return np.stack([u.sum(axis=(1,2)) for u in [good,linked,true]],axis=-1)


def calibrate(prob,y,rows,grid=THRESHOLDS):
    scores=[]
    for t in grid:
        scores.append(float(f1(counts(assign(prob,t),y,rows).sum(axis=0))))
    ix=int(np.argmax(scores))
    return float(grid[ix]),scores[ix],scores


def subgroups(x,g):
    src=x.identity[:,g.src]
    ok=src>=0
    age=np.take_along_axis(x.born[:,None,:],np.maximum(src,0),axis=2)
    new=(age>0)&(g.src[None,:,None]-age<3)
    p=x.clean_xy
    dist=((p[:,:,:,None,:]-p[:,:,None,:,:])**2).sum(-1)
    # Map padded observations into latent order, for oracle diagnostics only.
    alive=np.zeros(p.shape[:-1],dtype=bool)
    ci,ti,di=np.where(x.valid)
    alive[ci,ti,x.identity[ci,ti,di]]=True
    close=((dist<.12**2)&~np.eye(p.shape[2],dtype=bool)&alive[:,:,None,:]).any(-1)
    crowd=np.take_along_axis(close[:,g.src],np.maximum(src,0),axis=2)
    return dict(overall=ok, short=ok&(g.gaps[None,:,None]==2),
                long=ok&(g.gaps[None,:,None]==5), recent=ok&new, crowded=ok&crowd)


def score(prob,threshold,y,groups):
    pred=assign(prob,threshold)
    by_clip={key:counts(pred,y,rows) for key,rows in groups.items()}
    total=by_clip['overall'].sum(0)
    summary={f'f1_{key}':float(f1(val.sum(0))) for key,val in by_clip.items()}
    denom=groups['overall'].sum()
    summary.update(precision=float(total[0]/max(total[1],1)),
                   recall=float(total[0]/max(total[2],1)),
                   rejected=float(1-total[1]/denom),
                   true_exit=float(1-total[2]/denom),
                   p_null=float(prob[...,-1][groups['overall']].mean()))
    return summary,pred,by_clip


@torch.inference_mode()
def predict(network,d,probe=None,batch=32):
    """Optional probe is fixed, uniform in path pairs within each endpoint."""
    from .model import kernels
    network.eval()
    outputs=[]
    residual=[]
    for idx in torch.arange(len(d),device=d.device).split(batch):
        logits=d.forward(network,idx)
        outputs.append(logits.softmax(-1).cpu())
        if probe is not None:
            res=probe.residuals(kernels(logits),d.n_src.index_select(0,idx))
            residual.append(res.mean(1).cpu())
    return torch.cat(outputs).numpy(),torch.cat(residual).numpy() if residual else None


def distance_baseline(x,g):
    """Convert Euclidean distance to a monotone score, then calibrate on validation."""
    a=x.features[:,g.src,: ,:2]
    b=x.features[:,g.dst,: ,:2]
    dist2=((a[:,:,:,None]-b[:,:,None])**2).sum(-1)
    valid=x.valid[:,g.src,:,None]&x.valid[:,g.dst,None,:]
    s=np.exp(-dist2/(.05*g.gaps[None,:,None,None]+.05)**2)*valid
    return np.concatenate((s,np.zeros_like(s[...,:1])),axis=-1)
