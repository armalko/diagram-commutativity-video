"""Square-root forward pass for weak discrepancies on a PairPlan.

Stores at most 2k rows per state after a merge. This diagnostic is deliberately
independent of autograd. It avoids subtracting three large squared quantities.
"""
import numpy as np

def evaluate_qr(plan,edges,sizes):
    b,E,k,d=edges.shape
    if E!=plan.E or k!=d or sizes.shape!=(b,plan.n):
        raise ValueError('input dimensions')
    if not plan.count:
        return 0.
    total=0.
    factors=[]
    I=np.eye(k,dtype=edges.dtype)
    for u,layer in enumerate(plan.layers):
        counts=np.maximum(1,sizes[:,u]).astype(edges.dtype)
        root=I[None]/np.sqrt(counts)[:,None,None]
        factors.append(np.concatenate((root,root),axis=-1))
        for i in layer.accept:
            F=factors[i]
            total+=float(np.square(F[...,:k]-F[...,k:]).sum(dtype=np.float64))
        buckets=[[] for _ in range(layer.size)]
        for i,j,h,t in zip(layer.parent,layer.child,layer.left,layer.right):
            F=factors[i]
            if h==0 and t==0:
                buckets[j].append(F)
            else:
                left=F[...,:k]
                right=F[...,k:]
                if h:
                    left=left @ edges[:,layer.outgoing[h-1]]
                if t:
                    right=right @ edges[:,layer.outgoing[t-1]]
                buckets[j].append(np.concatenate((left,right),axis=-1))
        factors=[]
        for rows in buckets:
            stack=rows[0] if len(rows)==1 else np.concatenate(rows,axis=1)
            if stack.shape[-2]>2*k:
                stack=np.linalg.qr(stack,mode='r')
            factors.append(stack)
    return total/(b*plan.count)
