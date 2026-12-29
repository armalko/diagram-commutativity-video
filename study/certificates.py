"""Worst-path TV certificates for a simple DAG of row-stochastic operators.

Each source uses a directed reference tree. A tree edge has defect zero.
All non-tree defects are exactly the all-sources path checks. For a uniform
bound, choose the incoming edge of maximal predecessor height for each vertex.
"""
from collections import defaultdict
import numpy as np

def tree(g,s,mode='dfs'):
    """Map each reachable vertex to its chosen incoming edge. Ties are deterministic."""
    if mode not in ('dfs','reverse','height','last','first'):
        raise KeyError(mode)
    pred=defaultdict(list)
    reached={s}
    parent={}
    for u in range(s,g.n):
        if u not in reached:
            continue
        for v in g.adj[u]:
            pred[v].append(u)
            reached.add(v)
    if mode in ('dfs','reverse'):
        def visit(u):
            for v in (g.adj[u] if mode=='dfs' else g.adj[u][::-1]):
                if v not in parent:
                    parent[v]=u
                    visit(v)
        visit(s)
    h={s:0}
    w={s:0}
    for v in sorted(pred):
        ins=pred[v]
        if mode=='height':
            parent[v]=max(ins,key=lambda u:(h[u],u))
        elif mode=='first':
            parent[v]=ins[0]
        elif mode=='last':
            parent[v]=ins[-1]
        heights=sorted((h[u]+int(u!=parent[v]) for u in ins),reverse=True)
        h[v]=heights[0]
        w[v]=max(max(w[u] for u in ins),sum(heights[:2]) if len(ins)>1 else 0)
    return dict(pred),parent,h,w

def tree_checks(g,mode):
    checks=defaultdict(list)
    for s in range(g.n):
        pred,parent,_,_=tree(g,s,mode)
        path={s:()}
        for v in sorted(pred):
            f=parent[v]
            path[v]=path[f]+(g.idx[f,v],)
            for u in pred[v]:
                if u!=f:
                    checks[s,v].append((path[v],path[u]+(g.idx[u,v],)))
    return checks

def constants(g,mode='height'):
    widths=[]; heights=[]
    for s in range(g.n):
        pred,_,h,w=tree(g,s,mode)
        widths.extend(w[v] for v in pred if g.count[s][v]>1)
        heights.extend(h[v] for v in pred if g.count[s][v]>1)
    return dict(checks=sum(map(len,g.dfs.values())),endpoints=len(widths),
        height=max(heights,default=0),diameter=max(widths,default=0),
        mean_width=float(np.mean(widths)) if widths else 0.)

def tv(p,q):
    return .5*np.abs(p-q).sum(axis=-1)

def bounds(g,A,mode='dfs',contraction=True):
    """Yield (s,t,lower bound, upper bound, radius) arrays for each endpoint.

    A is B x E x K x K with a last absorbing state. Padding is also absorbing.
    All bounds are per row, excluding the absorbing state. Lower bound is the
    largest observed reference check ending at t, possibly zero. For the
    numerical validation use float64.
    """
    b,e,k,k2=A.shape
    if e!=g.E or k!=k2 or not np.allclose(A[...,-1,-1],1.) or np.min(A)<-1e-12 or not np.allclose(A.sum(-1),1.):
        raise ValueError('Row-stochastic maps with absorbing state required')
    alpha=1.-A[..., -1].min(-1) if contraction else np.ones((b,e))
    for s in range(g.n):
        pred,parent,_,_=tree(g,s,mode)
        ref={s:np.broadcast_to(np.eye(k,dtype=A.dtype)[:-1],(b,k-1,k))}
        radius={s:np.zeros((b,k-1))}
        width={s:np.zeros((b,k-1))}
        for v in sorted(pred):
            f=parent[v]
            cand={u:(A[:,g.idx[u,v],:-1] if u==s else ref[u] @ A[:,g.idx[u,v]]) for u in pred[v]}
            ref[v]=cand[f]
            lb=carry=largest=runner=np.zeros((b,k-1))
            for u,val in cand.items():
                a=alpha[:,g.idx[u,v],None]
                defect=tv(val,ref[v])
                lb=np.maximum(lb,defect)
                carry=np.maximum(carry,a*width[u])
                cost=np.minimum(1.,defect+a*radius[u])
                runner=np.maximum(runner,np.minimum(largest,cost))
                largest=np.maximum(largest,cost)
            radius[v]=largest
            width[v]=(np.minimum(1.,np.maximum(carry,largest+runner)) if len(cand)>1 else carry)
            if g.count[s][v]>1:
                yield s,v,lb,width[v],radius[v]

def exhaustive_width(g,A,max_pairs=100000,chunk=16):
    """Oracle for experiments on small graphs only. Does not use a reference tree."""
    if g.all_pairs>max_pairs:
        raise ValueError('Oracle can only process small graphs')
    k=A.shape[-1]
    for s in range(g.n):
        products={s:np.broadcast_to(np.eye(k,dtype=A.dtype)[:-1],(len(A),1,k-1,k))}
        for t in range(s+1,g.n):
            if g.count[s][t]==0:
                continue
            allp=[products[u] @ A[:,None,g.idx[u,t]] for u in products if (u,t) in g.idx]
            p=products[t]=np.concatenate(allp,axis=1)
            n=p.shape[1]
            assert n==g.count[s][t]
            if n>1:
                a,b=np.triu_indices(n,k=1)
                diameter=np.zeros((len(A),k-1))
                for j in range(0,len(a),chunk):
                    val=tv(p[:,a[j:j+chunk]],p[:,b[j:j+chunk]])
                    np.maximum(diameter,val.max(1),out=diameter)
                yield s,t,diameter

def suffix_envelope(g,A):
    """Coordinate bounds for every source distribution over s -> t paths.

    In a DAG, L[s,t]=min_e A[e]L[v,t], U[s,t]=max_e A[e]U[v,t].
    For probability rows p,q between these bounds, their TV is at most
    min(1 - sum L, sum U - 1). The largest range of any coordinate is also
    bounded by TV diameter. U-L alone does NOT give a lower bound because
    the envelope permits different suffixes for different intermediate states.
    """
    b,e,k,k2=A.shape
    if e!=g.E or k!=k2 or np.min(A)<-1.e-12 or not np.allclose(A.sum(-1),1.):
        raise ValueError('Expected nonnegative probability kernels')
    I=np.broadcast_to(np.eye(k,dtype=A.dtype),(b,k,k))
    for t in range(1,g.n):
        low={t:I}
        high={t:I}
        for s in range(t-1,-1,-1):
            if not g.count[s][t]:
                continue
            left=[]; right=[]
            for v in g.adj[s]:
                if v in low:
                    a=A[:,g.idx[s,v]]
                    left.append(a if v==t else a @ low[v])
                    right.append(a if v==t else a @ high[v])
            low[s]=np.minimum.reduce(left)
            high[s]=np.maximum.reduce(right)
            if g.count[s][t]>1:
                yield s,t,np.maximum(0.,np.minimum(1.-low[s][:,:-1].sum(-1),high[s][:,:-1].sum(-1)-1.))

def witness(g,A,checks):
    """Largest observed TV distance by endpoint and valid source row."""
    cache={(i,):A[:,i,:-1] for i in range(g.E)}
    def matrix(path):
        if path not in cache:
            cache[path]=matrix(path[:-1]) @ A[:,path[-1]]
        return cache[path]
    return {k:np.maximum.reduce([tv(matrix(p),matrix(q)) for p,q in pairs]) for k,pairs in checks.items() if pairs}
