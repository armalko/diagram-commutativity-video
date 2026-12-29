"""Hard, support-aware path tests for partial correspondences on a simple DAG.

The last column is a shared absorbing bottom. 'Compatible' means that no two
paths from the same start assign the same detection to different real targets.
An undefined match does not contradict a defined match.
"""
import numpy as np


def extend(p,q):
    """Composition left-to-right, integer maps [..., k+1] -> [..., k+1]."""
    return np.take_along_axis(q,p,axis=-1)


def combine(p,q):
    """Union of compatible partial maps, with a flag for conflicts."""
    k=p.shape[-1]-1
    disagree=(p!=q)&(p!=k)&(q!=k)
    return np.where(p==k,q,p),disagree


def merge_verify(g,maps):
    """Return per-clip flags, true iff all parallel paths are compatible.

    For each s and v, keep the union of maps along every s -> v path. A
    conflicting union is equivalent to a pair of real targets for one input.
    Once false, the flag stays false; the representative chosen after a
    conflict is irrelevant. Costs O(B * K * V * (E+1)) work on a simple DAG
    with reachable nodes processed per start and O(B * K * V) extra memory.
    """
    b,edges,columns=maps.shape
    if edges!=g.E or not np.all(maps[:,:,-1]==columns-1):
        raise ValueError('Expected one absorbing map per edge')
    ok=np.ones(b,dtype=bool)
    for s in range(g.n):
        at={s:np.broadcast_to(np.arange(columns,dtype=maps.dtype),(b,columns))}
        # Heap-free chronological pass over the subgraph reachable from s.
        # DFS postorder reversed is topological, including on sparse DAGs.
        visited=set()
        order=[]
        def post(u):
            if u in visited:
                return
            visited.add(u)
            for v in g.adj[u]:
                post(v)
            order.append(u)
        post(s)
        for u in reversed(order):
            for v in g.adj[u]:
                new=extend(at[u],maps[:,g.idx[u,v]])
                if v in at:
                    new,conflict=combine(at[v],new)
                    ok &= ~conflict.any(axis=-1)
                at[v]=new
    return ok


def path_product(maps,path):
    val=maps[:,path[0]]
    for edge in path[1:]:
        val=extend(val,maps[:,edge])
    return val


def compare(g,maps,checks):
    """Return per-clip flags and counts for strict and reference-only tests."""
    k=maps.shape[-1]-1
    strict=np.zeros(len(maps),dtype=int)
    masked=np.zeros_like(strict)
    cache={}
    def compose(path):
        if len(path)==1:
            return maps[:,path[0]]
        if path not in cache:
            cache[path]=extend(compose(path[:-1]),maps[:,path[-1]])
        return cache[path]
    for pairs in checks.values():
        for p,q in pairs:
            a,b=compose(p),compose(q)
            strict+=(a!=b).any(-1)
            masked+=((a!=b)&(a!=k)&(b!=k)).any(-1)
    return strict,masked


def as_maps(y):
    return np.concatenate((y,np.full_like(y[...,:1],y.shape[-1])),axis=-1)


def minimal():
    from commtrack.graphs import triploid
    g=triploid(1,3,1)
    # Source x has three possible outcomes bottom, 0, 1. The reference is bottom.
    m=np.array([[[0,2,2],[0,2,2],[0,2,2],[2,2,2],[0,2,2],[1,2,2]]])
    return g,m
