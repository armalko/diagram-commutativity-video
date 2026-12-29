"""Single-tree and short-cycle alternatives for affinity propagation."""
from collections import defaultdict,deque
from itertools import chain
import numpy as np

def breadth_checks(g):
    checks=defaultdict(list)
    for s in range(g.n):
        paths={s:()}
        work=deque([s])
        while work:
            u=work.popleft()
            for v in g.adj[u]:
                new=paths[u]+(g.idx[u,v],)
                if v in paths:
                    checks[s,v].append((paths[v],new))
                else:
                    paths[v]=new
                    work.append(v)
    return checks

def encode(g,nodes):
    return tuple(g.idx[u,v] if u<v else ~g.idx[v,u] for u,v in zip(nodes,nodes[1:]))

def forest_walks(g):
    adj=[[] for _ in range(g.n)]
    routes=[[] for _ in g.edges]
    def path(a,b):
        q=deque([(a,[a])])
        seen={a}
        while q:
            u,p=q.popleft()
            if u==b:
                return p
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append((v,p+[v]))
    cycles=0
    for u,v in sorted(g.edges,key=lambda e:(e[1]-e[0],e)):
        route=path(u,v)
        if route is None:
            adj[u].append(v)
            adj[v].append(u)
        else:
            cycles+=1
            for i in range(len(route)):
                nodes=route[i:]+route[:i]
                if nodes[0]>nodes[-1]:
                    nodes=nodes[::-1]
                routes[g.idx[nodes[0],nodes[-1]]].append(encode(g,nodes))
    return routes,cycles

def cycle_walks(g):
    adj=[set() for _ in range(g.n)]
    for u,v in g.edges:
        adj[u].add(v); adj[v].add(u)
    routes=[[] for _ in g.edges]
    count=[0,0,0,0]
    for e,(u,v) in enumerate(g.edges):
        for x in sorted(adj[u]-{v}):
            if x in adj[v]:
                routes[e].append(encode(g,[u,x,v]))
                count[2]+=1
            for y in sorted((adj[x]&adj[v])-{u}):
                routes[e].append(encode(g,[u,x,y,v]))
                count[3]+=1
    assert count[2]%3==0 and count[3]%4==0
    return routes,count[2]//3+count[3]//4

def walk_votes(prob,routes):
    a=prob[...,:-1]
    def step(e):
        return a[:,e] if e>=0 else a[:,~e].swapaxes(-2,-1)
    out=np.zeros_like(prob)
    for e,paths in enumerate(routes):
        if paths:
            for path in paths:
                val=step(path[0])
                for idx in path[1:]:
                    val=val@step(idx)
                out[:,e,:,:-1]+=val
            out[:,e]/=len(paths)
    return out

def split_evidence(p,q):
    """p is the original probability, q the re-scored probability."""
    real=p[...,:-1].sum(-1,keepdims=True)
    new=q[...,:-1].sum(-1,keepdims=True)
    a=q.copy()
    b=p.copy()
    a[...,:-1]=np.where(real>0,p[...,:-1]*new/np.maximum(real,1e-30),q[...,:-1])
    b[...,:-1]=np.where(new>0,q[...,:-1]*real/np.maximum(new,1e-30),p[...,:-1])
    return a,b
