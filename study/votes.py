"""Offline association correction from checked paths. See rerank_protocol.md."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from certificates import tree_checks

def short_checks(g):
    # Enumerate only paths with one or two edges.
    paths=defaultdict(list)
    for e,(s,u) in enumerate(g.edges):
        paths[s,u].append((e,))
        for t in g.adj[u]:
            paths[s,t].append((e,g.idx[u,t]))
    return {pair:list(combinations(ps,2)) for pair,ps in paths.items() if len(ps)>1}

def options(g,seed):
    return {'ce':{},'root':{k:v for k,v in g.dfs.items() if k[0]==0},
            'triangle':g.triangles,'local2':short_checks(g),
            'mc':g.random_pairs(np.random.default_rng(8700+seed)),
            'dfs':g.dfs,'height':tree_checks(g,'height')}

def enumerate_votes(g,checks):
    """The held-out edge never occurs in its own vote."""
    out=[[] for _ in g.edges]
    for pairs in checks.values():
        for f,h in pairs:
            for p,q in [(f,h),(h,f)]:
                for i,e in enumerate(p):
                    if e not in q:
                        out[e].append((p[:i],q,p[i+1:]))
    return out

def block_votes(A,triples):
    # Padded rows and columns have zero observed probability. Identity
    # operations for empty prefix/suffix are skipped, including on padding.
    values=np.zeros_like(A)
    store={}
    def compose(path):
        if len(path)==1:
            return A[:,path[0]]
        if path not in store:
            store[path]=compose(path[:-1]) @ A[:,path[-1]]
        return store[path]
    for e,terms in enumerate(triples):
        if not terms:
            continue
        for a,q,b in terms:
            m=compose(q)
            if a:
                m=compose(a).swapaxes(-1,-2) @ m
            if b:
                m=m @ compose(b).swapaxes(-1,-2)
            values[:,e]+=m
        values[:,e]/=len(terms)
    return values

def votes(prob,g,checks,block=24):
    triples=enumerate_votes(g,checks)
    v=np.zeros_like(prob)
    for lo in range(0,len(prob),block):
        sl=slice(lo,lo+block)
        v[sl,...,:-1]=block_votes(prob[sl,...,:-1],triples)
    return v,np.array([len(x) for x in triples])

def combine(prob,votes,beta):
    if beta==0:
        return prob
    return (prob+beta*votes)/(1.+beta*votes.sum(-1,keepdims=True))
