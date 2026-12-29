"""Generate checks for DAGs with simple directed edges. Paths are tuples of edge IDs."""
from collections import defaultdict
from itertools import combinations
from functools import lru_cache
from math import comb
import numpy as np
from check_graphs import temporal_dag, checks


class FrameGraph:
    def __init__(self, frames=16, gaps=(2,3,5), drop=0.0, seed=500, reverse=False, adj=None):
        self.n = frames
        if adj is None:
            adj = temporal_dag(frames, gaps)
        rng = np.random.default_rng(seed)
        self.adj = [sorted(v for v in row if not drop or rng.random() >= drop) for row in adj]
        if len(self.adj)!=self.n or any(u >= v or v>=frames for u,row in enumerate(self.adj) for v in row):
            raise ValueError("Expected forward edges, sorted topologically")
        self.edges = [(u,v) for u,row in enumerate(self.adj) for v in row]
        self.idx = {e:i for i,e in enumerate(self.edges)}
        if len(self.edges)!=len(self.idx):
            raise ValueError("Expected a simple graph")
        self.E = len(self.edges)
        self.src, self.dst = map(np.array,zip(*self.edges))
        self.gaps = self.dst - self.src
        self.dfs = defaultdict(list)
        self.triangles = defaultdict(list)
        order = [row[::-1] if reverse else row for row in self.adj]
        for s in range(frames):
            for p,q in checks(order,s):
                self.dfs[s,p[-1][1]].append(tuple(tuple(self.idx[e] for e in path)
                                                     for path in (p,q)))
        for e,(s,u) in enumerate(self.edges):
            for t in self.adj[u]:
                if (s,t) in self.idx:
                    self.triangles[s,t].append(((self.idx[s,t],),(e,self.idx[u,t])))
        # Integers count suffixes without storing lists of paths. This also
        # supports sampling paths on a large DAG by rank.
        self.count = [[int(i==j) for j in range(frames)] for i in range(frames)]
        for s in reversed(range(frames)):
            for v in self.adj[s]:
                for t in range(v,frames):
                    self.count[s][t] += self.count[v][t]

    @property
    def all_pairs(self):
        return sum(comb(n,2) for row in self.count for n in row)

    def path(self, s, t, rank):
        if rank<0 or rank>=self.count[s][t]:
            raise IndexError('path rank')
        seq=[]
        while s!=t:
            for v in self.adj[s]:
                k = self.count[v][t]
                if rank < k:
                    seq.append(self.idx[s,v])
                    s=v
                    break
                rank-=k
        return tuple(seq)

    def random_pairs(self, rng, budget=None):
        # Rejection on an unordered pair of unequal independent uniform path
        # ranks gives uniform sampling without replacement within each endpoint.
        # For small training graphs the largest per-endpoint budget is only two.
        out={}
        quotas = {key:len(pairs) for key,pairs in self.dfs.items()} if budget is None else budget
        draws = iter(rng.random((sum(quotas.values())*2+8,2)).tolist())
        for (s,t),b in quotas.items():
            n=self.count[s][t]
            target=min(b,comb(n,2))
            chosen={}
            while len(chosen)<target:
                uv = next(draws,None)
                if uv is None:
                    uv = rng.random(2)
                i,j=int(uv[0]*n),int(uv[1]*(n-1))
                j+=int(j>=i)
                chosen[(i,j) if i<j else (j,i)] = None
            out[s,t] = [(self.path(s,t,i),self.path(s,t,j)) for i,j in chosen]
        return out

    def probe(self, seed=27493, cap=8):
        # Independent ranking of all endpoint pairs, including pairs not
        # explicitly part of the DFS loss because paths merged earlier.
        budget = {(s,t):min(cap,comb(n,2)) for s,row in enumerate(self.count)
                  for t,n in enumerate(row) if n>=2}
        return self.random_pairs(np.random.default_rng(seed), budget)

    def exhaustive(self, max_pairs=100000):
        if self.all_pairs > max_pairs:
            raise ValueError("Tiny-graph oracle only")
        return {(s,t):list(combinations([self.path(s,t,i) for i in range(n)],2))
                for s,row in enumerate(self.count) for t,n in enumerate(row) if n>=2}


def triploid(a=4,b=4,c=4):
    adj = [list(range(a,a+b)) for _ in range(a)]
    adj += [list(range(a+b,a+b+c)) for _ in range(b)] + [[] for _ in range(c)]
    return FrameGraph(len(adj),adj=adj)
