"""Compile ordered all-source DFS through chains of first outgoing edges.

The rooted checks themselves are insufficient. Each stored query begins at
the lowest common ancestor of a non-tree edge's endpoints. This removes the
common prefix by changing where we compare, without cancelling a map.
See COVER.md for the construction and the two different objectives.
"""
from collections import Counter
import numpy as np


def adjacency(n,edges,choose_order=False):
    if n<1:
        raise ValueError('Need at least one vertex')
    adj=[[] for _ in range(n)]
    seen=set()
    for e,(x,y) in enumerate(edges):
        if not (0<=x<y<n) or (x,y) in seen:
            raise ValueError('A simple forward DAG in topological order is required')
        adj[x].append((y,e))
        seen.add((x,y))
    if choose_order and edges:
        # A maximum matching maximizes the number of distinct first children.
        # Edge IDs are unchanged, but the DFS objective may change.
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import maximum_bipartite_matching
        u,v=zip(*edges)
        a=csr_matrix((np.ones(len(edges),dtype=np.int8),(u,v)),shape=(n,n))
        match=maximum_bipartite_matching(a,perm_type='column')
        for x,row in enumerate(adj):
            if match[x]>=0:
                j=next(i for i,(y,_) in enumerate(row) if y==match[x])
                row.insert(0,row.pop(j))
    return adj


def owners(adj):
    """Partition vertices by choosing one predecessor pointing here first."""
    n=len(adj)
    parent=list(range(n))
    for x,row in enumerate(adj):
        if row:
            y=row[0][0]
            if parent[y]==y:
                parent[y]=x
    owner=[]
    roots=[]
    for v,p in enumerate(parent):
        owner.append(v if v==p else owner[p])
        if v==p:
            roots.append(v)
    return roots,owner


class RootTree:
    """A compact circuit for all non-tree branch products of one DFS tree.

    Values 0,...,m-1 are edge labels, m is the identity, remaining slots
    are products in creation order. The second branch ends in the chord.
    """
    def __init__(self,r,adj,edges,owner):
        self.root=r
        self.m=m=len(edges)
        self.edges=edges
        self.owner=owner
        self.parent=parent={r:r}
        self.via=via={}
        self.order=order=[r]
        self.links=links=[]
        stack=[(r,iter(adj[r]))]
        while stack:
            x,exits=stack[-1]
            try:
                y,e=next(exits)
            except StopIteration:
                stack.pop()
                continue
            if y in parent:
                links.append((x,y,e))
                continue
            parent[y]=x
            via[y]=e
            order.append(y)
            stack.append((y,iter(adj[y])))
        self.products=products=[]
        def cat(a,b):
            if a==m:
                return b
            if b==m:
                return a
            products.append((a,b))
            return m+len(products)
        depth={r:0}
        up={r:[]}
        segment={r:[]}
        self.mult=mult={r:1}
        for v in order[1:]:
            x=parent[v]
            d=depth[v]=depth[x]+1
            mult[v]=mult[x]+int(owner[v]==r)
            up[v]=[x]
            segment[v]=[via[v]]
            for j in range(d.bit_length()-1):
                a=up[v][j]
                up[v].append(up[a][j])
                segment[v].append(cat(segment[a][j],segment[v][j]))
        def lca(x,y):
            if depth[x]<depth[y]:
                x,y=y,x
            d=depth[x]-depth[y]
            while d:
                j=d.bit_length()-1
                x=up[x][j]
                d-=1<<j
            if x==y:
                return x
            for j in reversed(range(len(up[x]))):
                if j<len(up[x]) and up[x][j]!=up[y][j]:
                    x,y=up[x][j],up[y][j]
            return parent[x]
        def word(z,v):
            d=depth[v]-depth[z]
            result=m
            while d:
                j=d.bit_length()-1
                result=cat(segment[v][j],result)
                v=up[v][j]
                d-=1<<j
            return result
        self.queries=[]
        self.count=0
        self.ballots=Counter()
        delta=Counter()
        for x,y,e in links:
            z=lca(x,y)
            left=word(z,y)
            right=cat(word(z,x),e)
            self.queries.append((z,left,right))
            num=mult[z]
            self.count+=num
            self.ballots[e]+=num
            delta[y]+=num
            delta[x]+=num
            delta[z]-=2*num
        for v in reversed(order[1:]):
            self.ballots[via[v]]+=delta[v]
            delta[parent[v]]+=delta[v]
        assert delta[r]==0

    def verify(self,labels,identity,mul,equal):
        vals={}
        def val(i):
            return labels[i] if i<self.m else identity if i==self.m else vals[i]
        for i,(a,b) in enumerate(self.products,self.m+1):
            vals[i]=mul(val(a),val(b))
        return all(equal(val(i),val(j)) for _,i,j in self.queries)

    def expand(self,all_sources=True):
        """Debugging oracle only. May take quadratic or cubic space and time."""
        vals=[(i,) for i in range(self.m)]+[()]
        for a,b in self.products:
            vals.append(vals[a]+vals[b])
        for z,a,b in self.queries:
            if not all_sources:
                yield vals[a],vals[b]
                continue
            prefix=()
            v=z
            while True:
                if self.owner[v]==self.root:
                    yield prefix+vals[a],prefix+vals[b]
                if v==self.root:
                    break
                prefix=(self.via[v],)+prefix
                v=self.parent[v]


def compile_trees(n,edges,choose_order=False):
    edges=tuple(map(tuple,edges))
    adj=adjacency(n,edges,choose_order)
    roots,owner=owners(adj)
    for r in roots:
        if adj[r]:
            tree=RootTree(r,adj,edges,owner)
            if tree.queries:
                yield tree


def verify(n,edges,labels,identity,mul,equal,choose_order=False):
    """Black-box monoid verification with at most one tree resident."""
    if len(edges)!=len(labels):
        raise ValueError('One label per edge is required')
    return all(t.verify(labels,identity,mul,equal)
               for t in compile_trees(n,edges,choose_order))


class CoverPlan:
    """Keep query circuits for repeated evaluations on the same ordered DAG."""
    def __init__(self,n,edges,choose_order=False):
        self.n=n
        self.edges=tuple(map(tuple,edges))
        self.E=len(self.edges)
        adj=adjacency(n,self.edges,choose_order)
        self.adj=[[v for v,e in row] for row in adj]
        self.roots,self.owner=owners(adj)
        self.trees=[]
        self.ballots=np.zeros(self.E,dtype=np.int64)
        self.count=self.reduced=self.moves=0
        for r in self.roots:
            if not adj[r]:
                continue
            tree=RootTree(r,adj,self.edges,self.owner)
            if tree.queries:
                self.trees.append(tree)
                self.count+=tree.count
                self.reduced+=len(tree.queries)
                self.moves+=len(tree.products)
                for e,num in tree.ballots.items():
                    self.ballots[e]+=num
    def expand(self,all_sources=True):
        for tree in self.trees:
            yield from tree.expand(all_sources)
