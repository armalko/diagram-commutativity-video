"""Exact compression of the all-source, increasing-neighbour DFS on lag graphs.

A lag graph has an edge i -> i+h for every allowed positive h with i+h < n.
For fixed gaps, the number of distinct comparison templates is bounded
independently of n. Construction does not build a V-by-V table or run DFS.
See THEORY.md for the decomposition by residue modulo the smallest gap.
"""
from functools import lru_cache
import numpy as np

def positions(word):
    start=0
    for h in word:
        yield start,h
        start+=h

def templates(n,gaps):
    """Finite-horizon version of the decomposition by minimum-step prefixes."""
    if n<1 or not gaps or min(gaps)<1 or sorted(set(gaps))!=list(gaps):
        raise ValueError('Need positive, strictly increasing integer lags')
    m=gaps[0]
    first=[None]*n
    first[0]=0
    for d in range(1,n):
        first[d]=next((h for h in gaps if h<=d and first[d-h] is not None),None)
    def word(d):
        seq=[]
        while d:
            h=first[d]
            seq.append(h)
            d-=h
        return tuple(seq)
    for d in range(1,n):
        if first[d] is None:
            continue
        for h in gaps:
            if d<h or first[d-h] is None:
                continue
            # The comparison already exists with one fewer common m-edge.
            if first[d]==m and first[d-h]==m:
                continue
            p=word(d)
            q=word(d-h)+(h,)
            if p!=q:
                yield p,q

class LagPlan:
    def __init__(self,n,gaps=(2,3,5)):
        self.n=n
        self.gaps=tuple(gaps)
        self.templates=list(templates(n,self.gaps))
        self.m=self.gaps[0]
        self.edges=[(s,s+h) for s in range(n) for h in self.gaps if s+h<n]
        self.idx={e:i for i,e in enumerate(self.edges)}
        self.by_gap={h:np.asarray([self.idx[s,s+h] for s in range(n-h)],dtype=int)
                     for h in self.gaps if h<n}
        self.limit=max((n-sum(p) for p,_ in self.templates),default=0)
        self.reps=1+np.arange(self.limit)//self.m
        self.count=sum(int(self.reps[:n-sum(p)].sum()) for p,q in self.templates)
        self.num=np.zeros(len(self.edges),dtype=np.int64)
        self.ballots=[]
        for p,q in self.templates:
            for a,b in [(p,q),(q,p)]:
                size=n-sum(a)
                other=set(positions(b))
                terms=[]
                for j,(u,h) in enumerate(positions(a)):
                    if (u,h) in other:
                        continue
                    terms.append((a[:j],u,h,a[j+1:]))
                    ids=self.by_gap[h][u:u+size]
                    self.num[ids]+=self.reps[:size]
                self.ballots.append((b,size,terms))

    def expand(self):
        """For small-graph tests only. The fast algorithm never calls this."""
        def path(start,word):
            return tuple(self.idx[start+s,start+s+h] for s,h in positions(word))
        for p,q in self.templates:
            for i in range(self.n-sum(p)):
                for r in range(int(self.reps[i])):
                    s=i-r*self.m
                    c=(self.m,)*r
                    yield path(s,c+p),path(s,c+q)

    def votes(self,prob,report=None):
        """Compute exactly the same evidence as votes(prob,g,g.dfs), using Gram sums."""
        a=prob[...,:-1]
        b,e,k,k0=a.shape
        if e!=len(self.edges) or k!=k0:
            raise ValueError('Incompatible input shape')
        result=np.zeros_like(prob)
        if not self.count:
            return result
        L=self.limit
        m=self.m
        costs=[0]
        def mul(x,y):
            costs[0]+=x.shape[1]
            return x@y
        prec={ (h,):a[:,ix] for h,ix in self.by_gap.items() }
        def product(word):
            if word not in prec:
                length=self.n-sum(word)
                x=product(word[:-1])[:,:length]
                y=prec[(word[-1],)][:,sum(word[:-1]):]
                prec[word]=mul(x,y)
            return prec[word]
        W=np.broadcast_to(np.eye(k,dtype=a.dtype),(b,L,k,k)).copy()
        for i in range(m,L,m):
            width=min(m,L-i)
            c=prec[(m,)][:,i-m:i-m+width]
            W[:,i:i+width]+=mul(c.swapaxes(-1,-2),mul(W[:,i-m:i-m+width],c))
        # Equivalent to differentiating the inner product with the prefix
        # held constant. Shared edges are systematically excluded from voting.
        grouped={h:np.zeros_like(arr) for (h,),arr in list(prec.items())}
        weighted={}
        for alt,size,terms in self.ballots:
            if alt not in weighted:
                weighted[alt]=mul(W[:,:size],product(alt))
            for pre,u,h,post in terms:
                value=weighted[alt]
                if pre:
                    value=mul(product(pre)[:,:size].swapaxes(-2,-1),value)
                if post:
                    value=mul(value,product(post)[:,u+h:u+h+size].swapaxes(-2,-1))
                grouped[h][:,u:u+size]+=value
        for h,ix in self.by_gap.items():
            result[:,ix,:,:-1]=grouped[h]
        result/=np.maximum(1,self.num).astype(a.dtype)[None,:,None,None]
        if report is not None:
            report.update(products=costs[0],checks=self.count,templates=len(self.templates))
        return result
