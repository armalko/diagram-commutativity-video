"""Offline compilation and shared reverse accumulation for tree path votes.

For one check, the ordinary gradient of <P_p,P_q> also votes for shared
prefix edges. Subtract its adjoint at the last shared prefix. When two
paths share no edge after their split this implements exactly the desired
leave-one-edge-out rule. Generic MC paths can reconverge earlier, so use
votes.py for them.
"""
from collections import Counter
import numpy as np

def common_prefix(p,q):
    n=0
    for a,b in zip(p,q):
        if a!=b:
            break
        n+=1
    return n

class CompiledTreeVotes:
    """Compile once per frame graph. The input is the full B x E x K x (K+1) tensor."""
    def __init__(self,g,checks):
        prefixes=set()
        forward=set()
        self.pairs=[]
        self.stops=[]
        hits=Counter()
        for pairs in checks.values():
            for p,q in pairs:
                j=common_prefix(p,q)
                if not p[j:] or not q[j:] or set(p[j:])&set(q[j:]):
                    raise ValueError('A nontrivial split with disjoint suffix edges is required')
                for path in (p,q):
                    prefixes.update(path[:i] for i in range(1,len(path)+1))
                    hits[path]+=1
                self.pairs.append((p,q))
                if j:
                    self.stops.append((p[:j],p,q,p[j:],q[j:]))
                    hits[p[:j]]-=2
                    for suffix in (p[j:],q[j:]):
                        forward.update(suffix[:i] for i in range(1,len(suffix)+1))
        self.forward=sorted(prefixes|forward,key=lambda p:(len(p),p))
        self.backward=sorted(prefixes,key=lambda p:(-len(p),p))
        self.num=np.zeros(g.E,dtype='int64')
        # Count contributions without explicitly listing every occurrence.
        for path in self.backward:
            assert hits[path]>=0
            self.num[path[-1]]+=hits[path]
            if len(path)>1:
                hits[path[:-1]]+=hits[path]
        self.active={p for p in self.backward if hits[p]}
        self.extra_suffixes=sum(len(p)>1 for p in forward-prefixes)
        self.forward_products=sum(len(p)>1 for p in self.forward)
        self.mults=(self.forward_products+2*sum(r[0] in self.active for r in self.stops)+
                    2*sum(len(p)>1 for p in self.active))
        self.naive_products=direct_products(g,checks)

    def __call__(self,prob):
        A=prob[...,:-1]
        out=np.zeros_like(prob)
        Z={}; G={}
        def accumulate(path,x):
            if path not in self.active:
                return
            if path in G:
                G[path]+=x
            else:
                G[path]=x.copy()
        for p in self.forward:
            Z[p]=A[:,p[-1]] if len(p)==1 else Z[p[:-1]] @ A[:,p[-1]]
        for p,q in self.pairs:
            accumulate(p,Z[q])
            accumulate(q,Z[p])
        for common,p,q,ps,qs in self.stops:
            if common in self.active:
                accumulate(common,-(Z[q] @ Z[ps].swapaxes(-2,-1)+Z[p] @ Z[qs].swapaxes(-2,-1)))
        for p in self.backward:
            if p not in self.active:
                continue
            e=p[-1]
            x=G.pop(p)
            if len(p)==1:
                out[:,e,:,:-1]+=x
            else:
                a=p[:-1]
                out[:,e,:,:-1]+=Z[a].swapaxes(-2,-1) @ x
                accumulate(a,x @ A[:,e].swapaxes(-2,-1))
        out/=np.maximum(1,self.num).astype(prob.dtype)[None,:,None,None]
        # Exact votes are nonnegative. Tiny negatives can occur by cancellation.
        return np.maximum(out,0.,out=out)

def direct_products(g,checks):
    """Count the matrix products used by votes.block_votes, including its cache."""
    from votes import enumerate_votes
    prefix=set()
    cost=0
    for terms in enumerate_votes(g,checks):
        for a,q,b in terms:
            for p in (a,q,b):
                prefix.update(p[:i] for i in range(2,len(p)+1))
            cost+=bool(a)+bool(b)
    return cost+len(prefix)

class FactoredTreeVotes:
    """Group identical split paths and replace repeated contexts by a sum of Gram matrices.

    For a check (C p,C q) after removing the shared prefix C, use gradients
    of <P_p, (C^T C) P_q>. This avoids subtracting near-equal quantities.
    """
    def __init__(self,g,checks):
        from collections import defaultdict
        blocks=defaultdict(list)
        forward=set()
        back=set()
        context=set()
        count=Counter()
        for pairs in checks.values():
            for p,q in pairs:
                j=common_prefix(p,q)
                a,b=p[j:],q[j:]
                if not a or not b or (set(a)&set(b)):
                    raise ValueError('Disjoint nonempty branches required')
                prefix=p[:j]
                blocks[a,b].append(prefix)
                if prefix:
                    context.add(prefix)
                    forward.update(prefix[:i] for i in range(1,j+1))
                for path in (a,b):
                    back.update(path[:i] for i in range(1,len(path)+1))
                    count[path]+=1
        self.blocks=[(p,q,tuple(sorted(c))) for (p,q),c in blocks.items()]
        self.forward=sorted(forward|back,key=lambda p:(len(p),p))
        self.backward=sorted(back,key=lambda p:(-len(p),p))
        self.context=sorted(context)
        self.num=np.zeros(g.E,dtype='int64')
        for p in self.backward:
            self.num[p[-1]]+=count[p]
            if len(p)>1:
                count[p[:-1]]+=count[p]
        self.forward_products=sum(len(p)>1 for p in self.forward)
        self.mults=(self.forward_products+len(context)+2*sum(any(c) for _,_,c in self.blocks)
                    +2*sum(len(p)>1 for p in self.backward))
    def __call__(self,prob):
        a=prob[...,:-1]
        out=np.zeros_like(prob)
        z={}; grad={}
        def add(path,x):
            if path in grad:
                grad[path]+=x
            else:
                grad[path]=x.copy()
        for p in self.forward:
            z[p]=a[:,p[-1]] if len(p)==1 else z[p[:-1]]@a[:,p[-1]]
        gram={p:z[p].swapaxes(-1,-2)@z[p] for p in self.context}
        eye=np.eye(a.shape[-1],dtype=a.dtype)
        weight={}
        for p,q,contexts in self.blocks:
            if not any(contexts):
                add(p,z[q]*len(contexts))
                add(q,z[p]*len(contexts))
            else:
                if contexts not in weight:
                    w=np.zeros_like(z[p])
                    for c in contexts:
                        w+=gram[c] if c else eye
                    weight[contexts]=w
                add(p,weight[contexts]@z[q])
                add(q,weight[contexts]@z[p])
        for p in self.backward:
            e=p[-1]
            v=grad.pop(p)
            if len(p)==1:
                out[:,e,:,:-1]+=v
            else:
                out[:,e,:,:-1]+=z[p[:-1]].swapaxes(-1,-2) @ v
                add(p[:-1],v @ a[:,e].swapaxes(-1,-2))
        out/=np.maximum(1,self.num).astype(prob.dtype)[None,:,None,None]
        return out
