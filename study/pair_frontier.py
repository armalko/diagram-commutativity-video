"""All-source ordered DFS in O(n poly(b) 3**b) arithmetic for b pending heads.

A winner tag (v,P) names a pending destination and the SET of winners
earlier in DFS order. A loser carries (v,None). The two tags of a pair
evolve independently. Unlike head_plan, a state does not store a permutation.
All edges must be forward, in the desired DFS order within each source.
See FRONTIER.md for the invariants, operation model and caveats.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain,product

@dataclass(frozen=True)
class Layer:
    outgoing: tuple
    accept: tuple
    parent: tuple
    child: tuple
    left: tuple
    right: tuple
    common: tuple
    size: int


def advance(tag,u,dest,neighbours):
    v,p=tag
    if p is None:
        return [] if u==v else [(tag,0)]
    if u==v:
        # The first path to u is extended in DFS neighbour order.
        earlier=p
        out=[]
        for h,t in enumerate(dest,1):
            out.append(((t,None if t in earlier else earlier),h))
            earlier=earlier.union((t,))
        return out
    if u not in p:
        return [(tag,0)]
    # Expanding a winner that was earlier than this candidate.
    if v in neighbours:
        return [((v,None),0)]
    return [((v,(p-{u})|neighbours),0)]


class PairPlan:
    def __init__(self,n,edges):
        if n<1:
            raise ValueError('need at least one vertex')
        self.n=n
        self.edges=tuple(map(tuple,edges))
        self.E=len(self.edges)
        self.adj=[[] for _ in range(n)]
        indices=[[] for _ in range(n)]
        seen=set()
        for j,(s,t) in enumerate(self.edges):
            if not 0<=s<t<n or (s,t) in seen:
                raise ValueError('need a simple DAG in topological order')
            self.adj[s].append(t)
            indices[s].append(j)
            seen.add((s,t))
        self.count=self.width=self.max_pairs=self.moves=0
        self.layers=[]
        state={}
        live=set()
        for u,targets in enumerate(self.adj):
            ns=frozenset(targets)
            live.discard(u)
            live.update(ns)
            self.width=max(self.width,len(live))
            origin=(u,frozenset())
            # Always put the new source last, even for an isolated vertex.
            entries=chain(state.items(), [((origin,origin),1)])
            next_count=defaultdict(int)
            slot={}
            cache={}
            parent=[];child=[];left=[];right=[];common=[];accept=[]
            for j,((x,y),multiplicity) in enumerate(entries):
                if x[0]==u==y[0] and x[1] is not None and y[1] is None:
                    accept.append(j)
                    self.count+=multiplicity
                for item in (x,y):
                    if item not in cache:
                        cache[item]=advance(item,u,targets,ns)
                for (a,e),(b,f) in product(cache[x],cache[y]):
                    if a[1] is None and b[1] is None:
                        continue
                    key=(a,b)
                    dest=slot.setdefault(key,len(slot))
                    next_count[key]+=multiplicity
                    parent.append(j)
                    child.append(dest)
                    left.append(e)
                    right.append(f)
                    common.append(x==y)
            self.layers.append(Layer(tuple(indices[u]),tuple(accept),tuple(parent),
                      tuple(child),tuple(left),tuple(right),tuple(common),len(slot)))
            self.moves+=len(child)
            self.max_pairs=max(self.max_pairs,len(slot))
            state=dict(next_count)
        assert not state

    def expand(self):
        """Explicit pair witnesses for testing, never used for compilation."""
        rows=[]
        for layer in self.layers:
            rows.append([((),())])
            for i in layer.accept:
                yield from rows[i]
            next_rows=[[] for _ in range(layer.size)]
            for i,j,h,k in zip(layer.parent,layer.child,layer.left,layer.right):
                p=(layer.outgoing[h-1],) if h else ()
                q=(layer.outgoing[k-1],) if k else ()
                next_rows[j].extend((a+p,b+q) for a,b in rows[i])
            rows=next_rows
        assert not rows
