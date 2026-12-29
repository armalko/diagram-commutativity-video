"""Check hard path agreement by following a pair of branches.

Input is a simple DAG in known topological order and a table of total maps
with a final absorbing state. Missing values can be treated strictly or as
undefined. A certificate contains edge indices ordered along each path.
The decision pass does not allocate a reachability matrix or use recursion.
"""
from dataclasses import dataclass
from itertools import combinations

@dataclass(frozen=True)
class Witness:
    source: int
    row: int
    target: int
    left: tuple
    right: tuple
    outcomes: tuple

class ForkPlan:
    def __init__(self,n,edges):
        self.n=n
        self.edges=tuple(map(tuple,edges))
        self.by_tail=[[] for _ in range(n)]
        seen=set()
        for j,(s,t) in enumerate(self.edges):
            if not 0<=s<t<n or (s,t) in seen:
                raise ValueError('need a simple forward DAG')
            seen.add((s,t))
            self.by_tail[s].append((t,j))
        self.E=len(self.edges)
        live=set()
        self.width=0
        for s,lst in enumerate(self.by_tail):
            live.discard(s)
            live.update(t for t,_ in lst)
            self.width=max(self.width,len(live))

    def run(self,maps,strict=False,witness=False):
        """Return (accepted, optional witness, number of proposals, peak states).

        The optional witness adds history storage. Default strict=False rejects
        only two different defined outputs on the same input row.
        """
        if len(maps)!=self.E:
            raise ValueError('wrong number of maps')
        if not self.E:
            return True,None,0,0
        k=len(maps[0])-1
        if k<0 or any(len(m)!=k+1 or m[k]!=k or
                      any(x<0 or x>k for x in m) for m in maps):
            raise ValueError('invalid absorbing maps')
        pending={}
        history={} if witness else None
        proposals=active=peak=0

        def push(a,b,x,y,prev,e,f):
            nonlocal proposals,active,peak
            proposals+=1
            if (not strict and (x==k or y==k)) or (x==k and y==k):
                return
            if a==b:
                if x==y:
                    return
                error=None
                if witness:
                    steps=[(prev,e,f,False)]
                    while len(prev)==4:
                        entry=history[prev]
                        steps.append(entry)
                        prev=entry[0]
                    s,row=prev
                    left=[];right=[]
                    for _,j,h,swapped in reversed(steps):
                        left.append(j)
                        if h is not None:
                            right.append(h)
                        if swapped:
                            left,right=right,left
                    error=Witness(s,row,a,tuple(left),tuple(right),(int(x),int(y)))
                return False,error,proposals,peak
            swap=a>b
            if swap:
                a,b,x,y=b,a,y,x
            states=pending.setdefault(a,{}).setdefault(b,set())
            if (x,y) not in states:
                states.add((x,y))
                active+=1
                peak=max(peak,active)
                if witness:
                    history[a,b,x,y]=(prev,e,f,swap)
            return

        for u,out in enumerate(self.by_tail):
            # Advance only the earlier of the two pending destinations.
            for v,states in pending.pop(u,{}).items():
                active-=len(states)
                for x,y in states:
                    for t,e in out:
                        fail=push(t,v,maps[e][x],y,(u,v,x,y),e,None)
                        if fail:
                            return fail
            # A common prefix can be discarded. Seed each distinct first fork.
            for (v,e),(t,f) in combinations(out,2):
                for x in range(k):
                    fail=push(v,t,maps[e][x],maps[f][x],(u,x),e,f)
                    if fail:
                        return fail
        assert not pending and not active
        return True,None,proposals,peak

    def validate(self,maps,proof,strict=False):
        """Verify a negative decision without rerunning the search."""
        if proof is None:
            return False
        k=len(maps[0])-1
        def follow(path):
            u=proof.source
            x=proof.row
            for e in path:
                s,t=self.edges[e]
                assert s==u
                u=t
                x=maps[e][x]
            assert u==proof.target
            return int(x)
        x,y=follow(proof.left),follow(proof.right)
        return (x,y)==proof.outcomes and x!=y and (strict or (x!=k and y!=k))
