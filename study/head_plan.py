"""Ordered active destinations are enough for an all-source DFS sweep.

The program groups sources even when their counts of arriving paths differ.
It handles arbitrary forward edges and arbitrary fixed local neighbour orders.
See FRONTIER.md. No matrix imports, DFS execution or n-by-n tables here.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Move:
    # A newly inserted source has the virtual singleton state (u,).
    old: tuple
    new: tuple
    birth: bool
    first: int
    sources: int
    checks: int
    parent: tuple
    transform: tuple
    prior: tuple
    present: tuple
    loser: tuple
    loser_transform: tuple
    collision: tuple

class HeadPlan:
    def __init__(self,n,edges):
        if n < 1:
            raise ValueError('need at least one vertex')
        self.n=n
        self.edges=tuple(map(tuple,edges))
        self.E=len(self.edges)
        self.adj=[[] for _ in range(n)]
        self.indices=[[] for _ in range(n)]
        seen=set()
        for j,(u,v) in enumerate(self.edges):
            if not 0<=u<v<n or (u,v) in seen:
                raise ValueError('need simple forward edges')
            self.adj[u].append(v)
            self.indices[u].append(j)
            seen.add((u,v))
        self.count=self.max_groups=self.width=self.updates=0
        self.layers=[]
        state={}
        live=set()
        for u,tails in enumerate(self.adj):
            live.discard(u)
            live.update(tails)
            self.width=max(self.width,len(live))
            layer=[]
            new={}
            def merge(key,count,losing):
                if key in new:
                    cnt,nums=new[key]
                    new[key]=(cnt+count,tuple(i+j for i,j in zip(nums,losing)))
                elif key:
                    new[key]=(count,losing)
            def visit(key,count,losing,birth=False):
                first=key.index(u)
                # records[target] is either [winner] or [winner, new loser].
                # A product descriptor (a,h) means X_a times transform h,
                # index 0 is the identity, h>0 is the h-th outgoing edge.
                records={}
                for i,v in enumerate(key):
                    if v==u:
                        for h,t in enumerate(tails,1):
                            records.setdefault(t,[]).append((i,h))
                    else:
                        records.setdefault(v,[]).append((i,0))
                old_index={v:i for i,v in enumerate(key)}
                target=tuple(records)
                prior=tuple(old_index.get(t,0) for t in target)
                has=tuple(t in old_index for t in target)
                hit=tuple(len(r)==2 for r in records.values())
                win=[r[0] for r in records.values()]
                lose=[r[-1] for r in records.values()] # unused if no collision
                a=Move(key,target,birth,first,count,losing[first],
                       tuple(i for i,_ in win),tuple(h for _,h in win),
                       prior,has,tuple(i for i,_ in lose),tuple(h for _,h in lose),hit)
                layer.append(a)
                nums=tuple((losing[i] if b else 0)+(count if c else 0)
                           for i,b,c in zip(prior,has,hit))
                merge(target,count,nums)
                self.count+=a.checks
            for key,(count,nums) in state.items():
                if u in key:
                    visit(key,count,nums)
                else:
                    merge(key,count,nums)
            if tails:
                visit((u,),1,(0,),True)
            self.layers.append(layer)
            self.updates+=len(layer)
            self.max_groups=max(self.max_groups,len(new))
            state=new
        assert not state

    def expand(self):
        """Replay different histories for validation only."""
        from collections import defaultdict
        groups=defaultdict(list)
        for u,layer in enumerate(self.layers):
            old={a.old:groups.pop(a.old) for a in layer if not a.birth}
            for a in layer:
                histories=[[((),())]] if a.birth else old[a.old]
                assert len(histories)==a.sources
                seen=0
                for history in histories:
                    first,losers=history[a.first]
                    for q in losers:
                        yield first,q
                        seen+=1
                    def compose(i,h):
                        x=history[i][0]
                        return x+(self.indices[u][h-1],) if h else x
                    if a.new:
                        new=[]
                        for j in range(len(a.new)):
                            value=compose(a.parent[j],a.transform[j])
                            alts=history[a.prior[j]][1] if a.present[j] else ()
                            if a.collision[j]:
                                alts=alts+(compose(a.loser[j],a.loser_transform[j]),)
                            new.append((value,alts))
                        groups[a.new].append(new)
                assert a.checks==seen
        assert not groups
