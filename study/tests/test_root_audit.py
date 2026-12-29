"""Independent scalar oracle for the visibility diagnostic."""
import numpy as np
from commtrack.graphs import FrameGraph
from partial import as_maps
from root_audit import metrics


def oracle(g,m):
    k=len(m[0])-1
    def outputs(s,t,i):
        if s==t:
            return {i}
        r=set()
        for v in g.adj[s]:
            if v<=t:
                r|=outputs(v,t,int(m[g.idx[s,v],i]))
        return r
    reached=[[set() for _ in range(g.n)] for _ in range(2)]
    for r in (0,1):
        for v in range(g.n):
            for i in range(k):
                reached[r][v]|=outputs(r,v,i)
    counts={key:0 for key in ('strict','defined','invisible','invisible_defined',
        'root0','reachable','reachable_defined','both')}
    for s in range(g.n):
        for t in range(s+1,g.n):
            for i in range(k):
                out=outputs(s,t,i)
                if len(out)<=1:
                    continue
                real=len(out-{k})>=2
                hidden=i not in reached[0][s]|reached[1][s]
                counts['strict']+=1
                counts['defined']+=real
                counts['invisible']+=hidden
                counts['invisible_defined']+=hidden and real
                counts['root0']+=s==0
                counts['both']+=s<=1
                if g.count[0][s]:
                    counts['reachable']+=1
                    counts['reachable_defined']+=real
    return counts


def test_independent_root_coverage():
    rng=np.random.default_rng(704)
    g=FrameGraph(10)
    for k in (1,3,6):
        a=as_maps(rng.integers(0,k+1,(9,g.E,k)))
        stats=metrics(a,g)
        for j,m in enumerate(a):
            assert {key:int(v[j]) for key,v in stats.items()}==oracle(g,m)


def test_conflict_not_visible_even_when_all_roots_agree():
    g=FrameGraph(8)
    # Both initial sources reach the later graph, but only row 0 survives.
    a=np.tile(np.array([0,1,2]),(1,g.E,1))
    for e,(s,t) in enumerate(g.edges):
        if s<2:
            a[0,e]=[0,2,2]
    a[0,g.idx[2,7]]=[0,0,2]
    d=metrics(a,g)
    assert d['strict'][0]==d['invisible_defined'][0]==d['reachable_defined'][0]==1
    assert d['root0'][0]==d['both'][0]==0
