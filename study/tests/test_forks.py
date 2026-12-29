from itertools import combinations
import numpy as np
from commtrack.graphs import FrameGraph
from partial import minimal,compare,merge_verify
from forks import ForkPlan

def test_missing_reference():
    g,m=minimal()
    p=ForkPlan(g.n,g.edges)
    for strict in [False,True]:
        result,negative,*_=p.run(m[0],strict,True)
        assert not result and p.validate(m[0],negative,strict)
        assert p.run(m[0],strict)[0]==result
    m[0,-1,0]=0
    assert p.run(m[0])[0] and not p.run(m[0],True)[0]

def test_random_ordered_forward_graphs():
    rng=np.random.default_rng(43)
    for n in [6,9,12]:
        for _ in range(11):
            adj=[list(reversed([v for v in range(u+1,n) if rng.random()<.35])) for u in range(n)]
            if not any(adj):
                continue
            g=FrameGraph(n,adj=adj)
            p=ForkPlan(n,g.edges)
            m=rng.integers(4,size=(20,g.E,4))
            m[:,:,-1]=3
            for strict,ref in [(False,merge_verify(g,m)),(True,compare(g,m,g.dfs)[0]==0)]:
                for x,answer in zip(m,ref):
                    vals=x.tolist()
                    ok,w,_,_=p.run(vals,strict,True)
                    assert ok==answer
                    assert (w is None) if ok else p.validate(vals,w,strict)
                    assert p.run(vals,strict,False)[0]==ok

def test_first_intersection_and_reordered_branches():
    # The earlier branch overtakes its partner repeatedly.
    p=ForkPlan(10,[(0,1),(0,2),(1,3),(2,4),(3,5),(4,6),(5,7),(6,7),(7,8),(8,9)])
    m=[[0,1,2] for _ in range(p.E)]
    m[6]=[1,0,2]
    happy,pf,_,_=p.run(m,witness=True)
    assert not happy and pf.target==7 and p.validate(m,pf)
    m[6]=[0,1,2]
    assert p.run(m,witness=True)[0]

def test_long_chain_with_common_sink():
    p=ForkPlan(1024,[(s,t) for s in range(1023) for t in {s+1,1023}])
    y=p.run([[0,1,2]]*p.E)
    assert p.width==2 and y[0] and y[3]<=2
