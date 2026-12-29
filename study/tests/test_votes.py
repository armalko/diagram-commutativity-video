import numpy as np
from commtrack.graphs import FrameGraph
from votes import enumerate_votes,block_votes,combine,options,votes,short_checks
from itertools import combinations

def test_gradient_and_leave_one_edge_out():
    g=FrameGraph(8,gaps=(1,2,3))
    rng=np.random.default_rng(187)
    A=rng.uniform(size=(2,g.E,4,4))
    A/=A.sum(-1,keepdims=True)+.5
    for name,c in options(g,11).items():
        terms=enumerate_votes(g,c)
        v=block_votes(A,terms)
        for e,items in enumerate(terms):
            if not items:
                assert np.all(v[:,e]==0)
                continue
            assert all(e not in a+q+b for a,q,b in items)
            modified=A.copy()
            modified[:,e]=0.
            alt=block_votes(modified,terms)
            np.testing.assert_allclose(alt[:,e],v[:,e])
            def score(M):
                def val(path):
                    x=M[:,path[0]]
                    for edge in path[1:]:
                        x=x@M[:,edge]
                    return x
                return sum((val(p)*val(q)).sum() for pairs in c.values() for p,q in pairs
                    if (e in p)^(e in q))/len(items)
            delta=np.zeros_like(A)
            delta[:,e]=rng.normal(size=delta[:,e].shape)
            h=1e-5
            numeric=(score(A+h*delta)-score(A-h*delta))/(2*h)
            np.testing.assert_allclose(numeric,(v*delta).sum(),atol=1e-8)

def test_voting_keeps_probability_and_fixed_points():
    g=FrameGraph(16)
    a=np.zeros((2,g.E,3,4))
    a[...,:3]=np.eye(3)
    for checks in options(g,37).values():
        v,n=votes(a,g,checks)
        assert np.all(v[...,-1]==0)
        np.testing.assert_array_equal(combine(a,v,8.),a)
    p=np.random.default_rng(71).uniform(size=a.shape)
    p/=p.sum(-1,keepdims=True)
    v,_=votes(p,g,g.dfs)
    q=combine(p,v,2.)
    assert q.min()>=0
    np.testing.assert_allclose(q.sum(-1),1.)
    np.testing.assert_array_equal(combine(p,v,0.),p)
