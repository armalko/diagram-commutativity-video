"""Tests on non-invertible monoids, arbitrary orders, counts and derivatives."""
from collections import Counter
import numpy as np
import pytest
import torch
from check_graphs import temporal_dag
from cover_dfs import CoverPlan,verify
from cover_loss import evaluate,branch_votes
from cover_audit import structural,oracle,matched
from commtrack.graphs import FrameGraph
from commtrack.paths import PathPlan
from votes import votes


def test_lag_comparisons():
    for n in (6,8,16,30):
        g=FrameGraph(n)
        q=CoverPlan(n,g.edges)
        assert q.roots==[0,1]
        assert structural(q)==q.reduced==matched(g)['checks']
    assert matched(FrameGraph())['eligible_terms']==175


def test_no_cancellation():
    # The second source row has no preimage from the sole preferred root.
    e=[(0,1),(1,2),(1,3),(2,4),(3,4)]
    I=(0,1,2)
    mul=lambda p,q:tuple(q[x] for x in p)
    eq=lambda p,q:p==q
    z=[(0,0,2),I,I,I,(0,2,2)]
    assert not verify(5,e,z,I,mul,eq)
    assert verify(5,e,z[:-1]+[I],I,mul,eq)
    assert not verify(5,e,z,I,mul,eq,True)


@pytest.mark.parametrize('choose',[False,True])
def test_noncommutative_monoid_and_direct_derivatives(choose):
    rng=np.random.default_rng(1042)
    for n in (6,9,13,24):
        edges=[(x,y) for x in range(n) for y in range(x+1,n) if rng.random()<.43]
        rng.shuffle(edges)
        p=CoverPlan(n,edges,choose)
        structural(p)
        if choose:
            assert len(p.roots)<=len(CoverPlan(n,edges).roots)
        checks=oracle(p)
        A=torch.tensor(rng.normal(size=(2,p.E,3,3))/3,dtype=torch.float64,requires_grad=True)
        c=torch.tensor(rng.uniform(1,4,(2,n)),dtype=torch.float64)
        loss=evaluate(p,A,c)
        ref=PathPlan(p,checks)(A,c)
        torch.testing.assert_close(loss,ref)
        torch.testing.assert_close(torch.autograd.grad(loss,A)[0],torch.autograd.grad(ref,A)[0])
        pred=np.pad(A.detach().numpy(),[(0,0),(0,0),(0,0),(0,1)])
        vote,denom=votes(pred,p,checks)
        np.testing.assert_array_equal(p.ballots,denom)
        np.testing.assert_allclose(branch_votes(p,A).numpy(),vote[...,:-1],rtol=1.e-12,atol=1.e-12)
        mul=lambda a,b:tuple(b[x] for x in a)
        for trial in range(8):
            labels=[tuple(x) for x in rng.integers(0,3,size=(p.E,3))]
            def prod(path):
                result=(0,1,2)
                for e in path:
                    result=mul(result,labels[e])
                return result
            expected=all(prod(a)==prod(b) for pairs in checks.values() for a,b in pairs)
            assert verify(n,edges,labels,(0,1,2),mul,lambda x,y:x==y,choose)==expected


def test_disconnected_and_bad_graph():
    assert CoverPlan(3,[]).count==0
    for edges in [[(0,1)]*2,[(2,1)],[(0,3)]]:
        with pytest.raises(ValueError):
            CoverPlan(3,edges)


def test_long_chain_uses_iterative_dfs():
    p=CoverPlan(2048,[(i,i+1) for i in range(2047)]+[(0,2047)])
    assert len(p.roots)==p.count==p.reduced==1
    assert p.moves<2048*12
