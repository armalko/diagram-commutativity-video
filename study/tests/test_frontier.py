from collections import Counter, defaultdict
from itertools import combinations, permutations
from types import SimpleNamespace
import random
import numpy as np
import pytest
import torch
from check_graphs import checks,temporal_dag
from commtrack.paths import PathPlan
from commtrack.model import kernels
from frontier import FrontierPlan
from frontier_loss import evaluate,branch_votes
from head_plan import HeadPlan
import head_loss
from pair_frontier import PairPlan
import pair_loss
from pair_qr import evaluate_qr
from votes import votes

def direct(p):
    idx = {e:i for i,e in enumerate(p.edges)}
    out=defaultdict(list)
    for s in range(p.n):
        for a,b in checks(p.adj,s):
            out[s,a[-1][1]].append((tuple(idx[e] for e in a),tuple(idx[e] for e in b)))
    return out

def graph(n,seed):
    r=random.Random(seed)
    edges=[]
    for i in range(n):
        ns=[j for j in range(i+1,min(i+7,n)) if r.random()<.51]
        r.shuffle(ns)
        edges.extend((i,j) for j in ns)
    return FrontierPlan(n,edges)

def test_frontier_expansion_all_small():
    for n in range(1,6):
        edges=list(combinations(range(n),2))
        for mask in range(1<<len(edges)):
            for order in [edges,edges[::-1]]:
                p=FrontierPlan(n,[e for j,e in enumerate(order) if mask>>j&1])
                got=Counter(p.expand())
                ref=Counter(pair for group in direct(p).values() for pair in group)
                assert ref==got
                assert p.count==sum(got.values())
                h=HeadPlan(n,p.edges)
                assert h.count==p.count and Counter(h.expand())==ref
                z=PairPlan(n,p.edges)
                assert z.count==p.count and Counter(z.expand())==ref

def test_frontier_expansion_mixed_orders():
    for n in [8,16,28]:
        for seed in range(30):
            p=graph(n,seed)
            assert Counter(p.expand())==Counter(pair for group in direct(p).values() for pair in group)
            assert Counter(HeadPlan(n,p.edges).expand())==Counter(p.expand())
            assert Counter(PairPlan(n,p.edges).expand())==Counter(p.expand())

@pytest.mark.parametrize("n,seed",[(6,3),(8,2),(10,7),(9,11),(17,35),(25,378),(22,99),(21,12),(34,771)])
def test_frontier_every_score(n,seed):
    torch.set_num_threads(2)
    p=graph(n,seed)
    compare_scores(p,seed)

def compare_scores(p,seed):
    n=p.n
    g=SimpleNamespace(E=p.E,edges=p.edges)
    ref=direct(p)
    pr=PathPlan(g,ref)
    assert pr.count==p.count
    gen=np.random.default_rng(seed+1)
    mask=gen.random((3,n,4))>.25
    mask[1,3]=0
    x=gen.normal(size=(3,p.E,4,5))*1.75
    for i,(s,t) in enumerate(p.edges):
        x[:,i,:,:-1][~(mask[:,s,:,None]&mask[:,t,None,:])]=-1.e4
    z=torch.tensor(x,dtype=torch.float64,requires_grad=True)
    valid=torch.tensor(mask.sum(-1),dtype=torch.float64)
    a=pr(kernels(z),valid)
    b=evaluate(p,kernels(z),valid)
    ga=torch.autograd.grad(a,z)[0]
    gb=torch.autograd.grad(b,z)[0]
    torch.testing.assert_close(a,b,atol=2e-13,rtol=1e-12)
    torch.testing.assert_close(ga,gb,atol=2e-13,rtol=1e-12)
    P=z.detach().softmax(-1)
    v,num=votes(P.numpy(),g,ref)
    w,c=branch_votes(p,P[...,:-1])
    np.testing.assert_array_equal(num,c.numpy())
    np.testing.assert_allclose(v[...,:-1],w.numpy(),atol=2e-13,rtol=1e-12)
    heads=HeadPlan(n,p.edges)
    d=head_loss.evaluate(heads,kernels(z),valid)
    gd=torch.autograd.grad(d,z)[0]
    torch.testing.assert_close(a,d,atol=2e-13,rtol=1e-12)
    torch.testing.assert_close(ga,gd,atol=2e-13,rtol=1e-12)
    w,c=head_loss.branch_votes(heads,P[...,:-1])
    np.testing.assert_array_equal(num,c.numpy())
    np.testing.assert_allclose(v[...,:-1],w.numpy(),atol=2e-13,rtol=1e-12)
    pairs=PairPlan(n,p.edges)
    d=pair_loss.evaluate(pairs,kernels(z),valid)
    assert abs(evaluate_qr(pairs,kernels(z).detach().numpy(),valid.numpy())-float(d.detach()))<2e-13
    gd=torch.autograd.grad(d,z)[0]
    torch.testing.assert_close(a,d,atol=2e-13,rtol=1e-12)
    torch.testing.assert_close(ga,gd,atol=2e-13,rtol=1e-12)
    w,c=pair_loss.branch_votes(pairs,P[...,:-1])
    np.testing.assert_array_equal(num,c.numpy())
    np.testing.assert_allclose(v[...,:-1],w.numpy(),atol=2e-13,rtol=1e-12)

@pytest.mark.parametrize('reverse',[True,False])
def test_shared_sink_unbounded_indegree(reverse):
    def fan(n):
        return [(s,t) for s in range(n-1) for t in sorted(set((s+1,n-1)),reverse=reverse)]
    n=24
    p=FrontierPlan(n,fan(n))
    assert p.count==(n-1)*(n-2)//2
    compare_scores(p,267)
    heads=HeadPlan(1024,fan(1024))
    assert heads.width==2 and heads.max_groups==1
    assert heads.count==1023*1022//2
    assert heads.updates<2048
    pairs=PairPlan(1024,fan(1024))
    assert pairs.count==heads.count and pairs.max_pairs<=8

def test_frontier_unconstrained_matrices():
    p=graph(13,3)
    ref=PathPlan(p,direct(p))
    torch.manual_seed(8931)
    x=torch.randn(2,p.E,3,3,dtype=torch.float64,requires_grad=True)*.6
    n=torch.ones(2,p.n,dtype=x.dtype)
    a=ref(x,n)
    b=evaluate(p,x,n)
    torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    ga=torch.autograd.grad(a,x)[0]
    torch.testing.assert_close(ga,torch.autograd.grad(b,x)[0],atol=1e-12,rtol=1e-12)
    z=head_loss.evaluate(HeadPlan(p.n,p.edges),x,n)
    torch.testing.assert_close(a,z,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(ga,torch.autograd.grad(z,x)[0],atol=1e-12,rtol=1e-12)
    z=pair_loss.evaluate(PairPlan(p.n,p.edges),x,n)
    torch.testing.assert_close(a,z,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(ga,torch.autograd.grad(z,x)[0],atol=1e-12,rtol=1e-12)

def test_frontier_edgeless_and_invalid():
    p=FrontierPlan(17,[])
    x=torch.zeros((2,0,3,3),requires_grad=True)
    assert evaluate(p,x,torch.ones(2,p.n)).item()==0
    assert branch_votes(p,x)[0].shape==x.shape
    for edges in [[(0,1),(0,1)],[(0,2)],[(1,0)]]:
        with pytest.raises(ValueError):
            FrontierPlan(2,edges)

def test_linear_structural_counts():
    for n in [16,64,256,512]:
        p=FrontierPlan(n,[(s,t) for s,x in enumerate(temporal_dag(n,(2,3,5))) for t in x])
        assert p.max_width==10 and p.max_groups<=8
        assert p.count==n*n-10*n+26
        assert p.products<211*n

def test_birth_keeps_earlier_sources():
    # A new source and an older source arriving at its only pending vertex
    # have identical tags before expansion, but distinct contributions.
    p=PairPlan(5,[(0,1),(1,2),(1,3),(2,4),(3,4)])
    assert p.count==2
    assert Counter(p.expand())==Counter([((0,1,3),(0,2,4)),((1,3),(2,4))])

def test_nearly_commutative_detected_by_sqrt():
    n=32
    p=PairPlan(n,[(s,t) for s in range(n-1) for t in sorted({s+1,n-1})])
    A=np.tile(np.eye(2),(1,p.E,1,1))
    eps=1.e-9
    for e,(s,t) in enumerate(p.edges):
        if t>s+1:
            A[0,e,0]=[1.-eps,eps]
    assert np.isclose(evaluate_qr(p,A,np.ones((1,n))),2*eps**2,rtol=2.e-6,atol=0)

def test_ordered_pair_state_construction():
    for b in range(2,6):
        orders=list(permutations(range(b)))
        d=len(orders)
        edges=[(s,d+t) for s,vs in enumerate(orders) for t in vs]
        edges.extend((d+i,d+b) for i in range(b))
        plan=PairPlan(d+b+1,edges)
        assert plan.width==b
        assert plan.count==d*(b-1)
        assert plan.layers[d-1].size==b*2**(b-1)+2*b*(b-1)*3**(b-2)
