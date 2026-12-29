import itertools
import numpy as np
import pytest
import torch
from check_graphs import verify_new_arrival
from commtrack.graphs import FrameGraph,triploid
from commtrack.scenes import generate,truth_matrices,truth,label_mask
from commtrack.paths import PathPlan,MomentPlan
from commtrack.model import kernels,PairGNN,supervision
from commtrack.evaluate import assign,counts,f1,subgroups,score,calibrate
from commtrack.engine import Dataset,OptimizerRun
torch.set_num_threads(2)


def test_counterexample():
    verify_new_arrival()


def test_generator():
    x=generate('probe',48)
    assert x.features.shape==(48,16,12,6)
    assert np.array_equal(x.valid,generate('probe',48,noise=1.7).valid)
    assert np.all(x.features[~x.valid]==0)
    assert np.all(label_mask(40,38,.01)<=label_mask(40,38,.1))
    assert np.all(label_mask(40,38,.1)<=label_mask(40,38,.5))
    g=FrameGraph()
    p=truth_matrices(x.identity,g.edges)
    assert (p.sum(-1)==1).all() and (p[:,:, -1,-1]==1).all()
    assert (p[:,:,:-1,:-1].sum(-2)<=1).all()
    assert np.all(x.valid.sum(-1)>=2)
    for block in [g.dfs,g.triangles,g.probe(),g.random_pairs(np.random.default_rng(1))]:
        assert PathPlan(g,block)(torch.tensor(p),torch.tensor(x.valid.sum(-1))).item()==0.


def test_gaps_can_break_truth():
    x=generate('probe',30,gap_probability=.32)
    g=FrameGraph()
    p=torch.tensor(truth_matrices(x.identity,g.edges))
    assert PathPlan(g,g.dfs)(p,torch.tensor(x.valid.sum(-1))).item()>0


@pytest.mark.parametrize('graph,n,m,c',[(FrameGraph(),10365,122,22),
    (triploid(),96,48,0),(FrameGraph(16,(2,3)),1894,66,0),(FrameGraph(24),3212748,362,38)])
def test_counts(graph,n,m,c):
    assert graph.all_pairs==n
    assert sum(map(len,graph.dfs.values()))==m
    assert sum(map(len,graph.triangles.values()))==c
    rng=np.random.default_rng(2)
    for _ in range(10):
        choices=graph.random_pairs(rng)
        for (s,t),pairs in choices.items():
            assert len(pairs)==len(graph.dfs[s,t])==len(set(pairs))
            for a,b in pairs:
                assert a!=b
                for p in (a,b):
                    assert graph.src[p[0]]==s and graph.dst[p[-1]]==t
                    assert all(graph.dst[x]==graph.src[y] for x,y in zip(p,p[1:]))


def test_hard_iff():
    rng=np.random.default_rng(848)
    # Exhaust all 4^5 labellings by maps {0,1} to itself on a 5-edge DAG.
    g=FrameGraph(4,adj=[[1,2],[2,3],[3],[]])
    m=np.eye(2,dtype='float32')[np.array(list(itertools.product(range(2),repeat=2)))]
    p=torch.tensor(m[np.array(list(itertools.product(range(4),repeat=5)))])
    ns=torch.ones(len(p),4)*2
    allpos=PathPlan(g,g.exhaustive()).residuals(p,ns).max(1).values>0
    cert=PathPlan(g,g.dfs).residuals(p,ns).max(1).values>0
    assert 0<cert.sum()<len(p) and torch.equal(allpos,cert)


@pytest.mark.parametrize('g',[FrameGraph(9,(1,2,4)),FrameGraph(11,(1,3,4),.22),triploid(2,3,2)])
@pytest.mark.parametrize('weighting',['all','matched'])
def test_moment_vs_enumeration(g,weighting):
    torch.manual_seed(24)
    logits=torch.randn(2,g.E,4,5,dtype=torch.float64,requires_grad=True)
    p=kernels(logits)
    ns=torch.full((2,g.n),4.)
    total=0
    oracle=0.
    for st,pairs in g.exhaustive().items():
        w=len(pairs) if weighting=='all' else len(g.dfs.get(st,[]))
        if not w:
            continue
        oracle=oracle+w*PathPlan(g,{st:pairs})(p,ns)
        total+=w
    oracle=oracle/total
    actual=MomentPlan(g,weighting=weighting,dtype=torch.float64)(p,ns)
    torch.testing.assert_close(oracle,actual,rtol=1e-10,atol=1e-11)
    a=torch.autograd.grad(oracle,logits,retain_graph=True)[0]
    b=torch.autograd.grad(actual,logits)[0]
    torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-11)


def test_block_reread():
    g=FrameGraph(10)
    torch.manual_seed(7)
    p=kernels(torch.randn(1,g.E,3,4))
    direct=[]
    def product(path):
        val=p[:,path[0]]
        for i in path[1:]:
            val=val@p[:,i]
        return val
    for pairs in g.dfs.values():
        for l,r in pairs:
            direct.append((product(l)-product(r)).square().sum()/3)
    value=PathPlan(g,g.dfs)(p,torch.full((1,g.n),3.))
    torch.testing.assert_close(value,torch.stack(direct).mean())


def test_assignment():
    p=np.array([[[[.6,.35,.05],[.85,.01,.14]]]])
    assert np.array_equal(assign(p,.1),[[[1,0]]])
    assert np.array_equal(assign(p,.5),[[[2,0]]])
    rows=np.array([[[True,True]]])
    c=counts(assign(p,.5),np.array([[[1,0]]]),rows)
    assert c.tolist()==[[1,1,2]] and float(f1(c)[0])==2/3
    assert float(f1(counts(assign(p,.1),np.array([[[0,1]]]),rows))[0])==0.
    x=generate('probe',13)
    g=FrameGraph()
    y=truth(x.identity,g.edges)
    pred=truth_matrices(x.identity,g.edges)[:,:,:-1]
    out,_,_=score(pred,.2,y,subgroups(x,g))
    assert out['f1_overall']==1 and out['rejected']==out['true_exit']


def test_equivariance_and_mask():
    g=FrameGraph(9)
    d=Dataset(generate('probe',4,frames=9),g)
    torch.manual_seed(2)
    net=PairGNN()
    ix=torch.arange(4)
    logits=d.forward(net,ix)
    p=kernels(logits)
    torch.testing.assert_close(p.sum(-1),torch.ones_like(p[...,0]))
    assert (p[:,:,-1,-1]==1).all()
    assert (p[:,:,:-1,-1][~d.valid[:,d.src]]==1).all()
    perms=torch.stack([torch.randperm(12) for _ in range(9)])
    pp=torch.cat([perms,torch.full((9,1),12)],1)
    d.x=d.x[:,torch.arange(9)[:,None],perms]
    d.valid=d.valid[:,torch.arange(9)[:,None],perms]
    q=kernels(d.forward(net,ix))
    expected=p[:,torch.arange(g.E)[:,None,None],pp[d.src,:,None],pp[d.dst,None,:]]
    torch.testing.assert_close(q,expected,atol=2e-6,rtol=2e-5)
    ns=d.n_src
    checks=PathPlan(g,g.dfs)
    torch.testing.assert_close(checks(q,ns),checks(p,ns))


def test_presample():
    d=Dataset(generate('probe',14,frames=10),FrameGraph(10),fraction=.1)
    a=OptimizerRun(d,'mc',11,1.,4,5)
    b=OptimizerRun(d,'mc',11,1.,4,5)
    b.presample()
    assert a.init_hash==b.init_hash and torch.equal(a.order,b.order)
    for _ in range(5):
        torch.testing.assert_close(a.step(),b.step(),rtol=1e-7,atol=1e-7)


def test_triangle_free_zero():
    g=FrameGraph(8,(2,3))
    assert len(g.dfs)>0 and not g.triangles
    p=torch.randn(2,g.E,2,2,requires_grad=True)
    z=PathPlan(g,g.triangles)(p,torch.ones(2,g.n))
    z.backward()
    assert z.item()==0 and (p.grad==0).all()
