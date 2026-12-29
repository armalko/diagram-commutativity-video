from itertools import combinations,product
import numpy as np
import pytest
from commtrack.graphs import FrameGraph
from certificates import bounds,exhaustive_width,tree,tree_checks,constants

@pytest.mark.parametrize('mode',['dfs','reverse','first','last','height'])
def test_true_diameters(mode):
    g=FrameGraph(11,gaps=(1,2,4),drop=.21,seed=154)
    rng=np.random.default_rng(239)
    a=rng.lognormal(size=(5,g.E,4,4))
    a[:,:,-1]=np.array([0.,0.,0.,1.])
    a/=a.sum(-1,keepdims=True)
    oracle={(s,t):w for s,t,w in exhaustive_width(g,a)}
    answer=list(bounds(g,a,mode=mode))
    no_alpha=list(bounds(g,a,mode=mode,contraction=False))
    assert len(oracle)==len(answer)==len(no_alpha)
    r=max(row[2].max() for row in answer)
    for (s,t,l,u,d),(s0,t0,l0,u0,d0) in zip(answer,no_alpha):
        assert (s,t)==(s0,t0)
        w=oracle[s,t]
        assert np.all(l<=w+1e-12)
        assert np.all(w<=u+1e-12)
        assert np.all(u<=u0+1e-12)
        assert np.all(d<=d0+1e-12)
        assert np.all(u0<=tree(g,s,mode)[3][t]*r+1e-12)

def test_reproduces_dfs():
    g=FrameGraph()
    c=tree_checks(g,'dfs')
    assert set(c)==set(g.dfs)
    assert all(set(c[key])==set(g.dfs[key]) for key in c)
    assert constants(g,'dfs')['diameter']==10
    assert constants(g,'height')['diameter']==7

def test_greedy_is_optimal():
    # Every labelled forward DAG on 5 vertices, every source and reference tree.
    edges=list(combinations(range(5),2))
    for mask in range(1,1<<len(edges)):
        adj=[[] for _ in range(5)]
        for bit,(i,j) in enumerate(edges):
            if mask&(1<<bit):
                adj[i].append(j)
        g=FrameGraph(5,adj=adj)
        for s in range(g.n):
            pred,_,opt_h,opt_w=tree(g,s,'height')
            vertices=sorted(pred)
            for choices in product(*(pred[v] for v in vertices)):
                h={s:0}
                w={s:0}
                for v,f in zip(vertices,choices):
                    c=sorted([h[u]+(u!=f) for u in pred[v]])
                    h[v]=c[-1]
                    w[v]=max(max(w[u] for u in pred[v]),sum(c[-2:]) if len(c)>=2 else 0)
                    assert opt_h[v]<=h[v] and opt_w[v]<=w[v]

@pytest.mark.parametrize('hard',[False,True])
def test_envelope(hard):
    from certificates import suffix_envelope,witness
    g=FrameGraph(12,gaps=(2,3,4))
    rng=np.random.default_rng(238)
    A=rng.lognormal(size=(4,g.E,6,6))
    A[:,:,-1]=np.eye(6)[-1]
    A/=A.sum(-1,keepdims=True)
    if hard:
        A=np.eye(6)[A.argmax(-1)]
    envelope={(s,t):v for s,t,v in suffix_envelope(g,A)}
    oracle=witness(g,A,g.exhaustive())
    assert set(envelope)==set(oracle)
    for k in oracle:
        assert np.all(oracle[k]<=envelope[k]+1e-10)
        if hard:
            np.testing.assert_array_equal(oracle[k],envelope[k])
