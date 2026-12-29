import pytest
import numpy as np
from commtrack.graphs import FrameGraph
from fast_votes import CompiledTreeVotes, FactoredTreeVotes
from votes import votes
from certificates import tree_checks
from cycle_controls import breadth_checks

@pytest.mark.parametrize('dtype',[np.float32,np.float64])
@pytest.mark.parametrize('seed',[8,14,16,24])
def test_compiled_vote_equivalence(dtype,seed):
    g=FrameGraph(seed,drop=0. if seed in [16,24] else .15,seed=seed)
    rng=np.random.default_rng(seed)
    a=rng.normal(size=(4,g.E,6,7))*2
    p=np.exp(a-a.max(-1,keepdims=True))
    p=(p/p.sum(-1,keepdims=True)).astype(dtype)
    for name,checks in [('dfs',g.dfs),('reverse',tree_checks(g,'reverse')),
             ('height',tree_checks(g,'height')),('breadth',breadth_checks(g))]:
        plan=CompiledTreeVotes(g,checks)
        if name in ('dfs','reverse','breadth'):
            assert plan.extra_suffixes==0
        actual=plan(p)
        target,num=votes(p,g,checks)
        plan2=FactoredTreeVotes(g,checks)
        assert np.array_equal(num,plan2.num)
        np.testing.assert_allclose(plan2(p),target,atol=2e-6 if dtype==np.float32 else 1e-13)
        assert np.array_equal(plan.num,num)
        np.testing.assert_allclose(actual,target,atol=2.e-6 if dtype==np.float32 else 1e-13)
        # A held-out edge is absent from all its incoming evidence.
        z=p.copy()
        z[:,0]=0
        np.testing.assert_allclose(plan(z)[:,0],actual[:,0],atol=2e-6 if dtype==np.float32 else 1e-13)

def test_reject_shared_suffix():
    g=FrameGraph(4,gaps=(1,2))
    a,b=g.idx[(0,1)],g.idx[(1,2)]
    c,h=g.idx[(0,2)],g.idx[(2,3)]
    with pytest.raises(ValueError):
        CompiledTreeVotes(g,{(0,3):[((a,b,h),(c,h))]})
