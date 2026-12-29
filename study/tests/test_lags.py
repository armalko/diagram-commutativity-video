from collections import Counter
from itertools import combinations
import numpy as np
import pytest
import torch
from commtrack.graphs import FrameGraph
from commtrack.model import kernels
from commtrack.paths import PathPlan
from votes import votes
from lag_plan import LagPlan
from lag_loss import LagLoss

def test_exact_multiset_of_paths_and_sources():
    for r in range(1,6):
        for gaps in combinations(range(1,7),r):
            for n in [7,11,16,19]:
                g=FrameGraph(n,gaps=gaps)
                p=LagPlan(n,gaps)
                direct=Counter(pair for c in g.dfs.values() for pair in c)
                assert Counter(p.expand())==direct
                assert p.count==sum(direct.values())

@pytest.mark.parametrize('n,gaps',[(16,(2,3,5)),(17,(2,3,5)),(24,(2,3,5)),
          (19,(1,3,5)),(19,(4,6)),(17,(3,4,8)),(24,(4,7,9)),(8,(5,6)),(7,(2,3))])
def test_exact_lag_loss_gradient_and_votes(n,gaps):
    torch.set_num_threads(2)
    g=FrameGraph(n,gaps=gaps)
    rng=np.random.default_rng(251)
    mask=rng.uniform(size=(3,n,5))>.32
    mask[1,3]=False
    score=rng.standard_normal((3,g.E,5,6))*2
    score[...,:-1][~(mask[:,g.src,:,None]&mask[:,g.dst,None,:])]=-1.e4
    z=torch.tensor(score,dtype=torch.float64,requires_grad=True)
    live=torch.tensor(mask.sum(-1),dtype=torch.float64)
    def both(plan):
        a=plan(kernels(z),live)
        return a,torch.autograd.grad(a,z)[0]
    val,grad=both(PathPlan(g,g.dfs))
    for parallel in (False,True):
        plan=LagLoss(n,gaps,parallel=parallel)
        x,d=both(plan)
        torch.testing.assert_close(val,x,rtol=1e-12,atol=1e-13)
        torch.testing.assert_close(grad,d,rtol=1e-12,atol=1e-13)
    p=z.softmax(-1).detach().numpy()
    original,c=votes(p,g,g.dfs)
    plan=LagPlan(n,gaps)
    np.testing.assert_array_equal(plan.num,c)
    np.testing.assert_allclose(plan.votes(p),original,atol=1e-13)
