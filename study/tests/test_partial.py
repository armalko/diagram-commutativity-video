import itertools
import numpy as np
import torch
import pytest
from commtrack.graphs import FrameGraph,triploid
from commtrack.paths import PathPlan
from commtrack.model import kernels
from commtrack.scenes import generate,truth_matrices
from partial import minimal,merge_verify,compare
from conflict import ConflictPlan
from mot17 import box_iou,associate


def test_missing_reference():
    g,m=minimal()
    assert compare(g,m,g.dfs)[1].item()==0
    assert compare(g,m,g.exhaustive())[1].item()==1
    assert not merge_verify(g,m).item()


def test_hard_partial_exhaustive():
    g=triploid(1,3,1)
    # 7 partial injections on two elements, 7^6 labellings exhaustively.
    opts=np.array([[x,y,2] for x in range(3) for y in range(3) if x!=y or x==2],dtype='int8')
    maps=opts[np.indices([7]*6,dtype='int8').reshape(6,-1).T]
    ok=merge_verify(g,maps)
    conflict=compare(g,maps,g.exhaustive())[1]
    ref=compare(g,maps,g.dfs)[1]
    assert np.array_equal(ok,conflict==0)
    assert ((~ok)&(ref==0)).sum()>0


@pytest.mark.parametrize('seed',[1,12,46])
def test_random_partial(seed):
    g=FrameGraph(9,(1,2,4),drop=.2,seed=seed)
    rng=np.random.default_rng(seed)
    maps=rng.integers(0,5,(64,g.E,5))
    maps[:,:,-1]=4
    gold=compare(g,maps,g.exhaustive())[1]==0
    assert np.array_equal(merge_verify(g,maps),gold)


@pytest.mark.parametrize('partial',[True,False])
def test_soft_conflict(partial):
    g=FrameGraph(10,(1,3,4),drop=.20,seed=54)
    torch.manual_seed(88)
    logits=torch.randn(2,g.E,3,4,dtype=torch.float64,requires_grad=True)
    p=kernels(logits)
    ns=torch.full((2,g.n),3.)
    est=ConflictPlan(g,partial=partial,dtype=torch.float64)(p,ns)
    target=0.
    for st,pairs in g.exhaustive().items():
        n=len(g.dfs.get(st,[]))
        plan=PathPlan(g,{st:pairs})
        m=plan.products(p)
        if partial:
            m=m[:,:,:-1,:-1]
        a,b=m[:,plan.left],m[:,plan.right]
        target+=n*((a.sum(-1)*b.sum(-1)-(a*b).sum(-1)).sum(-1)/3).mean()
    target=target/sum(map(len,g.dfs.values()))
    torch.testing.assert_close(est,target,rtol=1e-10,atol=1e-10)
    ea=torch.autograd.grad(est,logits,retain_graph=True)[0]
    eb=torch.autograd.grad(target,logits)[0]
    torch.testing.assert_close(ea,eb,atol=1e-10,rtol=1e-10)


def test_soft_ground_truth():
    g=FrameGraph()
    x=generate('probe',8,gap_probability=.25)
    p=torch.tensor(truth_matrices(x.identity,g.edges))
    n=torch.tensor(x.valid.sum(-1))
    assert abs(ConflictPlan(g)(p,n).item())<1e-6
    assert ConflictPlan(g,partial=False)(p,n).item()>.01


def test_assignment_iou():
    boxes=np.array([[10,20,30,40],[2,4,1,1],[1,2,3,1]],float)
    gt=np.array([[1,5,10,20,30,40],[1,8,20,20,2,4]])
    assert np.allclose(box_iou(boxes,boxes).diagonal(),1.)
    assert associate(boxes,gt).tolist()==[5,-1,-1]
    assert associate(boxes,gt[:0]).tolist()==[-1,-1,-1]
