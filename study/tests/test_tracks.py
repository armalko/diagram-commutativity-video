import numpy as np
from scipy.optimize import linear_sum_assignment
from commtrack.graphs import FrameGraph
from tracks import Evidence,assemble,windows,identity_hits

def test_no_duplicate_time():
    ids,summary=assemble(np.array([0,0,1,2]),[0,1,2,0],[2,2,3,3],[.8,.91,.76,.6])
    assert ids[0]!=ids[1] and ids[1]==ids[2]==ids[3]
    assert summary['rejected']==2

def test_identity_matches_independent_dense_solver():
    rng=np.random.default_rng(6758)
    for n,m in [(9,8),(3,15),(13,4),(1,14),(1,1)]:
        a=rng.integers(0,9,size=(n,m))
        i,j=np.nonzero(a)
        i2,j2=linear_sum_assignment(a,maximize=True)
        assert identity_hits(np.repeat(i,a[i,j]),np.repeat(j,a[i,j]))==a[i2,j2].sum()
    assert identity_hits([],[])==0

def test_identity_with_switch_and_missed_box():
    boxes=np.tile(np.array([[0,0,2,2],[4,4,3,3]]),(4,1,1))
    gold=np.tile(np.array([0,1]),(4,1))
    ev=Evidence(boxes,gold>=0,boxes,gold)
    src=np.arange(6)
    perfect=ev.score((src,src+2,np.ones(6)))
    assert perfect[:4]==[8,8,8,2]
    bad=ev.score((src,np.array([2,3,5,4,6,7]),np.ones(6)))
    assert bad[:4]==[4,8,8,2]
    valid=gold>=0
    valid[-1,-1]=False
    ev=Evidence(boxes,valid,boxes,gold)
    assert ev.score((src[:-1],src[:-1]+2,np.ones(5)))[:4]==[7,7,8,2]

def test_window_gives_every_link_once():
    g=FrameGraph()
    for n in [16,32,128]:
        start,rows=windows(n,g)
        edges=[(g.edges[i][0]+ox,g.edges[i][1]+ox) for ox,sel in zip(start,rows) for i in sel]
        assert len(set(edges))==len(edges)
        assert set(edges)==set(FrameGraph(n).edges)
