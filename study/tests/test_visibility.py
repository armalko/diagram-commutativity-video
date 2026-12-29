import numpy as np
from commtrack.scenes import generate,truth
from commtrack.graphs import FrameGraph
from visibility import subgroup_masks,budgets
from partial import as_maps,path_product


def test_same_budget_and_endpoint_quotas():
    g=FrameGraph()
    for seed in (11,23,47):
        m=budgets(g,seed)
        assert {s:sum(map(len,p.values())) for s,p in m.items()}=={
          'ce':0,'root':21,'two':40,'split':40,'mc40':40,'dfs':122,'mc':122}
        quota=lambda p:{k:len(v) for k,v in p.items()}
        assert quota(m['mc40'])==quota(m['split'])
        assert set(s for s,_ in m['two'])=={0,1}
        assert all(p[0]!=q[0] for pairs in m['split'].values() for p,q in pairs)


def test_source_rows_reachable_by_any_path():
    g=FrameGraph(10)
    scene=generate('test',8,frames=10)
    y=truth(scene.identity,g.edges)
    rng=np.random.default_rng(11)
    y[rng.random(y.shape)<.25]=y.shape[-1]
    groups=subgroup_masks(scene,g,y)
    m=as_maps(y)
    for root in [0,1]:
        for s in range(root+1,g.n):
            for i in range(g.count[root][s]):
                targets=path_product(m,g.path(root,s,i))
                for b in range(len(scene)):
                    for e in np.where(g.src==s)[0]:
                        for row in set(targets[b])-{y.shape[-1]}:
                            assert not groups['no_root'][b,e,row]
    for s in range(2,g.n):
        if not g.adj[s]:
            continue
        e=g.idx[s,g.adj[s][0]]
        for b in range(len(scene)):
            seen=set(scene.identity[b,:2].flatten())
            reached=set()
            for r in (0,1):
                for j in range(g.count[r][s]):
                    reached.update(path_product(m,g.path(r,s,j))[b])
            for row in np.where(scene.valid[b,s])[0]:
                assert groups['reachable'][b,e,row]==(row in reached)
                assert groups['present'][b,e,row]==(scene.identity[b,s,row] in seen)
    assert np.all(groups['early'].astype(int)+groups['new']+groups['present']==groups['all'].astype(int))
    assert np.all(groups['early'].astype(int)+groups['no_root']+groups['reachable']==groups['all'].astype(int))
