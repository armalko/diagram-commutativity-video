import numpy as np
from commtrack.graphs import FrameGraph,triploid
from votes import votes,combine
from cycle_controls import breadth_checks,forest_walks,cycle_walks,walk_votes,split_evidence

def test_tree_and_cycle_walks():
    for g in [FrameGraph(),triploid(2,2,2),FrameGraph(12,gaps=(1,))]:
        routes,rank=forest_walks(g)
        assert rank==g.E-g.n+1
        for paths in [routes,cycle_walks(g)[0]]:
            for e,options in enumerate(paths):
                for word in options:
                    u,v=g.edges[e]
                    seen={u}
                    for sym in word:
                        k=sym if sym>=0 else ~sym
                        assert k!=e
                        a,b=g.edges[k] if sym>=0 else g.edges[k][::-1]
                        assert u==a
                        assert b not in seen
                        seen.add(b)
                        u=b
                    assert u==v
        assert sum(map(len,breadth_checks(g).values()))==sum(map(len,g.dfs.values()))

def test_triangle_matches_path_votes():
    g=FrameGraph(3,gaps=(1,2))
    p=np.random.default_rng(151).random((3,g.E,5,6))
    p/=p.sum(-1,keepdims=True)
    direct,_=votes(p,g,g.dfs)
    for paths,checks in [forest_walks(g),cycle_walks(g)]:
        assert checks==1
        np.testing.assert_allclose(direct,walk_votes(p,paths))
    q=combine(p,direct,2)
    mass,dirn=split_evidence(p,q)
    np.testing.assert_allclose(mass.sum(-1),1.)
    np.testing.assert_allclose(dirn.sum(-1),1.)
    np.testing.assert_allclose(dirn[...,-1],p[...,-1])
    np.testing.assert_allclose(mass[...,-1],q[...,-1])
