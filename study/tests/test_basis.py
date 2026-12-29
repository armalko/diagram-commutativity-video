from commtrack.graphs import FrameGraph,triploid
from basis import minimal,verify_minimum,stats

def test_binary_labels_all_five_vertex_dags():
    r=verify_minimum()
    assert r['dags']==1024
    assert r['boolean_labellings']==3**10

def test_temporal_count_and_triploid():
    for n in range(6,25):
        g=FrameGraph(n)
        for mode in ('short','dfs'):
            checks=minimal(g,mode)
            assert sum(map(len,checks.values()))==2*(n-5)+(n-6)
            assert all(len(c)==(2 if t-s==5 else 1) and t-s in [5,6] for (s,t),c in checks.items())
    for a,b,c in [(2,2,2),(4,4,4),(2,3,7)]:
        assert stats(triploid(a,b,c))['minimum']==a*c*(b-1)
