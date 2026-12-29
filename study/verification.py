"""Hard path checks, analytic rare-route power, and a reproducible small oracle."""
import csv
import json
from math import comb
from pathlib import Path
from collections import defaultdict
import numpy as np
from commtrack.graphs import FrameGraph,triploid
from commtrack.scenes import generate,truth
from partial import as_maps, compare, merge_verify, minimal


def writecsv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def exhaust():
    g=triploid(1,3,1)
    # Seven partial one-to-one maps on a two-point set.
    opts=np.array([[x,y,2] for x in range(3) for y in range(3) if x!=y or x==2],dtype='int8')
    m=opts[np.indices([7]*6,dtype='int8').reshape(6,-1).T]
    ok=merge_verify(g,m)
    s,b=compare(g,m,g.dfs)
    p=compare(g,m,g.exhaustive())[1]
    r=dict(labellings=len(ok),incompatible=int((~ok).sum()),masked_false_passes=int(((~ok)&(b==0)).sum()),
           strict_false_rejections=int((ok&(s>0)).sum()),merge_errors=int(((p==0)!=ok).sum()))
    assert r['merge_errors']==0
    g0,m0=minimal()
    assert (not merge_verify(g0,m0)[0]) and compare(g0,m0,g0.dfs)[1][0]==0
    return r


def planted(n=512,reps=64):
    """Swap two real links on one edge. This preserves per-edge cardinality.

    Some changes have no witness in the DAG. Score them separately from
    disagreements. Use the same corrupted tensors for all methods.
    """
    records=[]
    gseed=4503
    for gname,g in [('base',FrameGraph()),('sparse',FrameGraph(drop=.2)),
                    ('no_triangles',FrameGraph(gaps=(2,3)))]:
        x=generate('challenge',n)
        rng=np.random.default_rng(gseed)
        y=truth(x.identity,g.edges)
        m=as_maps(y)
        assert not compare(g,m,g.dfs)[0].any()
        k=m.shape[-1]-1
        changes=rng.integers(0,g.E,n)
        for i,e in enumerate(changes):
            # The generator always has at least two continuous tracks.
            a,b=rng.choice(np.flatnonzero(y[i,e]<k),2,replace=False)
            m[i,e,[a,b]]=m[i,e,[b,a]]
        # Use the actual exhaustive oracle for the smaller graphs. Grouping
        # by target, a star of comparisons between all paths is sufficient.
        oracle={}
        for s,row in enumerate(g.count):
            for t,N in enumerate(row):
                if N>=2:
                    ref=g.path(s,t,0)
                    oracle[s,t]=[(ref,g.path(s,t,j)) for j in range(1,N)]
        det=compare(g,m,oracle)[0]>0
        root={st:p for st,p in g.dfs.items() if st[0]==0}
        all_checks={'root':root,'triangles':g.triangles,'dfs':g.dfs}
        for method in ['root','triangles','dfs','mc']:
            trials=reps if method=='mc' else 1
            outcomes=[]
            for _ in range(trials):
                checks=g.random_pairs(rng) if method=='mc' else all_checks[method]
                found=compare(g,m,checks)[0]>0
                assert not (found&~det).any()
                if method=='dfs':
                    assert np.array_equal(found,det)
                outcomes.append(found)
            outcomes=np.stack(outcomes)
            records.append(dict(graph=gname,method=method,clips=n,detectable=int(det.sum()),
                trials=trials,comparisons=sum(map(len,checks.values())),recall=float(outcomes[:,det].mean()),
                all_corruptions=float(outcomes.mean())))
    return records


def shortcuts():
    """A single bad edge (0,T-1) plus a consistent graph on the other edges."""
    out=[]
    for n in [8,10,12,14,16,18,20,22,24,28,32]:
        base=FrameGraph(n)
        adj=[r[:] for r in base.adj]
        adj[0].append(n-1)
        g=FrameGraph(n,adj=adj)
        N=g.count[0][-1]
        b=len(g.dfs[0,n-1])
        avoid=comb(comb(N-1,2),b)
        total=comb(comb(N,2),b)
        p=(total-avoid)/total
        m=np.broadcast_to(np.array([0,1,2,3],dtype=np.int8),(1,g.E,4)).copy()
        m[:,:,2]=3  # irreversible loss of the third identity
        m[0,g.idx[0,n-1],:2]=[1,0]
        assert compare(g,m,g.dfs)[0][0]>0
        # For squared row loss, the proportion of contradictory pairs is 2/N.
        out.append(dict(frames=n,paths=N,endpoint_checks=b,dfs_recall=1.,
                        mc_recall=p,mc_hit_500=1-(1-p)**500,
                        fraction_disagree=2/N))
    return out


def cost_table():
    rows=[]
    for n in [8,12,16,20,24,28,32,40,48,64]:
        g=FrameGraph(n)
        prefixes=set()
        operations=0
        for block in g.dfs.values():
            for pair in block:
                for path in pair:
                    operations+=len(path)-1
                    prefixes.update(path[:h] for h in range(2,len(path)+1))
        rows.append(dict(frames=n,edges=g.E,all_pairs=g.all_pairs,
                         total_paths=sum(sum(row)-1 for row in g.count),
                         dfs_count=sum(map(len,g.dfs.values())),
                         cached_products=len(prefixes),uncached_products=operations,
                         triangles=sum(map(len,g.triangles.values()))))
    return rows


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('results'))
    root=ap.parse_args().root
    root.mkdir(exist_ok=True,parents=True)
    d=exhaust()
    (root/'partial_check.json').write_text(json.dumps(d,indent=2))
    print(d)
    writecsv(root/'shortcuts.csv',shortcuts())
    writecsv(root/'costs.csv',cost_table())
    p=planted()
    writecsv(root/'planted.csv',p)
    for row in p:
        print(row['graph'],row['method'],row['detectable'],round(row['recall'],4))


if __name__=='__main__':
    main()
