"""Small exact families of path equations in a topologically ordered simple DAG.

The construction uses connected components of each open reachability interval.
It is the acyclic homotopy-basis viewpoint (Murota 1984, Murota & Fujishige
1987). See THEORY.md for the proof and the convention on allowed queries.
"""
from collections import defaultdict
from itertools import combinations
from commtrack.graphs import FrameGraph,triploid
from fast_votes import common_prefix

def interval(g,s,t):
    """Class 0 is reserved for a direct edge. Internal classes start at 1."""
    candidates={v for v in range(s+1,t) if g.count[s][v] and g.count[v][t]}
    comp={}
    for v in sorted(candidates):
        prior=[u for u in candidates if u<v and (u,v) in g.idx]
        if prior:
            c=min(comp[u] for u in prior)
            merging={comp[u] for u in prior}
            if len(merging)>1:
                for a in comp:
                    if comp[a] in merging:
                        comp[a]=c
            comp[v]=c
        else:
            comp[v]=v+1
    classes=set(comp.values())
    if (s,t) in g.idx:
        classes.add(0)
    return comp,sorted(classes)

def minimal(g,mode='dfs'):
    """Either a subset of the original checks, or a star centered on a short path."""
    if mode not in ('dfs','short'):
        raise ValueError(mode)
    result={}
    for s in range(g.n):
        for t in range(s+1,g.n):
            if g.count[s][t]<2:
                continue
            comp,groups=interval(g,s,t)
            if len(groups)<=1:
                continue
            def label(path):
                return 0 if len(path)==1 else comp[g.edges[path[0]][1]]
            if mode=='dfs':
                forest={c:c for c in groups}
                checks=[]
                for p,q in g.dfs[s,t]:
                    u,v=forest[label(p)],forest[label(q)]
                    if u!=v:
                        checks.append((p,q))
                        forest={a:v if b==u else b for a,b in forest.items()}
                assert len(checks)==len(groups)-1
            else:
                # Shortest path through each connected component. No
                # enumeration of all parallel paths is required.
                best={}
                if 0 in groups:
                    best[0]=(g.idx[s,t],)
                path={s:()}
                for v in sorted(comp):
                    path[v]=min((p+(g.idx[u,v],) for u,p in path.items() if (u,v) in g.idx),
                                key=lambda x:(len(x),x))
                    if (v,t) in g.idx:
                        q=path[v]+(g.idx[v,t],)
                        c=comp[v]
                        if c not in best or (len(q),q)<(len(best[c]),best[c]):
                            best[c]=q
                reps=sorted(best.values(),key=lambda z:(len(z),z))
                assert len(reps)==len(groups)
                checks=[(reps[0],q) for q in reps[1:]]
            result[s,t]=checks
    return result

def split_only(g):
    """Keep the DFS comparisons whose first edges differ."""
    return {k:[(p,q) for p,q in pairs if p[0]!=q[0]]
            for k,pairs in g.dfs.items() if any(p[0]!=q[0] for p,q in pairs)}

def verify_minimum(n=5):
    """All forward DAGs on n vertices. Boolean label 1 is identity, 0 maps to bottom.

    Truth tables are represented as Python integer bit sets. Even the DAG with
    ten edges has only 1024 labellings. Oracle checks all pairs.
    """
    edges=list(combinations(range(n),2))
    total=cases=necessary=0
    for m in range(1<<len(edges)):
        total+=1
        adj=[[] for _ in range(n)]
        for k,(u,v) in enumerate(edges):
            if m&(1<<k):
                adj[u].append(v)
        size=m.bit_count()
        cases+=2**size
        if not size:
            continue
        g=FrameGraph(n,adj=adj)
        truth=[sum(1<<j for j in range(2**size) if j&(1<<e)) for e in range(size)]
        def word(path):
            value=truth[path[0]]
            for a in path[1:]:
                value &= truth[a]
            return value
        def defects(checks):
            return [word(p)^word(q) for ps in checks.values() for p,q in ps]
        def union(z):
            bad=0
            for k in z:
                bad|=k
            return bad
        oracle=union(defects(g.exhaustive()))
        assert oracle==union(defects(g.dfs))==union(defects(split_only(g)))
        for mode in ['short','dfs']:
            dz=defects(minimal(g,mode))
            assert union(dz)==oracle
            for i,val in enumerate(dz):
                # Show an explicit labelling exposing exactly this omission.
                assert val & ~union(dz[:i]+dz[i+1:])
                necessary+=1
    return dict(dags=total,boolean_labellings=cases,essential_equations_in_both_families=necessary)

def stats(g):
    return dict(frames=g.n,edges=g.E,all_pairs=g.all_pairs,triangles=sum(map(len,g.triangles.values())),
                rank_connected=g.E-g.n+1,dfs=sum(map(len,g.dfs.values())),
                split=sum(map(len,split_only(g).values())),minimum=sum(map(len,minimal(g).values())))

if __name__=='__main__':
    import json
    from pathlib import Path
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    a=p.parse_args()
    a.root.mkdir(exist_ok=True,parents=True)
    result=verify_minimum()
    result['temporal']=[stats(FrameGraph(n)) for n in [8,12,16,24,32,48,64]]
    result['triploid']=stats(triploid())
    print(result)
    (a.root/'minimum.json').write_text(json.dumps(result,indent=2))
