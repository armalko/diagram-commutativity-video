"""Post-hoc check of what a rooted comparison can observe in real assignments.

The baseline checks *every* path from source 0 on its reachable graph. We also
allow both indegree-zero sources, 0 and 1, to cover the full graph. A discrepancy
in a row outside all those images cannot be seen by precomposition from them.
This diagnostic enumerates paths on the 16-frame graph, independently of DFS.
"""
from math import comb
from pathlib import Path
import argparse
import json
import numpy as np
from commtrack.graphs import FrameGraph
from partial import as_maps,compare,extend
from verification import writecsv


def all_products(a,g):
    cache={}
    def get(p):
        if len(p)==1:
            return a[:,p[0]]
        if p not in cache:
            cache[p]=extend(get(p[:-1]),a[:,p[-1]])
        return cache[p]
    for s in range(g.n):
        for t in range(s+1,g.n):
            n=g.count[s][t]
            if n:
                yield s,t,np.stack([get(g.path(s,t,i)) for i in range(n)])


def metrics(a,g):
    """One count per (source vertex, real source row, target vertex).

    Unused inputs map to bottom, so a disagreement implies a real source row.
    A row reached by either root along even one path is considered observable.
    """
    B,_,D=a.shape
    k=D-1
    incoming=np.zeros((B,g.n,D),bool)
    incoming[:,:2]=True
    strict=np.zeros((B,g.n),int)
    conflict=np.zeros_like(strict)
    invisible=np.zeros_like(strict)
    hidden_defined=np.zeros_like(strict)
    for s,t,y in all_products(a,g):
        if s<2:
            incoming[np.arange(B)[None,:,None],t,y]=True
        lo,hi=y.min(0),y.max(0)
        bad=(lo!=hi)
        real=(np.where(y==k,0,y).max(0)>lo)
        strict[:,s]+=bad.sum(-1)
        conflict[:,s]+=real.sum(-1)
        invisible[:,s]+=(bad&~incoming[:,s]).sum(-1)
        hidden_defined[:,s]+=(real&~incoming[:,s]).sum(-1)
    roots=strict[:,:2].sum(1)
    zero=strict[:,0]
    subset=[x for x in range(g.n) if g.count[0][x]]
    connected=strict[:,subset].sum(1)
    supported=conflict[:,subset].sum(1)
    total=strict.sum(1)
    # Independent check of the strict decision by three choices of DFS starts.
    for sources,counts in [([0],zero),([0,1],roots),(subset,connected),(range(g.n),total)]:
        checks={k:v for k,v in g.dfs.items() if k[0] in sources}
        np.testing.assert_array_equal(compare(g,a,checks)[0]>0,counts>0)
    assert np.all((roots!=0)|(invisible.sum(1)==total))
    return dict(strict=total,defined=conflict.sum(1),invisible=invisible.sum(1),
                invisible_defined=hidden_defined.sum(1),root0=zero,reachable=connected,
                reachable_defined=supported,both=roots)


def summarize(rows):
    result={}
    for data in ('mot17','mot20'):
        sel=[r for r in rows if r['dataset']==data]
        count=lambda key:sum(r[key]>0 for r in sel)
        def sub(arm,full):
            misses=[r for r in sel if r[arm]==0 and r[full]>0]
            return dict(predictions=len(misses),
                distinct_clips=len(set((r['scene'],r['clip']) for r in misses)))
        result[data]=dict(clips_by_seed=len(sel),strict_failures=count('strict'),
            root0_failures=count('root0'),reachable_failures=count('reachable'),
            root0_missed_on_reachable=sub('root0','reachable'),
            root0_missed_with_defined_conflict=sub('root0','reachable_defined'),
            two_root_failures=count('both'),two_root_missed=sub('both','strict'),
            two_root_missed_with_defined_conflict=sub('both','defined'),
            with_hidden_defined_conflict=count('invisible_defined'),
            triples={key:sum(r[key] for r in sel) for key in
                     ['strict','invisible','defined','invisible_defined']})
    return result


def case(root,g):
    folder=root/'votes/real/04/23'
    ref=as_maps(np.load(root/'real/04/ce_23/pred.npz')['assignment'][[13]])
    bottom=ref.shape[-1]-1
    trace={}
    passed={'0':True,'1':True}
    for s,t,y in all_products(ref,g):
        if s<2:
            passed[str(s)] &= bool(np.all(y==y[0]))
            if t==7:
                image=sorted(set(map(int,y.flatten()))-{bottom})
                trace[str(s)]=dict(paths=len(y),image=image)
    records={}
    paths=[g.path(7,12,j) for j in range(g.count[7][12])]
    for info in json.loads((folder/'stats.json').read_text()):
        name=info['method']
        m=as_maps(np.load(folder/(name+'.npz'))['prediction'][13])
        if name=='ce':
            ce_replay=bool(np.array_equal(m,ref[0]))
        rows=[]
        for p in paths:
            row=[9]
            for e in p:
                row.append(int(m[e,row[-1]]))
            rows.append([None if i==bottom else i for i in row])
        records[name]=dict(beta=info['weight'],rows=rows)
    return dict(scene='04',seed=23,clip=13,start=7,source_row=9,target=12,
          incoming=trace,root_agrees=passed,ce_replay=ce_replay,
          frames=[[7]+[g.edges[e][1] for e in p] for p in paths],
          variants=records,
          comparisons={str(s):dict(dfs=sum(len(v) for k,v in g.dfs.items() if k[0]==s),
             exhaustive=sum(comb(x,2) for x in g.count[s])) for s in (0,1)})


def proxy(witness):
    """Verify only the selected example against the numeric annotations."""
    from mot17 import read_sequence,verify_archive
    verify_archive()
    record=read_sequence('04')
    index=witness['clip']
    identities=record['identity'][index]
    pid=identities[7,9]
    hits=np.where(identities[12]==pid)[0]
    assert 0<=pid<100000 and len(hits)==1
    linked=np.where((identities==pid).any(axis=-1))[0]
    assert 0<=identities[12,17]<100000 and identities[12,17]!=pid
    return dict(first_step_with_proxy=int(linked[0]),correct_target=int(hits[0]),
        frame_stride=record['stride'],frames=[int(1+(16*index+i)*record['stride']) for i in [7,9,12]],
        detections_at_step_7=int((identities[7]>=0).sum()),
        proxy_continuous_via_9=bool(identities[9,4]==pid))


def main(root,with_proxy):
    out=root/'tables'
    out.mkdir(parents=True,exist_ok=True)
    g=FrameGraph()
    rows=[]
    for dataset,base in [('mot17',root/'real'),('mot20',root/'mot20/all')]:
        for scene in sorted(base.glob('[0-9][0-9]')):
            for seed in (11,23,47):
                f=scene/f'ce_{seed}'/'pred.npz' if dataset=='mot17' else scene/str(seed)/'ce.npz'
                a=as_maps(np.load(f)['assignment'])
                result=metrics(a,g)
                rows.extend(dict(dataset=dataset,scene=scene.name,seed=seed,clip=i,
                       **{k:int(v[i]) for k,v in result.items()}) for i in range(len(a)))
    assert len(rows)==(98+185)*3
    summary=summarize(rows)
    witness=case(root,g)
    if with_proxy:
        (out/'root_proxy.json').write_text(json.dumps(proxy(witness),indent=2)+'\n')
    writecsv(out/'root_coverage.csv',rows)
    (out/'root_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'root_witness.json').write_text(json.dumps(witness,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--proxy',action='store_true',help='Read the checked numeric MOT17 archive for one case')
    args=p.parse_args()
    main(args.root,args.proxy)
