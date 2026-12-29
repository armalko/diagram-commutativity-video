"""Hard partial-map experiment. Can be run offline from the released archive."""
from dataclasses import asdict
from itertools import product
from pathlib import Path
import argparse
import json
import numpy as np
from commtrack.graphs import FrameGraph,triploid
from forks import ForkPlan
from partial import compare,merge_verify,as_maps
from verification import writecsv

def exhaust():
    g=triploid(1,3,1)
    p=ForkPlan(g.n,g.edges)
    maps=[(x,y,2) for x in range(3) for y in range(3) if x!=y or x==2]
    m=np.array(list(product(maps,repeat=6)),dtype='int8')
    strict,weak=compare(g,m,g.exhaustive())
    for test,reference in [(True,strict>0),(False,weak>0)]:
        for z,expected in zip(m,reference):
            ok,_,_,_=p.run(z.tolist(),test)
            assert ok!=expected
    return dict(labellings=len(m),strict_failures=int((strict>0).sum()),
        incompatible=int((weak>0).sum()),mismatches=0)

def records(root,out):
    g=FrameGraph()
    plan=ForkPlan(g.n,g.edges)
    rows=[]
    proofs=[]
    for scene in sorted((root/'real').glob('[0-9][0-9]')):
        for seed in [11,23,47]:
            f=scene/f'ce_{seed}'/'pred.npz'
            a=as_maps(np.load(f)['assignment'])
            strict,masked=compare(g,a,g.dfs)
            partial=merge_verify(g,a)
            for i,m in enumerate(a):
                maps=m.tolist()
                ok,w,work,peak=plan.run(maps,False,True)
                assert ok==partial[i]
                if w:
                    assert plan.validate(maps,w)
                rigid,q,_,_=plan.run(maps,True,True)
                assert rigid==(strict[i]==0)
                if q:
                    assert plan.validate(maps,q,strict=True)
                key=dict(scene=scene.name,seed=seed,clip=i)
                rows.append(dict(**key,compatible=int(ok),commutes=int(rigid),
                     masked_miss=int(not ok and masked[i]==0),proposals=work,peak_states=peak))
                if not ok and masked[i]==0:
                    proofs.append(dict(**key,**asdict(w)))
    assert len(rows)==294
    writecsv(out/'fork_mot17.csv',rows)
    (out/'fork_witnesses.json').write_text(json.dumps(proofs,indent=2)+'\n')
    return dict(clips_by_seed=len(rows),incompatible=sum(1-x['compatible'] for x in rows),
        strict_failures=sum(1-x['commutes'] for x in rows),masked_misses=len(proofs),
        mismatches=0)

def stress(out):
    rows=[]
    for n in (16,64,256,1024,4096,16384):
        for domain in ('gaps','fan'):
            edges=([(s,s+h) for s in range(n) for h in (2,3,5) if s+h<n] if domain=='gaps' else
                [(s,t) for s in range(n-1) for t in sorted({s+1,n-1})])
            p=ForkPlan(n,edges)
            # All paths agree, including an irreversible collapse of one state.
            a=[tuple(list(range(11))+[12,12])]*len(edges)
            ok,_,work,peak=p.run(a)
            assert ok
            rows.append(dict(graph=domain,n=n,edges=p.E,width=p.width,k=12,proposals=work,
                        peak_states=peak,dfs=n*n-10*n+26 if domain=='gaps' else (n-2)*(n-1)//2))
    writecsv(out/'fork_scale.csv',rows)

def main(root):
    out=root/'tables'
    out.mkdir(exist_ok=True,parents=True)
    small=exhaust()
    real=records(root,out)
    stress(out)
    summary=dict(finite=small,mot17=real)
    print(summary)
    (out/'fork_audit.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results'))
    main(p.parse_args().root)
