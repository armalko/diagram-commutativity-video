"""Embed computed slider states in an offline teaching demonstration."""
from pathlib import Path
import json
import argparse
import numpy as np
from commtrack.graphs import FrameGraph
from partial import as_maps

def conflicts(root):
    """Collect every path for one certified contradicting input in each missed clip."""
    g=FrameGraph()
    records=json.loads((root/'tables/fork_witnesses.json').read_text())
    summary=json.loads((root/'tables/fork_audit.json').read_text())['mot17']
    assert len(records)==summary['masked_misses']==9
    assert summary['incompatible']==238 and summary['clips_by_seed']==294
    assert len(set((p['scene'],p['clip']) for p in records))==6
    cases=[]
    for w in records:
        src,tgt=w['source'],w['target']
        with np.load(root/'real'/w['scene']/f"ce_{w['seed']}"/'pred.npz') as f:
            a=as_maps(f['assignment'][w['clip']])
        paths=[]
        ids={}
        for i in range(g.count[src][tgt]):
            path=g.path(src,tgt,i)
            ids[path]=i
            d=w['row']
            trace=[d]
            for e in path:
                d=int(a[e,d])
                trace.append(None if d==a.shape[-1]-1 else d)
            paths.append(dict(frames=[src]+[g.edges[e][1] for e in path],rows=trace))
        selected=[0,ids[tuple(w['left'])],ids[tuple(w['right'])]]
        assert [paths[i]['rows'][-1] for i in selected]==[None]+w['outcomes']
        assert len({p['rows'][-1] for p in paths})==3
        cases.append(dict(scene=w['scene'],clip=w['clip'],seed=w['seed'],
                          paths=paths,selected=selected))
    return cases

def build(data,out,root=Path('results')):
    obj=json.loads(data.read_text())
    assert all(k in obj for k in ['repair','damage'])
    for k,ex in obj.items():
        scores=ex['answers']
        assert scores[5]['beta']==2
        assert len(scores)==10 and len(ex['terms'])==5
        assert [scores[0]['correct'],scores[5]['correct']]==([0,2] if k=='repair' else [2,0])
    text=Path('demo_template.html').read_text().replace('__DATA__',json.dumps(obj,separators=(',',':')))
    text=text.replace('__CONFLICTS__',json.dumps(conflicts(root),separators=(',',':')))
    witness=json.loads((root/'tables/root_witness.json').read_text())
    proxy=json.loads((root/'tables/root_proxy.json').read_text())
    assert all(witness['root_agrees'].values()) and witness['ce_replay']
    assert all(9 not in x['image'] for x in witness['incoming'].values())
    assert [x[-1] for x in witness['variants']['ce']['rows']]==[21,21,17]
    assert proxy['correct_target']==21 and proxy['detections_at_step_7']==23
    text=text.replace('__ROOTS__',json.dumps(dict(**witness,proxy=proxy),separators=(',',':')))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(text)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('artifacts/examples.json'))
    p.add_argument('--out',type=Path,default=Path('artifacts/demo/crossing.html'))
    p.add_argument('--root',type=Path,default=Path('results'))
    a=p.parse_args()
    build(a.data,a.out,a.root)
