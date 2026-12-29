"""Downstream identity evaluation. See tracking_protocol.md for interpretation."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from commtrack.model import PairGNN
from commtrack.evaluate import assign
from commtrack.graphs import FrameGraph
from commtrack.engine import Dataset
from commtrack.scenes import Scenes
from crosscheck import readnet
from mot17 import SEQS,verify_archive,read_sequence,read_numeric
from mot20 import ARCHIVE,TARGETS,verify_target
from run import savejson,csvout
from votes import options,votes,combine
from tracks import windows,Evidence,links

def flatten(x):
    return x.reshape((-1,*x.shape[2:]))

def data_for(name,seq):
    if name=='mot17':
        return read_sequence(seq),read_sequence(seq,'gt')
    return tuple(read_numeric(ARCHIVE,'MOT20Labels/train/MOT20-'+seq+'/',seq,kind,16,4401,0.)
                 for kind in ['det','gt'])

def read_config(name,seq,seed,root):
    if name=='mot17':
        records=json.loads((root/'votes/real'/seq/str(seed)/'stats.json').read_text())
        folder=root/'votes/real'/seq/str(seed)
        path=root/'real'/seq/f'ce_{seed}'/'weights.pt'
        key='prediction'
    else:
        folder=root/'mot20/all'/seq/str(seed)
        records=[r for r in json.loads((folder/'stats.json').read_text()) if r['threshold']==.35]
        path=root/'mot20'/f'ce_{seed}.pt'
        key='assignment'
    assert len(records)==7
    saved={r['method']:np.load(folder/(r['method']+'.npz'))[key] for r in records}
    return path,records[0]['threshold'],{r['method']:r['weight'] for r in records},saved

def compute(name,seq,seed,root,det,ev,out):
    path,tau,weights,saved=read_config(name,seq,seed,root)
    net=readnet(path,'cpu')
    graph=FrameGraph()
    start,chosen=windows(ev.nframes,graph)
    checks=options(graph,seed)
    valid=flatten(det['identity'])
    features=flatten(det['features'])
    edges={k:[] for k in checks}
    per_clip={k:[] for k in checks}
    differences={k:0 for k in checks}
    step=max(1,min(12,int(14000/det['k']**2)))
    for j in range(0,len(start),step):
        offsets=start[j:j+step]
        ix=np.asarray(offsets)[:,None]+np.arange(16)[None,:]
        z=Scenes(features[ix],valid[ix],None,None,None)
        d=Dataset(z,graph,'cpu')
        with torch.inference_mode():
            p=d.forward(net,torch.arange(len(offsets))).softmax(-1).numpy()
        for k,c in checks.items():
            rule=p if not weights[k] else combine(p,votes(p,graph,c,block=step)[0],weights[k])
            pred=assign(rule,tau)
            for i,t in enumerate(offsets):
                edges[k].append(links(rule[i],pred[i],ev.det_id,t,graph,chosen[j+i]))
                if t%graph.n==0:
                    differences[k]+=int((pred[i]!=saved[k][t//graph.n]).sum())
                    single=links(rule[i],pred[i],ev.det_id,t,graph)
                    per_clip[k].append(ev.score(single,t,t+graph.n))
        if (j//step)%35==0:
            print(name,seq,seed,min(j+step,len(start)),'/',len(start),'windows',flush=True)
    rows=[]
    for k in checks:
        raw=tuple(np.concatenate(part) for part in zip(*edges[k]))
        counts,ids=ev.score(raw,save_tracks=True)
        clip=np.asarray(per_clip[k])
        assert len(clip)==det['clips']
        assert np.array_equal(clip.sum(0)[1:3],counts[1:3])
        np.savez_compressed(out/(k+'.npz'),clips=clip,component=ids.astype('int32'))
        for level,vals in [('video',counts),('clip',clip.sum(0))]:
            m,p,g,tr,num,reject=map(int,vals)
            rows.append(dict(dataset=name,scene=seq,seed=seed,method=k,level=level,
                threshold=tau,beta=weights[k],frames=ev.nframes,clips=len(clip),idtp=m,pred=p,gt=g,
                idf1=2.*m/max(1,p+g),tracks=tr,proposals=num,rejected=reject,backend_diff=differences[k]))
    savejson(out/'stats.json',rows)
    print(name,seq,seed,' | '.join(f"{r['method']} {r['idf1']:.4f}" for r in rows if r['level']=='video'),
          'assignment differences',sum(differences.values()),flush=True)
    return rows

def run(a):
    torch.set_num_threads(3)
    verify_archive()
    verify_target(False)
    out=a.root/'tracks'
    out.mkdir(exist_ok=True)
    rows=[]
    for name,seqs in [('mot17',SEQS),('mot20',TARGETS)]:
        for seq in seqs:
            det,gt=data_for(name,seq)
            ev=Evidence(flatten(det['raw']),flatten(det['identity'])>=0,
                        flatten(gt['raw']),flatten(gt['identity']))
            for seed in [11,23,47]:
                folder=out/name/seq/str(seed)
                folder.mkdir(parents=True,exist_ok=True)
                if (folder/'stats.json').exists():
                    rows.extend(json.loads((folder/'stats.json').read_text()))
                else:
                    rows.extend(compute(name,seq,seed,a.root,det,ev,folder))
                csvout(out/'runs.csv',rows)
    print('Done',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    run(p.parse_args())
