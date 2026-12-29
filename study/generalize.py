"""The fixed-beta, fresh-test comparison in external_protocol.md."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from commtrack.scenes import generate,truth
from commtrack.engine import Dataset
from commtrack.graphs import FrameGraph
from commtrack.evaluate import assign,predict
from votes import short_checks,options,votes,combine
from crosscheck import readnet
from rerank import evaluate
from run import csvout,savejson

def irregular(seed=764):
    full=FrameGraph()
    adj=[[] for _ in range(full.n)]
    for edge in np.random.default_rng(seed).permutation(full.E):
        u,v=full.edges[edge]
        adj[u].append(v)
        if short_checks(FrameGraph(full.n,adj=adj)):
            adj[u].pop()
    return FrameGraph(full.n,adj=adj)

def graphs():
    return {'full':FrameGraph(),'no_triangles':FrameGraph(gaps=(2,3)),'irregular':irregular()}

def run(a):
    torch.set_num_threads(2)
    layout=graphs()
    full=layout['full']
    root=a.root
    out=root/'fresh'
    out.mkdir(exist_ok=True)
    x=generate('test',1024,seed=96071)
    d=Dataset(x,full,a.device)
    savejson(out/'graphs.json',{name:dict(edges=g.edges,pairs=g.all_pairs,
       dfs=sum(map(len,g.dfs.values())),local=sum(map(len,short_checks(g).values()))) for name,g in layout.items()})
    rows=[]
    for seed in [11,23,47,59,71,83,97,109,127,149]:
        path=root/('main' if seed in [11,23,47] else 'repeat')/f'ce_{seed}'
        tau=json.loads((path/'stats.json').read_text())['threshold']
        net=readnet(path/'weights.pt',a.device)
        all_p,_=predict(net,d,batch=32)
        for name,g in layout.items():
            folder=out/name/str(seed)
            folder.mkdir(parents=True,exist_ok=True)
            if (folder/'stats.json').exists():
                rows.extend(json.loads((folder/'stats.json').read_text()))
                continue
            rec=[]
            p=all_p[:,[full.idx[e] for e in g.edges]]
            base=assign(p,tau)
            ty=truth(x.identity,g.edges)
            tr=x.valid[:,g.src]
            for method,c in options(g,seed).items():
                val,num=votes(p,g,c)
                rule=combine(p,val,2.) if c else p
                s,pred,by=evaluate(rule,ty,tr,g,tau,base)
                rec.append(dict(dataset=name,method=method,scene='fresh',seed=seed,threshold=tau,
                       edges=int((num>0).sum()),total_edges=g.E,checks=sum(map(len,c.values())),
                       terms=int(num.sum()),weight=0. if method=='ce' else 2.,rows=int(tr.sum()),**s))
                # Counts suffice for pairing. Include per-link changes for three seeds.
                if seed in [11,23,47]:
                    by['prediction']=pred.astype('uint8')
                np.savez_compressed(folder/(method+'.npz'),**by)
            rows.extend(rec)
            savejson(folder/'stats.json',rec)
            print(name,seed,' | '.join(f"{r['method']} {r['overall_f1']:.5f}" for r in rec),flush=True)
            csvout(out/'runs.csv',rows)
    csvout(out/'runs.csv',rows)
    print('Done',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--device',default='cpu')
    run(p.parse_args())
