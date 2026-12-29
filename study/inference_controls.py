"""Alternative trees, non-directed cycle evidence and randomization controls."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from commtrack.scenes import generate,Scenes
from commtrack.engine import Dataset
from commtrack.evaluate import predict,assign,counts,f1
from commtrack.graphs import FrameGraph
from generalize import irregular
from crosscheck import readnet
from mot17 import SEQS,verify_archive,read_sequence,dataset,read_numeric
from mot20 import ARCHIVE,verify_target,TARGETS
from cycle_controls import forest_walks,cycle_walks,walk_votes,split_evidence,breadth_checks
from votes import options,votes,combine
from run import csvout,savejson

def plans(g,seed):
    checks=options(g,seed)
    checks['reverse']=FrameGraph(g.n,adj=g.adj,reverse=True).dfs
    checks['breadth']=breadth_checks(g)
    checks['mc0']=checks.pop('mc')
    for k in range(1,8):
        checks[f'mc{k}']=g.random_pairs(np.random.default_rng(8700+seed+10000*k))
    return checks,{'forest':forest_walks(g),'cycle4':cycle_walks(g)}

def score_rules(p,g,choices,cycles,block):
    pool=np.zeros_like(p)
    num=np.zeros(g.E)
    total=0
    for name,c in choices.items():
        v,n=votes(p,g,c,block)
        check=sum(map(len,c.values()))
        meta=(check,int(n.sum()),int((n>0).sum()))
        if name.startswith('mc'):
            n2=n.astype('float32')[None,:,None,None]
            pool+=v*n2
            num+=n
            total+=check
        q=combine(p,v,2.) if c else p
        yield name,q,meta
        if name=='dfs':
            a,b=split_evidence(p,q)
            yield 'dfs_mass',a,meta
            yield 'dfs_targets',b,meta
    norm=np.maximum(1,num).astype('float32')[None,:,None,None]
    yield 'mc_pool',combine(p,pool/norm,2.),(total,int(num.sum()),int((num>0).sum()))
    for name,(paths,count) in cycles.items():
        v=walk_votes(p,paths)
        yield name,combine(p,v,2.),(count,sum(map(len,paths)),sum(bool(r) for r in paths))

def make_record(name,seq,seed,x,root):
    if name=='mot20':
        ck=root/'mot20'/f'ce_{seed}.pt'
        tau=.35
    else:
        folder=(root/'real'/seq if name=='mot17' else root/'main')/f'ce_{seed}'
        ck=folder/'weights.pt'
        tau=json.loads((folder/'stats.json').read_text())['threshold']
    net=readnet(ck,'cpu')
    g=irregular() if name=='irregular' else FrameGraph()
    options,cycles=plans(g,seed)
    k=x.identity.shape[-1]
    block=min(32,max(1,int(14000/k**2)))
    stats={}; summary={}
    for i in range(0,len(x),block):
        sl=slice(i,i+block)
        sub=Scenes(x.features[sl],x.identity[sl],None,None,None)
        d=Dataset(sub,g,'cpu')
        p,_=predict(net,d,batch=block)
        y=d.y.cpu().numpy()
        live=sub.valid[:,g.src]
        for method,rule,meta in score_rules(p,g,options,cycles,block):
            est=assign(rule,tau)
            tp=counts(est,y,live)
            stats.setdefault(method,[]).append(tp)
            summary[method]=meta
        if k>55 and (i//block)%12==0:
            print(name,seq,seed,min(i+block,len(x)),'/',len(x),flush=True)
    records=[]
    folder=root/'inference_controls'/name/seq/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    raw={}
    for method,values in stats.items():
        c=raw[method]=np.concatenate(values)
        t,p,y=map(int,c.sum(0))
        checks,terms,edges=summary[method]
        records.append(dict(dataset=name,scene=seq,seed=seed,method=method,threshold=tau,
                        clips=len(x),tp=t,pred=p,truth=y,f1=float(f1(c.sum(0))),
                        checks=checks,terms=terms,edges=edges,total_edges=g.E))
    np.savez_compressed(folder/'clips.npz',**raw)
    savejson(folder/'stats.json',records)
    print(name,seq,seed,' | '.join(f"{r['method']} {r['f1']:.4f}" for r in records
          if r['method'] in ['ce','dfs','forest','cycle4','mc_pool','breadth']),flush=True)
    return records

def run(root):
    torch.set_num_threads(3)
    verify_archive()
    verify_target(False)
    out=root/'inference_controls'
    out.mkdir(exist_ok=True)
    allrows=[]
    for domain,seqs in [('mot17',SEQS),('full',['fresh']),('irregular',['fresh']),('mot20',TARGETS)]:
        for seq in seqs:
            if domain=='mot17':
                x=dataset([read_sequence(seq)])[0]
            elif domain=='mot20':
                rec=read_numeric(ARCHIVE,'MOT20Labels/train/MOT20-'+seq+'/',seq,'det',16,4401,0.)
                x=dataset([rec])[0]
            else:
                x=generate('test',1024,seed=96071)
            for seed in [11,23,47]:
                saved=out/domain/seq/str(seed)/'stats.json'
                rows=json.loads(saved.read_text()) if saved.exists() else make_record(domain,seq,seed,x,root)
                allrows.extend(rows)
                csvout(out/'runs.csv',allrows)
    print('Done',len(allrows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    run(p.parse_args().root)
