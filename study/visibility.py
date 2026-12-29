"""Coverage of a fixed budget of root or split equations. See visibility_protocol.md."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from basis import split_only
from commtrack.engine import Dataset
from commtrack.evaluate import assign,counts,predict
from commtrack.graphs import FrameGraph
from commtrack.scenes import Scenes
from crosscheck import readnet
from cycle_controls import forest_walks,walk_votes
from mot17 import SEQS,dataset,read_numeric,read_sequence,verify_archive
from mot20 import ARCHIVE,TARGETS,verify_target
from run import csvout
from votes import options,votes,combine
from visibility_summary import summarize


def subgroup_masks(sub,g,est):
    """Build both masks before looking at vote outcomes, using only the CE links."""
    B,T,K=sub.identity.shape
    earlier=np.zeros((B,T,K+1),bool)
    earlier[:,:2,:-1]=sub.valid[:,:2]
    for e,(s,t) in enumerate(g.edges):
        batch,i=np.nonzero(earlier[:,s,:-1])
        earlier[batch,t,est[batch,e,i]]=True
    active=sub.valid[:,g.src]
    old=(sub.identity[...,None]==sub.identity[:,:2].reshape(B,1,1,-1)).any(-1)
    early=g.src[None,:,None]<2
    no_root=active&~earlier[:,g.src,:-1]
    new=active&~old[:,g.src]
    assert not np.any(early&(new|no_root))
    return dict(all=active,early=active&early,
        no_root=no_root,reachable=active&~early&~no_root,
        new=new,present=active&~early&~new)


def budgets(g,seed):
    methods=options(g,seed)
    split=split_only(g)
    quota={k:len(v) for k,v in split.items()}
    second={k:v for k,v in g.dfs.items() if k[0] in (0,1)}
    random=g.random_pairs(np.random.default_rng(8700+seed),quota)
    assert {k:len(v) for k,v in random.items()}==quota
    assert sum(quota.values())==sum(map(len,second.values()))==40
    return dict(ce={},root=methods['root'],two=second,split=split,mc40=random,
                dfs=g.dfs,mc=methods['mc'])


def evaluate(root,domain,seq,seed,x,g):
    if domain=='mot20':
        path=root/'mot20'/f'ce_{seed}.pt'
        tau=.35
    else:
        path=root/'real'/seq/f'ce_{seed}'/'weights.pt'
        tau=json.loads(path.with_name('stats.json').read_text())['threshold']
    net=readnet(path,'cpu')
    plans=budgets(g,seed)
    forest,cycles=forest_walks(g)
    k=x.identity.shape[-1]
    batch=min(32,max(1,int(14000/k**2)))
    data={}
    for i in range(0,len(x),batch):
        sl=slice(i,i+batch)
        sub=Scenes(x.features[sl],x.identity[sl],None,None,None)
        d=Dataset(sub,g,'cpu')
        p,_=predict(net,d,batch=batch)
        y=d.y.cpu().numpy()
        base=assign(p,tau)
        groups=subgroup_masks(sub,g,base)
        for method in [*plans,'forest']:
            if method=='ce':
                est,terms,checks=base,np.zeros(g.E,dtype=int),0
            else:
                if method=='forest':
                    v=walk_votes(p,forest)
                    terms=np.array(list(map(len,forest)))
                    checks=cycles
                else:
                    v,terms=votes(p,g,plans[method],block=batch)
                    checks=sum(map(len,plans[method].values()))
                est=assign(combine(p,v,2.),tau)
            for name,mask in groups.items():
                r=counts(est,y,mask)
                key=(method,name)
                if key not in data:
                    data[key]=(checks,terms,[])
                data[key][2].append(np.column_stack([r,mask.sum((1,2))]))
    result=[]
    raw={}
    for (method,group),(checks,terms,parts) in data.items():
        c=raw[method+'__'+group]=np.concatenate(parts)
        tp,pr,tr,rows=map(int,c.sum(0))
        result.append(dict(dataset=domain,scene=seq,seed=seed,method=method,group=group,
            checks=checks,terms=int(terms.sum()),edges=int((terms>0).sum()),threshold=tau,
            tp=tp,pred=pr,truth=tr,rows=rows))
    out=root/'visibility'/domain/seq/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'clips.npz',**raw)
    print(domain,seq,seed,'ok',flush=True)
    return result


def main(root):
    torch.set_num_threads(3)
    verify_archive()
    verify_target(False)
    g=FrameGraph()
    rows=[]
    for domain,seqs in [('mot17',SEQS),('mot20',TARGETS)]:
        for seq in seqs:
            rec=(read_sequence(seq) if domain=='mot17' else
                 read_numeric(ARCHIVE,'MOT20Labels/train/MOT20-'+seq+'/',seq,'det',16,4401,0.))
            x=dataset([rec])[0]
            for seed in (11,23,47):
                rows+=evaluate(root,domain,seq,seed,x,g)
                csvout(root/'visibility/runs.csv',rows)
    summarize(root)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results'))
    main(p.parse_args().root)
