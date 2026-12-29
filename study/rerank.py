"""Evaluate path-based votes with all CE weights and thresholds held fixed."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch
from commtrack.evaluate import predict,assign,counts,f1
from commtrack.scenes import generate
from commtrack.graphs import FrameGraph
from commtrack.engine import Dataset
from mot17 import SEQS,read_sequence,dataset,verify_archive
from votes import options,votes,combine
from crosscheck import readnet
from run import csvout,savejson

BETAS=(0.,.5,2.,8.,32.)

def evaluate(p,y,live,g,thresh,baseline):
    k=p.shape[-1]-1
    pred=assign(p,thresh)
    origin=(baseline==y)&(y!=k)&live
    hit=(pred==y)&(y!=k)&live
    changes=(pred!=baseline)&live
    masks=dict(overall=live,long=live&(g.gaps[None,:,None]==5),short=live&(g.gaps[None,:,None]==2))
    c={key:counts(pred,y,val) for key,val in masks.items()}
    output=dict(changed=int(changes.sum()),gained=int((hit&~origin).sum()),lost=int((origin&~hit).sum()))
    for key,arr in c.items():
        t,r,q=arr.sum(0)
        output.update({key+'_tp':int(t),key+'_pred':int(r),key+'_true':int(q),key+'_f1':float(f1(arr.sum(0)))})
    return output,pred,c

def do_fold(name,seq,seed,folder,xv,xt,g,device,out):
    net=readnet(folder/'weights.pt',device)
    tau=json.loads((folder/'stats.json').read_text())['threshold']
    val=Dataset(xv,g,device)
    test=Dataset(xt,g,device)
    batch=4 if name=='real' else 32
    pv,_=predict(net,val,batch=batch)
    pt,_=predict(net,test,batch=batch)
    vy=val.y.cpu().numpy()
    ty=test.y.cpu().numpy()
    vr=xv.valid[:,g.src]
    tr=xt.valid[:,g.src]
    base=assign(pt,tau)
    prev=np.load(folder/'pred.npz')['assignment']
    changes=int((base!=prev).sum())
    outdir=out/name/seq/str(seed)
    outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for rule,checks in options(g,seed).items():
        vv,c=votes(pv,g,checks)
        vf=[float(f1(counts(assign(combine(pv,vv,w),tau),vy,vr).sum(0))) for w in (BETAS if len(checks) else (0.,))]
        chosen=np.argmax(vf)
        weight=BETAS[chosen]
        start=time.perf_counter()
        vt,rep=votes(pt,g,checks)
        assert np.array_equal(c,rep)
        elapsed=time.perf_counter()-start
        s,pred,by_clip=evaluate(combine(pt,vt,weight),ty,tr,g,tau,base)
        fixed,_,fixed_clip=evaluate(combine(pt,vt,2.),ty,tr,g,tau,base) if weight!=2 else (s,None,by_clip)
        res=dict(dataset=name,scene=seq,seed=seed,method=rule,weight=weight,threshold=tau,val_f1=vf[chosen],
                 val_ce=vf[0],edges=int((c>0).sum()),total_edges=g.E,checks=sum(map(len,checks.values())),
                 terms=int(c.sum()),backend_changes=changes,rows=int(tr.sum()),vote_seconds=elapsed,
                 **s,**{'fixed_'+k:v for k,v in fixed.items()})
        rows.append(res)
        np.savez_compressed(outdir/(rule+'.npz'),prediction=pred.astype('uint8'),
                            validation=np.array(vf),**by_clip,**{'fixed_'+k:v for k,v in fixed_clip.items()})
    savejson(outdir/'stats.json',rows)
    print(name,seq,seed,'backend differences',changes,' | '.join(
          f"{r['method']} {r['overall_f1']:.4f} ({r['weight']:g})" for r in rows),flush=True)
    return rows

def main(a):
    torch.set_num_threads(3)
    root=a.root
    output=root/'votes'
    output.mkdir(parents=True,exist_ok=True)
    run_config=dict(device=a.device,sets=a.sets,seeds=a.seeds,grid=list(BETAS))
    if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=run_config:
        raise ValueError('Use a fresh output directory for a changed run')
    savejson(output/'config.json',run_config)
    rows=[]
    def run_fold(name,seq,folder,xv,xt,g):
        for seed in a.seeds:
            cache=output/name/seq/str(seed)/'stats.json'
            rec=(json.loads(cache.read_text()) if cache.exists() else
                 do_fold(name,seq,seed,folder/f'ce_{seed}',xv,xt,g,a.device,output))
            rows.extend(rec)
            csvout(output/'runs.csv',rows)
    for name in a.sets:
        if name=='real':
            verify_archive()
            g=FrameGraph()
            data={k:dataset([read_sequence(k)])[0] for k in SEQS}
            for i,seq in enumerate(SEQS):
                run_fold('real',seq,root/'real'/seq,data[SEQS[(i+1)%7]],data[seq],g)
        else:
            g=FrameGraph(gaps=(2,3,5) if name=='main' else (2,3))
            run_fold(name,'synthetic',root/name,generate('val',128),generate('test',512),g)
    print('Done',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--device',default='cpu')
    p.add_argument('--sets',nargs='+',default=['main','triangle_free','real'],choices=['main','triangle_free','real'])
    p.add_argument('--seeds',nargs='+',type=int,default=[11,23,47])
    main(p.parse_args())
