"""Exploratory video-geometry experiment on the MOT17 training sequences."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
import scipy
from commtrack.engine import Dataset,OptimizerRun,sync
from commtrack.evaluate import predict,calibrate,assign,counts,f1,score
from commtrack.graphs import FrameGraph
from commtrack.scenes import label_mask
from conflict import ConflictPlan
from mot17 import SEQS,read_sequence,dataset,verify_archive,box_iou,SHA256
from partial import as_maps,compare,merge_verify
from run import savejson,csvout


def baseline(x,raw,g,method):
    a=raw[:,g.src]; b=raw[:,g.dst]
    if method=='iou':
        z=box_iou(a,b)
    else:
        ctr=x.features[...,:2]
        diff=ctr[:,g.src,:,None,:]-ctr[:,g.dst,None,:,:]
        z=np.exp(-(diff**2).sum(-1)/(.05*g.gaps[None,:,None,None]+.05)**2)
    z*=x.valid[:,g.src,:,None]&x.valid[:,g.dst,None,:]
    return np.concatenate((z,np.zeros_like(z[...,:1])),axis=-1)


def per_record_masks(records,g,fraction):
    return np.concatenate([label_mask(r['clips'],g.E,fraction,9130+int(r['seq'])) for r in records])


def diagnose(pred,g):
    m=as_maps(pred)
    strict,masked=compare(g,m,g.dfs)
    comp=merge_verify(g,m)
    return dict(clips=len(m),incompatible=int((~comp).sum()),
                masked_missed=int(((~comp)&(masked==0)).sum()),
                strict_only=int((comp&(strict>0)).sum()))


def run_variant(train, val, test, name, seed, a, g, target):
    d=train
    v,yv,rv=val
    t,yt,rt=test
    begin=time.perf_counter()
    special=name in ('conflict','partial')
    trainer=OptimizerRun(d,'ce' if special else name,seed,0. if name=='ce' else a.weight,
                         a.batch,a.steps,width=24,lr=.003)
    trainer.presample()
    if special:
        trainer.plan=ConflictPlan(g,a.device,partial=name=='partial')
    sync(a.device)
    setup=time.perf_counter()-begin
    start=time.perf_counter()
    losses=torch.stack([trainer.step() for _ in range(a.steps)])
    sync(a.device)
    elapsed=time.perf_counter()-start
    losses=losses.cpu().numpy()
    if not np.isfinite(losses).all():
        raise ArithmeticError('non-finite training loss')
    pv,_=predict(trainer.net,v,batch=a.batch)
    threshold,vf,grid=calibrate(pv,yv,rv)
    p,_=predict(trainer.net,t,batch=a.batch)
    results,pred,by_clip=score(p,threshold,yt,rt)
    counts_40=counts(assign(p,.40),yt,rt['overall']).sum(axis=0)
    results.update(diagnose(pred,g))
    results.update(init=trainer.init_hash,threshold=threshold,val_f1=vf,setup_sec=setup,
                   train_sec=elapsed,ce=float(losses[-40:,0].mean()),reg=float(losses[-40:,1].mean()),
                   tp_40=int(counts_40[0]),pred_40=int(counts_40[1]))
    return results,pred,by_clip,trainer.net


def run(a):
    torch.set_num_threads(4)
    verify_archive()
    root=Path(a.out)
    root.mkdir(parents=True,exist_ok=True)
    if a.device=='auto':
        a.device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    config={**vars(a),'archive_sha256':SHA256,'torch':str(torch.__version__),
            'numpy':np.__version__,'scipy':scipy.__version__}
    if (root/'config.json').exists() and json.loads((root/'config.json').read_text())!=config:
        raise ValueError("Configuration changed. Use a new --out path.")
    savejson(root/'config.json',config)
    rec={seq:read_sequence(seq,a.kind) for seq in SEQS}
    g=FrameGraph()
    rows=[]
    for seq in a.scenes:
        val=SEQS[(SEQS.index(seq)+1)%len(SEQS)]
        fit=[r for s,r in rec.items() if s not in [seq,val]]
        x,_=dataset(fit)
        vx,vraw=dataset([rec[val]])
        tx,traw=dataset([rec[seq]])
        d=Dataset(x,g,a.device)
        d.mask=torch.as_tensor(per_record_masks(fit,g,a.fraction),device=a.device)
        v=Dataset(vx,g,a.device)
        t=Dataset(tx,g,a.device)
        vy=v.y.cpu().numpy()
        ty=t.y.cpu().numpy()
        vr=vx.valid[:,g.src]
        live=tx.valid[:,g.src]
        tr=dict(overall=live,short=live&(g.gaps[None,:,None]==2),long=live&(g.gaps[None,:,None]==5))
        print(f'test={seq} val={val} train={len(x)} clips labelled={int(d.mask.sum())}/{d.mask.numel()}',flush=True)
        order=[(baseline_name,0) for baseline_name in ('distance','iou')]
        for seed in a.seeds:
            order.extend((name,seed) for name in np.random.default_rng(129+seed+int(seq)).permutation(a.methods).tolist())
        for name,seed in order:
            folder=root/seq/f'{name}_{seed}'
            folder.mkdir(exist_ok=True,parents=True)
            if (folder/'stats.json').exists():
                rows.append(json.loads((folder/'stats.json').read_text()))
                continue
            if name in ('distance','iou'):
                threshold,vf,_=calibrate(baseline(vx,vraw,g,name),vy,vr)
                results,pred,by_clip=score(baseline(tx,traw,g,name),threshold,ty,tr)
                del results['p_null']
                results.update(diagnose(pred,g))
                results.update(threshold=threshold,val_f1=vf)
            else:
                results,pred,by_clip,network=run_variant(d,(v,vy,vr),(t,ty,tr),name,seed,a,g,folder)
                torch.save({k:v.detach().cpu() for k,v in network.state_dict().items()},folder/'weights.pt')
                del network
            np.savez_compressed(folder/'clips.npz',**by_clip)
            np.savez_compressed(folder/'pred.npz',assignment=pred.astype('uint8'))
            tp,pr,gt=by_clip['overall'].sum(0)
            results.update(test_scene=seq,val_scene=val,method=name,seed=seed,tp=int(tp),
                           pr=int(pr),gt=int(gt),rows=int(live.sum()),supervised=int(d.mask.sum()),
                           train_edges=int(d.mask.numel()))
            savejson(folder/'stats.json',results)
            rows.append(results)
            print(f"  {seq} {seed:2} {name:9s} f1={results['f1_overall']:.4f} reject={results['rejected']:.3f} " +
                  f"conflicts={results['incompatible']}/{results['clips']} sec={results.get('train_sec',0):.1f}",flush=True)
            csvout(root/'runs.csv',rows)
        for seed in a.seeds:
            assert len(set(r['init'] for r in rows if r['seed']==seed and r['test_scene']==seq))==1
    csvout(root/'runs.csv',rows)
    print('Done',len(rows),'rows',flush=True)


def args():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results/real')
    p.add_argument('--device',default='auto')
    p.add_argument('--seeds',nargs='+',type=int,default=[11,23,47])
    p.add_argument('--steps',type=int,default=250)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--fraction',type=float,default=.1)
    p.add_argument('--weight',type=float,default=1.)
    p.add_argument('--scenes',nargs='+',default=list(SEQS))
    p.add_argument('--methods',nargs='+',default=['ce','mc','dfs','exact','all','conflict','partial'])
    p.add_argument('--kind',choices=['det','gt'],default='det')
    return p.parse_args()


if __name__=='__main__':
    run(args())
