"""Reproducible tuning and paired runs. See README.md for the full protocol."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np
import torch
import scipy
from commtrack.engine import Dataset, OptimizerRun, sync, weights_id
from commtrack.paths import PathPlan
from commtrack.graphs import FrameGraph
from commtrack.scenes import generate
from commtrack.evaluate import (predict,calibrate,score,subgroups,THRESHOLDS,
                                distance_baseline)


def savejson(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def csvout(path, rows):
    if rows:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader()
            w.writerows(rows)


def version():
    inputs=sorted(Path('commtrack').glob("*.py"))+[Path('check_graphs.py'),Path('run.py')]
    return hashlib.sha256(b''.join(p.read_bytes() for p in inputs)).hexdigest()


def trainrun(d,v,val_y,val_rows,a,method,seed,lam,steps,folder=None,checkpoint_every=100):
    sync(a.device)
    t0=time.perf_counter()
    run=OptimizerRun(d,method,seed,lam,a.batch,steps,a.width,a.lr)
    sync(a.device)
    init_s=time.perf_counter()-t0
    start=time.perf_counter()
    run.presample()
    sync(a.device)
    prep_s=time.perf_counter()-start
    history=[]
    elapsed=val_seconds=0.
    k=0
    while k<steps:
        step_count=min(checkpoint_every,steps-k)
        start=time.perf_counter()
        traces=torch.stack([run.step() for _ in range(step_count)])
        sync(a.device)
        elapsed+=time.perf_counter()-start
        k+=step_count
        values=traces.cpu().numpy()
        if not np.isfinite(values).all():
            raise ArithmeticError(f'Non-finite loss at step {k}')
        start=time.perf_counter()
        p,_=predict(run.net,v)
        if k==steps:
            threshold,vf,grid=calibrate(p,val_y,val_rows)
        else:
            threshold,vf,grid=calibrate(p,val_y,val_rows,(.4,))
        # Every checkpoint reports the SAME threshold for learning curves.
        score40=vf if k<steps else grid[THRESHOLDS.index(.40)]
        val_seconds+=time.perf_counter()-start
        history.append(dict(step=k,ce=values[:,0].mean(),reg=values[:,1].mean(),
                            total=values[:,2].mean(),elapsed=elapsed,val_f1_040=score40))
    stats=dict(method=method,seed=seed,lam=lam,steps=steps,init=run.init_hash,
               val_f1=vf,threshold=threshold,train_sec=elapsed,init_sec=init_s,prep_sec=prep_s,
               total_train_sec=init_s+prep_s+elapsed,validation_sec=val_seconds,
               ms_step=1000*elapsed/steps,checks=run.ncomp/steps,products=run.nmult/steps,
               final_ce=float(values[:,0].mean()),final_reg=float(values[:,1].mean()))
    if folder:
        folder.mkdir(parents=True,exist_ok=True)
        csvout(folder/'curve.csv',history)
        savejson(folder/'calibration.json',dict(zip(map(str,THRESHOLDS),grid)))
        torch.save({k:t.detach().cpu() for k,t in run.net.state_dict().items()},folder/'weights.pt')
    return run.net,stats


def data(a,split,n,g):
    x=generate(split,n,frames=a.frames,k=a.objects,minimum=a.minimum,
               noise=a.noise,turnover=a.turnover)
    return x,Dataset(x,g,a.device,a.fraction if split=='train' else 1.)


def validate_setup(a,g,d):
    assert d.x.shape[-1]==6
    if not d.mask.any():
        raise ValueError("No labelled training pair in this run")
    print('Training inputs',tuple(d.x.shape),'label fraction',round(d.mask.float().mean().item(),6),
          'edges',g.E,'checks',sum(map(len,g.dfs.values())),'triangles',sum(map(len,g.triangles.values())),
          'pairs',g.all_pairs,flush=True)


def tuning(out,d,v,y,active,a):
    # Separate seed reserved for validation. No final test set is constructed yet.
    storage=out/'selection.json'
    if storage.exists():
        return json.loads(storage.read_text())
    chosen={}
    rows=[]
    if a.fixed:
        fixed=json.loads(Path(a.fixed).read_text())
    else:
        fixed={}
    for method in a.methods:
        if method in ('ce','local'):
            chosen[method]=0.
        elif method in fixed:
            chosen[method]=fixed[method]
        elif len(a.grid)==1:
            chosen[method]=a.grid[0]
        else:
            scores=[]
            for lam in a.grid:
                net,r=trainrun(d,v,y,active,a,method,a.tune_seed,lam,a.tune_steps,None,a.tune_steps)
                print(f'  tune {method:8s} lambda={lam:<5g} vF1={r["val_f1"]:.5f} t={r["train_sec"]:.2f}s',flush=True)
                rows.append(r)
                scores.append(r['val_f1'])
                csvout(out/'tuning.csv',rows)
                del net
            chosen[method]=a.grid[int(np.argmax(scores))]
    savejson(storage,chosen)
    return chosen


def warmup(d,a):
    # Warm the backend independently of the measured steps. No test inputs or
    # tuned weights are used. Precompile common shapes for MC.
    for method in a.methods:
        run=OptimizerRun(d,method,1337,1.,a.batch,5,a.width,a.lr)
        run.presample()
        for _ in range(5):
            run.step()
        sync(a.device)
        del run


def store_eval(folder,stats,p,y,groups,residual=None):
    values,pred,totals=score(p,stats['threshold'],y,groups)
    if residual is not None:
        values['probe']=float(residual.mean())
        totals['probe']=residual
    else:
        del values['p_null']
    stats.update(values)
    np.savez_compressed(folder/'clips.npz',**totals)
    np.savez_compressed(folder/'pred.npz',assignment=pred.astype('uint8'))
    savejson(folder/'stats.json',stats)
    return stats


def run(a):
    torch.set_num_threads(a.threads)
    if a.tune_seed in a.seeds:
        raise ValueError('Validation seed must differ from final seeds')
    if a.device=='auto':
        a.device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    t0=time.perf_counter()
    out=Path(a.out)
    out.mkdir(exist_ok=True,parents=True)
    config=vars(a).copy()
    config.pop('tune_only')
    config['version']=version()
    config['python']=platform.python_version()
    config['torch']=str(torch.__version__)
    config['numpy']=np.__version__
    config['scipy']=scipy.__version__
    config['os']=platform.system()+' '+platform.machine()
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=config:
        raise ValueError("Output contains a different configuration. Choose a fresh --out directory.")
    savejson(out/'config.json',config)
    g=FrameGraph(a.frames,tuple(a.gaps),a.drop,a.graph_seed)
    train,d=data(a,'train',a.n_train,g)
    vx,v=data(a,'val',a.n_val,g)
    vy=v.y.cpu().numpy()
    va=vx.valid[:,g.src]
    validate_setup(a,g,d)
    savejson(out/'graph.json',dict(edges=g.edges,dfs=sum(map(len,g.dfs.values())),
               triangles=sum(map(len,g.triangles.values())),pairs=g.all_pairs,
               label_fraction=float(d.mask.cpu().numpy().mean()),
               supervised_rows=int((train.valid[:,g.src]&d.mask.cpu().numpy()[...,None]).sum())))
    warmup(d,a)
    chosen=tuning(out,d,v,vy,va,a)
    print('Selected on validation',chosen,flush=True)
    if a.tune_only:
        return
    test,td=data(a,'test',a.n_test,g)
    ty=td.y.cpu().numpy()
    groups=subgroups(test,g)
    probe=PathPlan(g,g.probe(),a.device)
    if not probe.count:
        raise ValueError("No pair of paths available on this graph")
    # Validation-only tuning of a distance baseline. No test labels influence it.
    nn=out/'distance'
    nn.mkdir(exist_ok=True)
    threshold,f,grid=calibrate(distance_baseline(vx,g),vy,va)
    base=store_eval(nn,dict(method='distance',val_f1=f,threshold=threshold),
                    distance_baseline(test,g),ty,groups)
    print('Distance only',round(base['f1_overall'],5),flush=True)
    rows=[]
    for seed in a.seeds:
        # Rotate the order reproducibly to reduce time/order bias.
        for method in np.random.default_rng(seed+142).permutation(a.methods).tolist():
            folder=out/f'{method}_{seed}'
            if (folder/'stats.json').exists():
                r=json.loads((folder/'stats.json').read_text())
            else:
                net,stats=trainrun(d,v,vy,va,a,method,seed,chosen[method],a.steps,folder,a.eval_every)
                p,res=predict(net,td,probe)
                r=store_eval(folder,stats,p,ty,groups,res)
                del net,p,res
            rows.append(r)
            print(f'{method:9s} seed={seed:3d} F1={r["f1_overall"]:.5f} '+
                  f'long={r["f1_long"]:.5f} probe={r["probe"]:.5f} reject={r["rejected"]:.3f} '+
                  f'ms/step={r["ms_step"]:.2f} setup={r["prep_sec"]:.2f}s',flush=True)
            csvout(out/'runs.csv',rows)
        assert len({r['init'] for r in rows if r['seed']==seed})==1
        gc.collect()
    print('Done',a.out,'elapsed',round(time.perf_counter()-t0,2),flush=True)


def args():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results/main')
    p.add_argument('--device',default='auto')
    p.add_argument('--methods',nargs='+',default=['ce','triangle','mc','dfs','exact','all'])
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,23,47])
    p.add_argument('--grid',type=float,nargs='+',default=[.1,1.,10.])
    p.add_argument('--tune-seed',type=int,default=101)
    p.add_argument('--tune-steps',type=int,default=200)
    p.add_argument('--tune-only',action='store_true')
    p.add_argument('--fixed',help='Optional JSON with validation-selected weights')
    p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--width',type=int,default=24)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--n-train',type=int,default=1024)
    p.add_argument('--n-val',type=int,default=128)
    p.add_argument('--n-test',type=int,default=512)
    p.add_argument('--frames',type=int,default=16)
    p.add_argument('--gaps',type=int,nargs='+',default=[2,3,5])
    p.add_argument('--graph-seed',type=int,default=500)
    p.add_argument('--drop',type=float,default=0.)
    p.add_argument('--noise',type=float,default=1.)
    p.add_argument('--turnover',type=float,default=.50)
    p.add_argument('--minimum',type=int,default=5)
    p.add_argument('--objects',type=int,default=12)
    p.add_argument('--fraction',type=float,default=.1)
    return p.parse_args()


if __name__=='__main__':
    run(args())
