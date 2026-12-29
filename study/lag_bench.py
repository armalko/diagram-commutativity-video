"""Benchmark identical path-loss/gradient evaluations at several sequence lengths."""
import argparse
from pathlib import Path
import numpy as np
import torch
from commtrack.graphs import FrameGraph
from commtrack.model import kernels
from commtrack.paths import PathPlan
from commtrack.engine import sync
from lag_loss import LagLoss
from run import csvout
import time
import gc

def measure(n,device,b,k,reps):
    rng=np.random.default_rng(484+n)
    start=time.perf_counter()
    g=FrameGraph(n)
    base=PathPlan(g,g.dfs,device)
    sync(device)
    prep0=time.perf_counter()-start
    plans={'dfs':base}
    preparation={'dfs':prep0}
    for name in ['serial','parallel']:
        start=time.perf_counter()
        plans[name]=LagLoss(n,device=device,parallel=name=='parallel')
        sync(device)
        preparation[name]=time.perf_counter()-start
    x=rng.normal(size=(b,g.E,k,k+1))
    x+=np.eye(k,k+1)[None,None]*5
    scores=torch.tensor(x,dtype=torch.float32,device=device,requires_grad=True)
    active=torch.full((b,n),float(k),device=device)
    def step(plan):
        value=plan(kernels(scores),active)
        return value.detach(),torch.autograd.grad(value,scores)[0]
    ref,d0=step(base)
    errors={}
    for name,p in plans.items():
        v,d=step(p)
        torch.testing.assert_close(ref,v,atol=1e-6,rtol=2e-5)
        torch.testing.assert_close(d0,d,atol=1e-7,rtol=5e-5)
        errors[name]=[abs(float(ref)-float(v)),float((d-d0).abs().max())]
        for _ in range(3):
            step(p)
    steps=(12 if n<=24 else 6 if n<=48 else 3 if n<=80 else 2)
    out=[]
    order=list(plans)
    for rep in range(reps):
        seq=order[rep%3:]+order[:rep%3]
        for name in seq:
            p=plans[name]
            sync(device)
            start=time.perf_counter()
            for _ in range(steps):
                step(p)
            sync(device)
            ms=1000*(time.perf_counter()-start)/steps
            out.append(dict(device=device,method=name,frames=n,batch=b,k=k,rep=rep,steps=steps,
                      ms=ms,prep_sec=preparation[name],products=p.mults,comparisons=p.count,
                      abs_loss_error=errors[name][0],max_grad_error=errors[name][1]))
    print(device,n,{name:round(float(np.median([r['ms'] for r in out if r['method']==name])),3) for name in order},
          'setup',round(prep0,3),flush=True)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--devices',nargs='+',default=['cpu'])
    p.add_argument('--frames',type=int,nargs='+',default=[16,24,32,48,64,96,128])
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--k',type=int,default=12)
    p.add_argument('--repeats',type=int,default=9)
    p.add_argument('--root',type=Path,default=Path('results'))
    a=p.parse_args()
    torch.set_num_threads(4)
    a.root.mkdir(exist_ok=True,parents=True)
    rows=[]
    for dev in a.devices:
        for n in a.frames:
            rows.extend(measure(n,dev,a.batch,a.k,a.repeats))
            csvout(a.root/'lag_timing.csv',rows)
            gc.collect()
            if dev=='mps':
                torch.mps.empty_cache()
