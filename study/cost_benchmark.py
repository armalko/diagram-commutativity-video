"""Compare mathematically identical squared DFS objectives with and without prefix reuse."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from commtrack.graphs import FrameGraph
from commtrack.paths import PathPlan,ids
from commtrack.model import kernels
from commtrack.engine import sync


class NoSharing(PathPlan):
    """One chain for every occurrence of either side of a path equation."""
    def __init__(self,g,checks,device='cpu'):
        items=[(s,p,q) for (s,t),ps in checks.items() for p,q in ps]
        paths=[p for s,x,y in items for p in (x,y)]
        self.count=len(items)
        self.mults=sum(len(p)-1 for p in paths)
        loc=[p[0] for p in paths]
        ix=loc[:]
        offset=g.E
        self.levels=[]
        for h in range(1,max(map(len,paths))):
            keep=[k for k,p in enumerate(paths) if len(p)>h]
            self.levels.append((ids([loc[k] for k in keep],device),
                                ids([paths[k][h] for k in keep],device)))
            for i,k in enumerate(keep):
                loc[k]=i
                ix[k]=offset+i
            offset+=len(keep)
        self.left=ids(ix[::2],device)
        self.right=ids(ix[1::2],device)
        self.starts=ids([s for s,_,_ in items],device)


def run_bench(device,frames,batch,steps,repeats):
    rng=np.random.default_rng(571+frames)
    g=FrameGraph(frames)
    plans=[PathPlan(g,g.dfs,device),NoSharing(g,g.dfs,device)]
    logits=torch.tensor(rng.normal(size=(batch,g.E,12,13)),dtype=torch.float32,
                        device=device,requires_grad=True)
    n=torch.full((batch,g.n),12.,device=device)
    def step(plan):
        val=plan(kernels(logits),n)
        grad=torch.autograd.grad(val,logits)[0]
        return val.detach(),grad
    a,b=step(plans[0])
    c,d=step(plans[1])
    torch.testing.assert_close(a,c,atol=1.e-6,rtol=2.e-5)
    torch.testing.assert_close(b,d,atol=1.e-7,rtol=2.e-5)
    err=float((b-d).abs().max().item())
    for p in plans:
        for _ in range(6):
            step(p)
    rows=[]
    for rep in range(repeats):
        for i in [rep%2,1-rep%2]:
            p=plans[i]
            sync(device)
            start=time.perf_counter()
            for _ in range(steps):
                step(p)
            sync(device)
            ms=(time.perf_counter()-start)*1000/steps
            rows.append(dict(device=device,frames=frames,batch=batch,steps=steps,
                             repeat=rep,method=['cached','uncached'][i],loss=float(a.item()),
                             max_gradient_error=err,checks=p.count,products=p.mults,ms=ms))
    print(device,frames,[(method,round(np.median([r['ms'] for r in rows if r['method']==method]),3))
                          for method in ['cached','uncached']],flush=True)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--devices',nargs='+',default=['cpu'])
    p.add_argument('--frames',type=int,nargs='+',default=[12,16,24,32])
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--repeats',type=int,default=9)
    p.add_argument('--steps',type=int,default=15)
    p.add_argument('--out',default='results/prefix_timing.csv')
    a=p.parse_args()
    torch.set_num_threads(4)
    allrows=[]
    for device in a.devices:
        for n in a.frames:
            allrows.extend(run_bench(device,n,a.batch,a.steps,a.repeats))
            with Path(a.out).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(allrows[0]))
                w.writeheader()
                w.writerows(allrows)
