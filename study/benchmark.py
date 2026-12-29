"""Train short, identical-validation-free benchmarks without touching the test set."""
import argparse
import json
import time
import torch
from commtrack.engine import Dataset,OptimizerRun,sync
from commtrack.scenes import generate
from commtrack.graphs import FrameGraph
from pathlib import Path


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--devices',nargs='+',default=['cpu'])
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--steps',type=int,default=30)
    ap.add_argument('--warmup',type=int,default=6)
    ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--width',type=int,default=24)
    ap.add_argument('--methods',nargs='+',default=['ce','triangle','dfs','mc','exact'])
    ap.add_argument('--output',default='results/profile.json')
    a=ap.parse_args()
    torch.set_num_threads(a.threads)
    g=FrameGraph()
    x=generate('probe',128)
    results=[]
    print(torch.__version__,'available MPS',torch.backends.mps.is_available(),flush=True)
    for device in a.devices:
        d=Dataset(x,g,device,.1)
        for method in a.methods:
            run=OptimizerRun(d,method,seed=913,lam=0. if method=='ce' else 1.,batch=a.batch,
                             steps=a.steps+a.warmup,width=a.width)
            for i in range(a.warmup):
                run.step()
            sync(device)
            setup=run.mc_seconds
            t=time.perf_counter()
            obs=[run.step() for _ in range(a.steps)]
            sync(device)
            elapsed=time.perf_counter()-t
            arr=torch.stack(obs).cpu().numpy()
            row={'device':device,'method':method,'seconds_per_step':elapsed/a.steps,
                 'ce_start':float(arr[0,0]),'ce_end':float(arr[-1,0]),
                 'reg':float(arr[-1,1]),'multiplications':run.nmult/run.iter,
                 'comparisons':run.ncomp/run.iter,'mc_prep_ms':1000*(run.mc_seconds-setup)/a.steps,
                 'params':sum(p.numel() for p in run.net.parameters())}
            print(json.dumps(row),flush=True)
            results.append(row)
            Path(a.output).write_text(json.dumps(dict(config=vars(a),torch=torch.__version__,runs=results),indent=2))


if __name__=='__main__':
    main()
