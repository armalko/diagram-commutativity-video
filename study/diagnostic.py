"""Check overfitting and distinguish the exact and occluded regimes."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from commtrack.scenes import generate,truth_matrices
from commtrack.graphs import FrameGraph
from commtrack.paths import PathPlan
from commtrack.engine import Dataset,OptimizerRun
from commtrack.evaluate import predict, score, subgroups


def run(device,root=Path('results')):
    root.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    g=FrameGraph()
    x=generate('probe',1,frames=16)
    d=Dataset(x,g,device,1.)
    m=OptimizerRun(d,'ce',505,0.,1,400,width=24)
    log={}
    for t in range(401):
        if t in [0,50,100,200,400]:
            p,_=predict(m.net,d)
            result,_,_=score(p,.4,d.y.cpu().numpy(),subgroups(x,g))
            log[t]=result['f1_overall']
        if t<400:
            m.step()
    diag={'single_clip_f1':log,'device':device}
    dfs=PathPlan(g,g.dfs)
    for prob in [0.,.05,.15,.30]:
        x=generate('probe',96,gap_probability=prob)
        p=torch.as_tensor(truth_matrices(x.identity,g.edges))
        n=torch.tensor(x.valid.sum(-1))
        res=dfs.residuals(p,n)
        diag[f'p_gap_{prob}']=dict(rate_conflicting=float((res>0).float().mean()),
                                     mean_loss=float(res.mean()))
    print(diag)
    (root/'diagnostic.json').write_text(json.dumps(diag,indent=2))
    assert log[400]>.97


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--root',type=Path,default=Path('results'))
    args=ap.parse_args()
    run(args.device,args.root)
