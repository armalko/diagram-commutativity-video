"""Same CE model and optimizer, with alternative complete sets of path equations."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from commtrack.graphs import FrameGraph
from commtrack.engine import Dataset,OptimizerRun,sync
from commtrack.paths import PathPlan
from commtrack.evaluate import assign,counts,calibrate,predict,subgroups,f1
from commtrack.scenes import generate,Scenes
from run import savejson,csvout,store_eval
from mot17 import SEQS,read_sequence,dataset,verify_archive,read_numeric
from mot20 import ARCHIVE,TARGETS,verify_target
from votes import votes,combine
from basis import minimal,split_only
from certificates import tree_checks
from lag_plan import LagPlan
from crosscheck import readnet

def families(g):
    return dict(min_dfs=minimal(g,'dfs'),min_short=minimal(g,'short'),
                split=split_only(g),height=tree_checks(g,'height'))

def train(root,device):
    g=FrameGraph()
    data=Dataset(generate('train',1024),g,device,.10)
    vx=generate('val',128)
    vd=Dataset(vx,g,device)
    test=generate('test',512)
    td=Dataset(test,g,device)
    groups=subgroups(test,g)
    probe=PathPlan(g,g.probe(),device)
    out=root/'basis_train'
    out.mkdir(exist_ok=True)
    plans={name:PathPlan(g,c,device) for name,c in families(g).items()}
    rows=[]
    for seed in [11,23,47,59,71,83,97,109,127,149]:
        ref=root/('main' if seed in [11,23,47] else 'repeat')/f'ce_{seed}'/'stats.json'
        for method in np.random.default_rng(551+seed).permutation(list(plans)).tolist():
            folder=out/f'{method}_{seed}'
            folder.mkdir(exist_ok=True)
            if (folder/'stats.json').exists():
                rows.append(json.loads((folder/'stats.json').read_text()))
                continue
            trainer=OptimizerRun(data,'ce',seed,1.,16,500)
            assert trainer.init_hash==json.loads(ref.read_text())['init']
            trainer.plan=plans[method]
            trace=torch.stack([trainer.step() for _ in range(500)]).cpu().numpy()
            assert np.isfinite(trace).all()
            pv,_=predict(trainer.net,vd)
            tau,vf,grid=calibrate(pv,vd.y.cpu().numpy(),vx.valid[:,g.src])
            p,res=predict(trainer.net,td,probe)
            s=dict(method=method,seed=seed,lam=1.,threshold=tau,val_f1=vf,steps=500,
                   checks=trainer.plan.count,products=trainer.plan.mults,
                   init=trainer.init_hash,device=device)
            torch.save({k:v.detach().cpu() for k,v in trainer.net.state_dict().items()},folder/'weights.pt')
            np.savez_compressed(folder/'train.npz',trace=trace,calibration=grid)
            rows.append(store_eval(folder,s,p,td.y.cpu().numpy(),groups,res))
            print('train',seed,method,round(rows[-1]['f1_overall'],6),flush=True)
            csvout(out/'runs.csv',rows)
    csvout(out/'runs.csv',rows)

def evaluate(root):
    g=FrameGraph()
    lag=LagPlan(16)
    plans=families(g)
    plans.pop('height')
    plans['dfs']=g.dfs
    verify_archive(); verify_target(False)
    out=root/'basis_votes'
    out.mkdir(exist_ok=True)
    rows=[]
    for domain,seqs in [('full',['fresh']),('mot17',SEQS),('mot20',TARGETS)]:
        for seq in seqs:
            if domain=='full':
                x=generate('test',1024,seed=96071)
            elif domain=='mot17':
                x=dataset([read_sequence(seq)])[0]
            else:
                x=dataset([read_numeric(ARCHIVE,'MOT20Labels/train/MOT20-'+seq+'/',seq,'det',16,4401,0.)])[0]
            for seed in [11,23,47]:
                folder=out/domain/seq/str(seed)
                folder.mkdir(parents=True,exist_ok=True)
                if (folder/'stats.json').exists():
                    rows.extend(json.loads((folder/'stats.json').read_text()))
                    continue
                if domain=='mot20':
                    file=root/'mot20'/f'ce_{seed}.pt'
                    tau=.35
                else:
                    prefix=root/'main' if domain=='full' else root/'real'/seq
                    file=prefix/f'ce_{seed}'/'weights.pt'
                    tau=json.loads((file.parent/'stats.json').read_text())['threshold']
                net=readnet(file,'cpu')
                k=x.identity.shape[-1]
                step=min(32,max(1,int(14000/k**2)))
                data={m:[] for m in plans}
                error=changed=0
                for j in range(0,len(x),step):
                    sl=slice(j,j+step)
                    z=Scenes(x.features[sl],x.identity[sl],None,None,None)
                    d=Dataset(z,g,'cpu')
                    p,_=predict(net,d,batch=step)
                    for name,block in plans.items():
                        v,_=votes(p,g,block,block=step)
                        pred=assign(combine(p,v,2.),tau)
                        data[name].append(counts(pred,d.y.cpu().numpy(),z.valid[:,g.src]))
                        if name=='dfs':
                            fast=lag.votes(p)
                            error=max(error,float(np.max(np.abs(fast-v))))
                            changed+=int((pred!=assign(combine(p,fast,2.),tau)).sum())
                assert error<3.e-5
                raw={m:np.concatenate(vals) for m,vals in data.items()}
                stats=[]
                for name,c in raw.items():
                    t,pr,y=map(int,c.sum(0))
                    stats.append(dict(dataset=domain,method=name,scene=seq,seed=seed,
                                      checks=sum(map(len,plans[name].values())),threshold=tau,
                                      tp=t,pred=pr,truth=y,f1=float(f1(c.sum(0))),
                                      max_abs_error=error,changed=changed))
                np.savez_compressed(folder/'clips.npz',**raw)
                savejson(folder/'stats.json',stats)
                rows.extend(stats)
                csvout(out/'runs.csv',rows)
                print('vote',domain,seq,seed,round(error,8),changed,flush=True)
    csvout(out/'runs.csv',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--device',default='auto')
    p.add_argument('--part',choices=['train','vote','both'],default='both')
    a=p.parse_args()
    torch.set_num_threads(4)
    if a.device=='auto':
        a.device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if a.part in ('train','both'):
        train(a.root,a.device)
    if a.part in ('vote','both'):
        evaluate(a.root)
