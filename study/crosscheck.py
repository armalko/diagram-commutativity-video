"""Checkpoint audit, fixed thresholds, calibration diagnostics and length transfer."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from commtrack.model import PairGNN
from commtrack.scenes import generate
from commtrack.graphs import FrameGraph
from commtrack.engine import Dataset
from commtrack.evaluate import predict, calibrate, assign, counts, f1, THRESHOLDS

def evaluate_rows(p,y,rows):
    active=p[rows].astype('float64')
    targets=y[rows]
    truth=active[np.arange(len(targets)),targets]
    prec=active.max(-1)
    hit=active.argmax(-1)==targets
    idx=np.minimum(14,np.floor(15*prec).astype(int))
    return dict(log_loss=-np.log(np.maximum(truth,1.e-12)).mean(),
                brier=(1-2*truth+(active**2).sum(-1)).mean(),
                accuracy=hit.mean(),confidence=prec.mean(),
                ece15=np.abs(np.bincount(idx,weights=prec-hit,minlength=15)).sum()/len(hit))

def readnet(path,device):
    net=PairGNN()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to(device).eval()

def run(root,device):
    torch.set_num_threads(4)
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    info={}
    for name,frames,num in [('val',16,128),('test',16,512),('transfer',24,512)]:
        x=generate(name,num,frames=frames)
        g=FrameGraph(frames)
        d=Dataset(x,g,device)
        info[name]=(d,d.y.cpu().numpy(),x.valid[:,g.src])
    rows=[]
    out=root/'tables'
    out.mkdir(exist_ok=True)
    for name in ['main','repeat','extended','exact1']:
        file=root/name/'runs.csv'
        if not file.exists():
            continue
        for row in pd.read_csv(file).itertuples():
            key=f'{row.method}_{row.seed}'
            path=file.parent/key
            net=readnet(path/'weights.pt',device)
            v,vy,live=info['val']
            vp,_=predict(net,v)
            tau,vf,_=calibrate(vp,vy,live,(.001,.01,.025)+THRESHOLDS)
            test,ty,live=info['test']
            p,_=predict(net,test)
            calibrated=assign(p,row.threshold)
            saved=np.load(path/'pred.npz')['assignment']
            different=int((saved!=calibrated).sum())
            # On a different backend, probability ties can change a few assignments.
            if different and device==json.loads((file.parent/'config.json').read_text())['device']:
                raise AssertionError((key,different))
            def score(pred):
                return float(f1(counts(pred,ty,live).sum(0)))
            replay=score(calibrated)
            s40=score(assign(p,.4))
            ext=score(assign(p,tau))
            metrics=evaluate_rows(p,ty,live)
            transfer,y,live=info['transfer']
            p,_=predict(net,transfer)
            tr=float(f1(counts(assign(p,row.threshold),y,live).sum(0)))
            rows.append(dict(study=name,method=row.method,seed=row.seed,lam=row.lam,
                       f1_saved=row.f1_overall,f1_replay=replay,changed=different,
                       tau=row.threshold,tau_extended=tau,f1_extended=ext,f1_40=s40,
                       f1_transfer=tr,**metrics))
            print(name,key,'changes',different,'F1 at .4',round(s40,4),'transfer',round(tr,4),flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(out/'checkpoint_audit.csv',index=False)
    avg=table[table.study!='exact1'].groupby('method').mean(numeric_only=True)
    avg.drop(columns='seed').to_csv(out/'calibration.csv')
    print(avg[['f1_saved','f1_extended','f1_40','f1_transfer','log_loss','brier','ece15']].to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--device',default='auto')
    a=p.parse_args()
    run(a.root,a.device)
