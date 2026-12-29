"""Zero-shot geometry transfer from the MOT17 train videos to MOT20 train videos.
Read external_protocol.md before interpreting the output.
"""
import argparse
from pathlib import Path
import time
import hashlib
import json
import numpy as np
import torch
from commtrack.engine import Dataset,OptimizerRun,sync
from commtrack.graphs import FrameGraph
from commtrack.scenes import Scenes,truth
from commtrack.evaluate import predict,f1
from crosscheck import readnet
from mot17 import SEQS,read_sequence,read_numeric,dataset,verify_archive
from run_real import per_record_masks
from rerank import evaluate
from votes import options,votes,combine
from run import csvout,savejson

SOURCE='https://motchallenge.net/data/MOT20Labels.zip'
ARCHIVE=Path('.work/MOT20Labels.zip')
SHA256='95decf629c332f80ace18024bf876996e6be89908ec593f05cda000270d6d9ad'
TARGETS=('01','02','03','05')
TAU=(.35,.15,.50)

def verify_target(fetch):
    if fetch and not ARCHIVE.exists():
        import urllib.request
        with urllib.request.urlopen(SOURCE,timeout=90) as f:
            data=f.read(30_000_001)
        if hashlib.sha256(data).hexdigest()!=SHA256:
            raise ValueError('Unexpected MOT20 archive. Check file before use.')
        ARCHIVE.parent.mkdir(parents=True,exist_ok=True)
        ARCHIVE.write_bytes(data)
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()!=SHA256:
        raise ValueError('Unexpected archive checksum')

def fit(root,g,device,seeds):
    records=[read_sequence(s) for s in SEQS]
    x,_=dataset(records)
    d=Dataset(x,g,device)
    d.mask=torch.as_tensor(per_record_masks(records,g,.1),device=device)
    for seed in seeds:
        path=root/f'ce_{seed}.pt'
        if path.exists() and path.with_suffix('.json').exists():
            continue
        start=time.perf_counter()
        run=OptimizerRun(d,'ce',seed,0.,4,250,24,.003)
        traces=torch.stack([run.step() for _ in range(250)])
        sync(device)
        seconds=time.perf_counter()-start
        values=traces.cpu().numpy()
        assert np.isfinite(values).all()
        torch.save({k:v.detach().cpu() for k,v in run.net.state_dict().items()},path)
        savejson(path.with_suffix('.json'),dict(seed=seed,init=run.init_hash,steps=250,batch=4,
                   labelled=int(d.mask.sum()),pairs=int(d.mask.numel()),training=train_names(),
                   seconds=seconds,ce_last40=float(values[-40:,0].mean())))
        print('Fitted MOT17 only',seed,round(seconds,1),'s',flush=True)
        del run

def train_names():
    return ['MOT17-'+s for s in SEQS]

def score_sequence(rec,g,net,device,seed,output,threshold):
    x,_=dataset([rec])
    k=rec['k']
    n=len(x)
    seq=rec['seq']
    opt=options(g,seed)
    rows=[]
    step=max(1,min(12,int(14000/(k*k))))
    all_counts={}
    primary={}
    changes={}
    obs={}
    # A small block limits peak memory for crowded clips. All detections are
    # kept. There is no cap on the number of input or output observations.
    for i in range(0,n,step):
        z=Scenes(x.features[i:i+step],x.identity[i:i+step],None,None,None)
        d=Dataset(z,g,device)
        prob,_=predict(net,d,batch=step)
        y=truth(z.identity,g.edges)
        live=z.valid[:,g.src]
        base={}
        for rule,checks in opt.items():
            v,num=votes(prob,g,checks,block=step)
            obs[rule]=int((num>0).sum())
            new=combine(prob,v,2.) if checks else prob
            for tau in TAU:
                if rule=='ce':
                    from commtrack.evaluate import assign
                    base[tau]=assign(prob,tau)
                r,pred,by=evaluate(new,y,live,g,tau,base[tau])
                if tau==TAU[0]:
                    primary.setdefault(rule,[]).append(pred.astype('uint8'))
                key=rule,tau
                for label,arr in by.items():
                    all_counts.setdefault((rule,tau,label),[]).append(arr)
                changes.setdefault(key,[]).append([r['changed'],r['gained'],r['lost']])
        if (i//step)%12==0:
            print('  scene',seq,'seed',seed,'clips',min(i+step,n),'/',n,flush=True)
    for rule in opt:
        data={'assignment':np.concatenate(primary[rule],axis=0)}
        for tau in TAU:
            changed,gained,lost=np.sum(changes[rule,tau],0)
            meta=dict(dataset='mot20' if not threshold else 'mot20_filter',scene=seq,method=rule,seed=seed,
                      weight=0 if rule=='ce' else 2,threshold=tau,clips=n,boxes=int(x.valid.sum()),
                      unassigned=rec['unassigned'],rows=int(x.valid[:,g.src].sum()),edges=obs[rule],
                      changed=int(changed),gained=int(gained),lost=int(lost))
            for group in ['overall','long','short']:
                c=np.concatenate(all_counts[rule,tau,group],axis=0)
                data[f'{group}_{tau}']=c
                if tau==TAU[0]:
                    data[group]=c
                t,p,q=c.sum(0)
                meta.update({group+'_tp':int(t),group+'_pred':int(p),group+'_true':int(q),
                             group+'_f1':float(f1(c.sum(0)))})
            rows.append(meta)
        np.savez_compressed(output/(rule+'.npz'),**data)
    savejson(output/'stats.json',rows)
    return rows

def run(a):
    torch.set_num_threads(a.threads)
    verify_archive()
    verify_target(a.fetch)
    root=a.root/'mot20'
    root.mkdir(parents=True,exist_ok=True)
    conf=dict(seeds=a.seeds,device=a.device,threads=a.threads,sha256=SHA256,torch=str(torch.__version__),
              numpy=np.__version__,beta=2.,cost=list(TAU),train=train_names(),targets=list(TARGETS))
    if (root/'config.json').exists() and json.loads((root/'config.json').read_text())!=conf:
        raise ValueError('Configuration changed. Use a new root')
    savejson(root/'config.json',conf)
    g=FrameGraph()
    fit(root,g,a.device,a.seeds)
    rows=[]
    for cut in [0.,.5]:
        for seq in TARGETS:
            rec=read_numeric(ARCHIVE,'MOT20Labels/train/MOT20-'+seq+'/',seq,'det',16,4401,cut)
            assert rec['k']<255
            print('Target',seq,'det cutoff',cut,'clips',rec['clips'],'K',rec['k'],flush=True)
            for seed in a.seeds:
                folder=root/('all' if not cut else 'filtered')/seq/str(seed)
                folder.mkdir(parents=True,exist_ok=True)
                if (folder/'stats.json').exists():
                    results=json.loads((folder/'stats.json').read_text())
                else:
                    net=readnet(root/f'ce_{seed}.pt',a.device)
                    results=score_sequence(rec,g,net,a.device,seed,folder,cut)
                rows.extend(results)
                print(seq,seed,' | '.join(f"{r['method']} {r['overall_f1']:.4f}"
                     for r in results if r['threshold']==TAU[0]),flush=True)
                csvout(root/'runs.csv',rows)
    print('Done',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--seeds',nargs='+',type=int,default=[11,23,47])
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=4)
    run(p.parse_args())
