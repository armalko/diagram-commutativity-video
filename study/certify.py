"""Validate the TV certificates on the first held-out clips, using exact diameters."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from certificates import bounds,constants,exhaustive_width,suffix_envelope,witness
from commtrack.graphs import FrameGraph
from commtrack.scenes import generate,truth_matrices

def kernels_for(root,name,x,g):
    from crosscheck import readnet
    from commtrack.evaluate import predict
    from commtrack.engine import Dataset
    net=readnet(root/'main'/(name+'_11')/'weights.pt','cpu')
    p,_=predict(net,Dataset(x,g),batch=16)
    A=np.zeros((*p.shape[:2],p.shape[-1],p.shape[-1]),'float64')
    A[...,:-1,:]=p.astype('float64')
    A[...,-1,-1]=1
    return A/A.sum(-1,keepdims=True)

def describe(values,tol):
    x=values['actual'].to_numpy()
    low=values['lower'].to_numpy()
    hi=values['upper'].to_numpy()
    assert np.all(x>=low-1.e-10) and np.all(x<=hi+1.e-10)
    return dict(rows=len(x),max_violation=max(0.,(x-hi).max(),(low-x).max()),
                mean_true=x.mean(),mean_lower=low.mean(),mean_upper=hi.mean(),
                mean_slack=(hi-x).mean(),exact=np.mean(hi-x<1e-8),vacuous=np.mean(hi>=1.-1e-8),
                tolerance=tol,safe=int((hi<=tol).sum()),breach=int((low>tol).sum()),
                unresolved=int(((low<=tol)&(hi>tol)).sum()),observed_safe=int((x<=tol).sum()),
                observed_breach=int((x>tol).sum()))

def check(root,num):
    import torch
    torch.set_num_threads(3)
    g=FrameGraph()
    x=generate('test',512)
    from commtrack.scenes import subset
    x=subset(x,slice(0,num))
    gold=truth_matrices(x.identity,g.edges).astype('float64')
    out=root/'tables'
    out.mkdir(exist_ok=True)
    modes=['dfs','reverse','height']
    coeff=[dict(frames=n,tree=mode,**constants(FrameGraph(n),mode))
           for n in [8,12,16,20,24,32,48,64,96] for mode in modes]
    pd.DataFrame(coeff).to_csv(out/'certificate_constants.csv',index=False)
    rows=[]
    for name in ['ce','dfs','mc']:
        A=kernels_for(root,name,x,g)
        for mix in ([1.,.1,.01] if name=='dfs' else [1.]):
            stores={m:[] for m in modes+['mc','height_envelope']}
            rng=np.random.default_rng(7617)
            for j in range(0,num,8):
                sl=slice(j,j+8)
                P=mix*A[sl]+(1.-mix)*gold[sl]
                exact={(s,t):diam for s,t,diam in exhaustive_width(g,P,chunk=48)}
                env={(s,t):v for s,t,v in suffix_envelope(g,P)}
                random=witness(g,P,g.random_pairs(rng))
                for mode in modes:
                    for s,t,low,high,_ in bounds(g,P,mode):
                        clips,idx=np.where(x.valid[sl,s])
                        z=exact[s,t][clips,idx]
                        stores[mode].append(pd.DataFrame(dict(clip=j+clips,s=s,t=t,start=idx,
                            lower=low[clips,idx],upper=high[clips,idx],actual=z)))
                        if mode=='height':
                            stores['height_envelope'].append(pd.DataFrame(dict(clip=j+clips,s=s,t=t,start=idx,
                                lower=low[clips,idx],upper=np.minimum(env[s,t],high)[clips,idx],actual=z)))
                            stores['mc'].append(pd.DataFrame(dict(clip=j+clips,s=s,t=t,start=idx,
                                lower=random.get((s,t),np.zeros_like(low))[clips,idx],
                                upper=1.,actual=z)))
            for mode in stores:
                values=pd.concat(stores[mode],ignore_index=True)
                meta=dict(net=name,mix=mix,tree=mode,clips=num)
                for group,d in [('rows',values),('clips',values.groupby('clip')[['lower','upper','actual']].max())]:
                    for tol in [.05,.1,.25,.5]:
                        rows.append(dict(**meta,unit=group,**describe(d,tol)))
                print(name,mix,mode, {k: round(v,5) for k,v in describe(values,.1).items()
                      if k in ('mean_true','mean_upper','mean_slack','vacuous','unresolved','safe','breach')},flush=True)
            pd.DataFrame(rows).to_csv(out/'certificate_audit.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--clips',type=int,default=512)
    args=p.parse_args()
    check(args.root,args.clips)
