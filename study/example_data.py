"""Build two deliberately illustrative test cases from a frozen supervised net."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from commtrack.scenes import generate,truth
from commtrack.engine import Dataset
from commtrack.graphs import FrameGraph
from commtrack.evaluate import predict,assign
from crosscheck import readnet
from votes import combine,votes,enumerate_votes
from run import savejson

def make(root,out):
    torch.set_num_threads(3)
    g=FrameGraph()
    x=generate('test',512)
    net=readnet(root/'main/ce_11/weights.pt','cpu')
    tau=json.loads((root/'main/ce_11/stats.json').read_text())['threshold']
    p,_=predict(net,Dataset(x,g))
    v,num=votes(p,g,g.dfs)
    y=truth(x.identity,g.edges)
    start=assign(p,tau)
    finish=assign(combine(p,v,2),tau)
    for k,a in [('ce',start),('dfs',finish)]:
        saved=np.load(root/'votes/main/synthetic/11'/(k+'.npz'))['prediction']
        np.testing.assert_array_equal(a,saved)
    # Filter for a two-way swap with traceable intermediate observations and
    # clear endpoints, then choose the first eligible clip in test order.
    choices={}
    for name,wrong,right in [('repair',start,finish),('damage',finish,start)]:
        found=[]
        mask=(y<12)&(wrong<12)&(wrong!=y)&(right==y)&(g.gaps[None,:,None]==5)
        for b,e,i in zip(*np.where(mask)):
            s,t=g.edges[e]
            j=int(y[b,e,i]); z=int(wrong[b,e,i])
            k=np.flatnonzero(y[b,e]==z)
            if not len(k):
                continue
            k=int(k[0])
            if wrong[b,e,k]!=j or right[b,e,k]!=z:
                continue
            ids=x.identity[b,s,[i,k]]
            if (ids<0).any():
                continue
            a0,a1=np.where(x.identity[b,s:t+1]==ids[0])[1],np.where(x.identity[b,s:t+1]==ids[1])[1]
            if min(len(a0),len(a1))<t-s+1:
                continue
            tracks=[x.features[b,np.arange(s,t+1),indices,:2] for indices in (a0,a1)]
            sep=np.linalg.norm(tracks[0]-tracks[1],axis=1)
            # Avoid labels close to plot edges or nearly overlapping endpoints.
            coords=np.stack(tracks)
            if (min(sep[0],sep[-1])<.175 or max(sep[0],sep[-1])>.78 or
                coords.min()<.04 or coords.max()>.96 or sep[1:-1].min()>.16):
                continue
            found.append((int(b),int(e),int(i),int(k),int(j),int(z),coords.tolist()))
        print(name,'examples',len(found),flush=True)
        if not found:
            continue
        b,e,i,k,j,z,tracks=found[0]
        s,t=g.edges[e]
        a=p[b,e]
        w=v[b,e]
        ans=[]
        for beta in [0.,.25,.5,1.,1.5,2.,3.,4.,6.,8.]:
            q=combine(a,w,beta)
            pred=assign(q,tau)
            def label(ix):
                return 'A' if ix==j else 'B' if ix==z else 'None' if ix==12 else 'Other'
            ans.append(dict(beta=beta,prob=q[[i,k]][:,[j,z]].tolist(),to=[label(pred[i]),label(pred[k])],
                  correct=int(pred[i]==j)+int(pred[k]==z)))
        terms=enumerate_votes(g,g.dfs)[e]
        def path_label(path):
            return [g.edges[path[0]][0]]+[g.edges[r][1] for r in path]
        def mat(path):
            a=np.eye(12,dtype='float32')
            for edge in path:
                a=a@p[b,edge,:,:12]
            return a
        terms_data=[]
        for pre,q,post in terms:
            factor=mat(pre).T @ mat(q) @ mat(post).T
            terms_data.append(dict(via=path_label(pre+(e,)+post),other=path_label(q),
                                   scores=factor[[i,k]][:,[j,z]].tolist()))
        np.testing.assert_allclose(np.mean([r['scores'] for r in terms_data],axis=0),
                                   w[[i,k]][:,[j,z]],atol=1e-6)
        choices[name]=dict(terms=terms_data,clip=b,edge=e,source=s,target=t,row=[i,k],col=[j,z],
           tracks=tracks,answers=ans,check_count=len(terms),threshold=tau,
           eligible_rows=len(found),votes=w[[i,k]][:,[j,z]].tolist(),
           raw=a[[i,k]][:,[j,z]].tolist(),mass=w[[i,k]].sum(1).tolist(),
           null=a[[i,k],-1].tolist())
        print('chosen',b,s,t,'states',[(r['beta'],r['to']) for r in ans])
    out.parent.mkdir(parents=True,exist_ok=True)
    savejson(out,choices)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--out',type=Path,default=Path('artifacts/examples.json'))
    a=p.parse_args()
    make(a.root,a.out)
