"""Summarize the trajectory and fixed-cost inference controls."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from analyse import contrast

def tracking(root,out):
    df=pd.read_csv(root/'tracks/runs.csv',dtype={'scene':str})
    assert len(df)==462 and df.duplicated(['method','scene','dataset','level','seed']).sum()==0
    assert df.groupby(['dataset','scene','level'])[['pred','gt']].nunique().max().max()==1
    keys=['dataset','level','method']
    pooled=df.groupby(keys+['seed'])[['idtp','pred','gt','tracks','proposals','rejected','backend_diff']].sum()
    pooled['score']=2*pooled.idtp/(pooled.pred+pooled['gt'])
    pooled['macro']=df.groupby(keys+['seed']).idf1.mean()
    pooled.to_csv(out/'track_runs.csv')
    avg=pooled.groupby(keys).mean()
    avg['sd']=pooled.groupby(keys).score.std()
    avg.to_csv(out/'track_summary.csv')
    scene=df.pivot_table(index=['dataset','level','scene'],columns='method',values='idf1')
    scene.to_csv(out/'track_scenes.csv')
    print(avg.reset_index().pivot(index=['dataset','level'],columns='method',values='score').round(6).to_string())
    results=[]
    for (ds,l),z in df.groupby(['dataset','level']):
        blocks={}
        for m,g in z.groupby('method'):
            blocks[m]=np.stack([d.sort_values('scene')[['idtp','pred','gt']].to_numpy() for _,d in g.groupby('seed')])
        for m in ['dfs','height','mc','triangle','local2','root']:
            c=contrast(blocks[m],blocks['ce'],seed=129)
            c['sequences']=c.pop('clips')
            c['scene_lo']=c.pop('clip_lo')
            c['scene_hi']=c.pop('clip_hi')
            results.append(dict(dataset=ds,level=l,method=m,**c))
    pd.DataFrame(results).to_csv(out/'track_contrasts.csv',index=False)

def controls(root,out):
    df=pd.read_csv(root/'inference_controls/runs.csv',dtype={'scene':str})
    assert df.groupby(['dataset','scene','seed']).method.nunique().min()==21
    keys=['dataset','method']
    g=df.groupby(keys+['seed'])
    val=g[['tp','pred','truth','clips']].sum()
    val['pooled']=2*val.tp/(val.pred+val.truth)
    val['macro']=g.f1.mean()
    val[['terms','edges','total_edges','checks']]=g[['terms','edges','total_edges','checks']].mean()
    val.to_csv(out/'inference_per_seed.csv')
    avg=val.groupby(keys).mean()
    avg['sd']=val.groupby(keys).pooled.std()
    avg.to_csv(out/'inference_summary.csv')
    print(avg.reset_index().pivot(index='method',columns='dataset',values='pooled').round(5).to_string())
    jitter=[]; extra=[]
    for ds,z in df.groupby('dataset'):
        t=z.pivot_table(index=['seed','scene'],columns='method',values='f1')
        ad=avg.loc[ds]
        cols=['mc'+str(i) for i in range(8)]
        draws=ad.loc[cols].pooled
        jitter.append(dict(dataset=ds,mean=draws.mean(),sd=draws.std(),worst=draws.min(),best=draws.max(),
                         delta_dfs_pp=(ad.loc['dfs','pooled']-draws.mean())*100,
                         win_count=int((ad.loc['dfs','pooled']>draws).sum())))
        for nm in ['forest','cycle4','mc_pool','mc0','breadth','reverse','dfs_targets','dfs_mass']:
            def read(m):
                sub=z[z.method==m].sort_values(['seed','scene'])
                if ds in ['mot17','mot20']:
                    return np.stack([v[['tp','pred','truth']].to_numpy() for _,v in sub.groupby('seed')])
                return np.stack([np.load(root/'inference_controls'/ds/'fresh'/str(s)/'clips.npz')[m]
                                 for s in sorted(sub.seed.unique())])
            c=contrast(read('dfs'),read(nm),seed=389)
            c['clusters']=c.pop('clips')
            c['cluster_lo']=c.pop('clip_lo')
            c['cluster_hi']=c.pop('clip_hi')
            delta=(t.dfs-t[nm]).groupby('scene').mean()
            extra.append(dict(dataset=ds,b=nm,win_groups=int((delta>0).sum()),groups=len(delta),**c))
    pd.DataFrame(jitter).to_csv(out/'mc_draws.csv',index=False)
    pd.DataFrame(extra).to_csv(out/'inference_contrasts.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    a=p.parse_args()
    out=a.root/'tables'
    out.mkdir(exist_ok=True)
    tracking(a.root,out)
    controls(a.root,out)
