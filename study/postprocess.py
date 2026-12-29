"""Pool correct, predicted and reference links. Preserve training seeds as paired units."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyse import contrast, micro,load_runs,load_clips

def collect(root):
    for file in ['fresh','votes','mot20']:
        df=pd.read_csv(root/file/'runs.csv',dtype={'scene':str})
        for ds,d in df.groupby('dataset'):
            if file=='mot20':
                for t,z in d.groupby('threshold'):
                    yield file,ds,ds+('_'+str(t) if t!=.35 else ''),z
            else:
                yield file,ds,ds,d

def pooled(d):
    r={'clips':d.clips.sum() if 'clips' in d else np.nan,
       'scenes':len(d),'weight':d.weight.mean(),'changed':d.changed.sum(),
       'gained':d.gained.sum(),'lost':d.lost.sum(),'macro':d.overall_f1.mean(),
       'rows':d.rows.sum(),'edges':d.edges.mean()}
    for group in ['overall','long','short','fixed_overall']:
        if group+'_tp' not in d:
            continue
        t,p,y=[d[group+'_'+name].sum() for name in ['tp','pred','true']]
        r[group]=float(2*t/(p+y)) if p+y else np.nan
        if group=='overall':
            r.update(tp=t,pred=p,truth=y,precision=t/p if p else 0,recall=t/y if y else 0,
                    rejection=1.-p/r['rows'])
    return r

def paired_block(root,file,ds,d,m):
    # Synthetic sampling units are clips. In real data the independent-source
    # proxy is the video. Folds share training scenes and are descriptive.
    subset=d[d.method==m]
    raw=[]
    for seed,rows in subset.groupby('seed'):
        if ds=='real' or file=='mot20':
            c=rows.sort_values('scene')[['overall_tp','overall_pred','overall_true']].to_numpy()
        else:
            assert len(rows)==1
            path=root/file/ds
            if file=='votes':
                path=path/'synthetic'
            c=np.load(path/str(seed)/(m+'.npz'))['overall']
        assert abs(micro(c.sum(0))-pooled(rows)['overall'])<1e-10
        raw.append(c)
    return np.stack(raw)

def votes_summary(root,out):
    runs=[]; scenes=[]; contrasts=[]
    for file,ds,name,d in collect(root):
        assert not d.duplicated(['method','scene','seed']).any()
        assert len(d.method.unique())==7
        for (seed,m),z in d.groupby(['seed','method']):
            r=pooled(z)
            runs.append(dict(study=name,method=m,seed=seed,**r))
        for (scene,m),z in d.groupby(['scene','method']):
            r=z[['overall_f1','long_f1','short_f1','weight','rows','overall_true','changed','gained','lost']].mean()
            scenes.append(dict(study=name,scene=scene,method=m,**r.to_dict()))
        if name!=ds or ds=='mot20_filter':
            continue
        blocks={m:paired_block(root,file,ds,d,m) for m in d.method.unique()}
        for u,v in [('dfs','ce'),('dfs','mc'),('dfs','local2'),('dfs','root'),('dfs','triangle'),
                    ('height','ce'),('height','mc'),('height','dfs'),('height','local2'),('height','root'),
                    ('height','triangle'),('mc','ce'),('local2','ce')]:
            a,b=blocks[u],blocks[v]
            assert np.array_equal(a[...,2],b[...,2])
            r=contrast(a,b,seed=817)
            real=file=='mot20' or ds=='real'
            if real:
                leave=[]
                for k in range(a.shape[1]):
                    f=(micro(a.sum(1)-a[:,k])-micro(b.sum(1)-b[:,k])).mean()*100
                    leave.append(f)
                diff=(micro(a)-micro(b)).mean(0)*100
                r.update(loo_min=min(leave),loo_max=max(leave),scene_win=int((diff>0).sum()),
                         min_scene=diff.min(),max_scene=diff.max())
            r['units']=r.pop('clips')
            r['unit']='scene' if real else 'clip'
            r['unit_lo']=r.pop('clip_lo');r['unit_hi']=r.pop('clip_hi')
            contrasts.append(dict(study=name,a=u,b=v,**r))
    tab=pd.DataFrame(runs)
    tab.to_csv(out/'votes_per_seed.csv',index=False)
    avg=tab.groupby(['study','method']).mean(numeric_only=True).drop(columns='seed')
    avg['sd']=tab.groupby(['study','method']).overall.std()
    avg['n']=tab.groupby(['study','method']).size()
    avg.to_csv(out/'votes_summary.csv')
    scene=pd.DataFrame(scenes)
    scene.to_csv(out/'votes_scenes.csv',index=False)
    c=pd.DataFrame(contrasts)
    c.to_csv(out/'votes_contrasts.csv',index=False)
    print(avg.reset_index().pivot(index='study',columns='method',values='overall').round(5).to_string())
    print(c.query("a=='dfs' and b in ('mc','ce')")[['study','a','b','delta_pp','cross_lo','cross_hi','loo_min','loo_max']].round(4).to_string(index=False))

def supplemental(root,out):
    df=load_runs(root)
    d=df[df.study.isin(['main','extended','repeat'])]
    ten=d.groupby('method').mean(numeric_only=True)
    ten['sd']=d.groupby('method').f1_overall.std()
    ten['n']=d.groupby('method').size()
    assert (ten.n==10).all()
    ten.drop(columns='seed').to_csv(out/'main_extended.csv')
    a=df[df.study.isin(['controls','exact1'])&(df.method=='exact')]
    blocks={k:load_clips(d,k,'overall') for k in d.method.unique()}
    blocks['exact1']=load_clips(a,'exact','overall')
    r=[]
    for k,z in blocks.items():
        for ref in ['ce','dfs','mc']:
            if k==ref:
                continue
            r.append(dict(a=k,b=ref,**contrast(z,blocks[ref],seed=273)))
    pd.DataFrame(r).to_csv(out/'extra_contrasts.csv',index=False)
    sparse=[]
    for study,z in df[df.study.str.startswith('sparse')].groupby('study'):
        seed=json.loads((root/study/'config.json').read_text())['graph_seed']
        g=json.loads((root/study/'graph.json').read_text())
        vals=z.groupby('method').f1_overall.mean()
        sparse.append(dict(seed=seed,edges=len(g['edges']),labels=g['supervised_rows'],checks=g['dfs'],
                           pairs=g['pairs'],ce=vals.ce,mc=vals.mc,dfs=vals.dfs,delta_pp=100*(vals.dfs-vals.mc)))
    pd.DataFrame(sparse).to_csv(out/'sparse_graphs.csv',index=False)
    # Direct checkpoint replay at fixed threshold and transfer.
    audit=pd.read_csv(out/'checkpoint_audit.csv')
    assert len(audit)==67
    perf=df[df.study.isin(['weak','strong','main','controls'])]
    perf=perf[perf.method.isin(['ce','mc','dfs','exact','all','triangle','root','reverse','local'])]
    perf.groupby(['method','lam'])[['probe','f1_overall','rejected','true_exit','p_null']].mean().to_csv(out/'lambda.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    a=p.parse_args()
    out=a.root/'tables'
    out.mkdir(exist_ok=True)
    votes_summary(a.root,out)
    supplemental(a.root,out)
