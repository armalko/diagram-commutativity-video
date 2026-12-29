"""Summaries from saved counts; no PyTorch needed. All intervals are paired."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def micro(counts):
    c=np.asarray(counts)
    return 2*c[...,0]/np.maximum(c[...,1]+c[...,2],1)


def contrast(a,b,reps=5000,seed=381):
    """Paired bootstrap. Separate test-only variability and crossed resampling."""
    rng=np.random.default_rng(seed)
    assert a.shape==b.shape
    runs,n,dim=a.shape
    # rows are clips, columns flatten (arm, seed, counter)
    flat=np.stack((a,b)).transpose(2,0,1,3).reshape(n,-1).astype(float)
    cl=[]; both=[]
    remain=reps
    while remain>0:
        batch=min(250,remain)
        weights=rng.multinomial(n,np.ones(n)/n,size=batch)
        sums=(weights@flat).reshape(batch,2,runs,dim)
        scores=micro(sums)
        per_seed=scores[:,0]-scores[:,1]
        cl.append(per_seed.mean(axis=1))
        rnd=rng.integers(0,runs,size=(batch,runs))
        both.append(np.take_along_axis(per_seed,rnd,axis=1).mean(axis=1))
        remain-=batch
    per=(micro(a.sum(axis=1))-micro(b.sum(axis=1)))*100
    lo,hi=np.quantile(np.concatenate(cl)*100,[.025,.975])
    lo2,hi2=np.quantile(np.concatenate(both)*100,[.025,.975])
    return dict(seeds=runs,clips=n,delta_pp=per.mean(),sd_pp=per.std(ddof=1),
                min_pp=float(per.min()),max_pp=float(per.max()),positive=int((per>0).sum()),
                clip_lo=lo,clip_hi=hi,cross_lo=lo2,cross_hi=hi2)


def load_runs(root):
    frames=[]
    for file in sorted(root.glob('*/runs.csv')):
        if not (file.parent/'graph.json').exists():
            continue
        df=pd.read_csv(file)
        df['study']=file.parent.name
        df['source']=str(file.parent)
        frames.append(df)
    return pd.concat(frames,ignore_index=True)


def load_clips(df,m,group):
    subset=df[df.method==m].sort_values('seed')
    out=[]
    for r in subset.itertuples():
        count=np.load(Path(r.source)/f'{m}_{r.seed}'/'clips.npz')[group]
        if group=='overall':
            assert abs(micro(count.sum(0))-r.f1_overall)<1e-10
        out.append(count)
    return np.stack(out)


def summarise_synthetic(root,output):
    df=load_runs(root)
    df.to_csv(output/'all_runs.csv',index=False)
    values=['f1_overall','f1_short','f1_long','f1_recent','f1_crowded','probe',
            'precision','recall','rejected','true_exit','p_null','ms_step','products',
            'checks','total_train_sec','train_sec','prep_sec','val_f1','threshold','lam']
    def summary(what):
        avg=what.groupby('method')[values].mean()
        avg['sd']=what.groupby('method').f1_overall.std()
        avg['n']=what.groupby('method').size()
        return avg.reset_index()
    core=df[df.study.isin(['main','repeat'])&df.method.isin(['ce','mc','dfs'])]
    assert core.groupby('seed').init.nunique().max()==1
    assert not core.duplicated(['method','seed']).any()
    assert len(core)==3*10
    main=summary(core)
    main.to_csv(output/'ten_seeds.csv',index=False)
    print(main[['method','n','f1_overall','probe','ms_step','total_train_sec']].to_string(index=False))
    results=[]
    for name,sub in df.groupby('study'):
        d=summary(sub)
        d['study']=name
        results.append(d)
    pd.concat(results).to_csv(output/'by_study.csv',index=False)
    contrasts=[]
    targets={'ten':core,'planned':df[df.study=='main']}
    for name in ['label01','label05','label50','label100','clean','noisy','busy','frames24','sparse','triangle_free']:
        s=df[df.study==name]
        if len(s) and (s.groupby('method').size()>=3).all():
            targets[name]=s
    for name,s in targets.items():
        assert s.groupby('seed').init.nunique().max()==1
        groups=['overall','long','recent','crowded'] if name=='ten' else ['overall']
        for group in groups:
            pairs=[('dfs','mc'),('dfs','ce'),('mc','ce')]
            if name=='planned':
                pairs.extend([('triangle','ce'),('exact','ce'),('all','ce'),('all','dfs')])
            for u,v in pairs:
                a=load_clips(s,u,group)
                b=load_clips(s,v,group)
                r=contrast(a,b)
                contrasts.append(dict(study=name,group=group,a=u,b=v,**r))
    c=pd.DataFrame(contrasts)
    c.to_csv(output/'contrasts.csv',index=False)
    print(c.iloc[:3][['a','b','delta_pp','sd_pp','clip_lo','clip_hi','cross_lo','cross_hi']].to_string(index=False))
    d=core.pivot(index='seed',columns='method',values='f1_overall')
    d['delta_dfs_mc_pp']=100*(d.dfs-d.mc)
    d['delta_dfs_ce_pp']=100*(d.dfs-d.ce)
    d.to_csv(output/'paired.csv')
    # Count curves are stored per model. Use a common threshold at every step.
    curves=[]
    for r in core.itertuples():
        t=pd.read_csv(Path(r.source)/f'{r.method}_{r.seed}'/'curve.csv')
        t['method']=r.method
        t['seed']=r.seed
        t['inc_setup']=t.elapsed+r.init_sec+r.prep_sec
        curves.append(t)
    pd.concat(curves).to_csv(output/'curves.csv',index=False)


def summarise_real(root,output,name='real'):
    df=pd.read_csv(root/name/'runs.csv',dtype={'test_scene':str,'val_scene':str})
    assert df.test_scene.nunique()==7
    assert all(df.test_scene!=df.val_scene)
    assert (df[df.seed>0].groupby(['seed','test_scene']).init.nunique()==1).all()
    arr=[]
    for (m,s),d in df.groupby(['method','seed']):
        assert len(d)==7 and d.test_scene.nunique()==7
        tp,pr,gt=d[['tp','pr','gt']].sum()
        ok40=2*d.tp_40.sum()/(d.pred_40.sum()+gt) if s else np.nan
        active=d.rows.sum()
        out=dict(method=m,seed=s,micro=2*tp/(pr+gt),macro=d.f1_overall.mean(),f1_40=ok40,
                 tp=tp,pr=pr,gt=gt,precision=tp/pr if pr else 0,recall=tp/gt,
                 reject=1-pr/active,ref_exit=1-gt/active,conflict=d.incompatible.sum(),
                 missed=d.masked_missed.sum(),strict_only=d.strict_only.sum())
        arr.append(out)
    pairs=pd.DataFrame(arr)
    pairs.to_csv(output/(name+'_runs.csv'),index=False)
    avg=pairs.groupby('method').mean(numeric_only=True).drop(columns='seed')
    avg['sd']=pairs.groupby('method').micro.std()
    avg.to_csv(output/(name+'_summary.csv'))
    w=df.pivot_table(index='test_scene',columns='method',values='f1_overall')
    w.to_csv(output/(name+'_scenes.csv'))
    print(avg[['micro','macro','conflict','reject','sd']].to_string())


def summarise_cost(root,output):
    d=pd.read_csv(root/'prefix_timing.csv')
    agg=d.groupby(['frames','device','method']).agg(median_ms=('ms','median'),
                  q25=('ms',lambda x:np.quantile(x,.25)),q75=('ms',lambda x:np.quantile(x,.75)),
                  grad_max=('max_gradient_error','max'),products=('products','mean'))
    agg.to_csv(output/'timing.csv')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--root',type=Path,default=Path('results'))
    args=a.parse_args()
    out=args.root/'tables'
    out.mkdir(exist_ok=True)
    summarise_synthetic(args.root,out)
    if (args.root/'prefix_timing.csv').exists():
        summarise_cost(args.root,out)
    for name in ['real','real_gt']:
        if (args.root/name/'runs.csv').exists():
            summarise_real(args.root,out,name)
