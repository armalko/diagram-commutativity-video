"""Summarize timing and exact-basis ablations from saved results."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from analyse import contrast

def timing(root,out):
    for label,extra,ms in [('lag',['device'],'ms'),('vote',['k'],'ms_per_clip'),
                           ('training',['device'],'ms')]:
        z=pd.read_csv(root/(label+'_timing.csv'))
        keys=extra+['frames','batch','method']
        h=z.groupby(keys)
        tab=h[ms].agg(median='median',low=lambda v:v.quantile(.25),high=lambda v:v.quantile(.75))
        tab['products']=h.products.mean()
        for field in ['abs_loss_error','max_grad_error','max_error','max_first_grad_diff']:
            if field in z:
                tab[field]=h[field].max()
        tab=tab.reset_index()
        idx=keys[:-1]
        base=tab[tab.method=='dfs'][idx+['median']].rename(columns={'median':'dfs_ms'})
        tab=tab.merge(base,on=idx)
        tab['speedup']=tab.dfs_ms/tab['median']
        tab.to_csv(out/(label+'_timing.csv'),index=False)

def basis(root,out):
    z=pd.read_csv(root/'basis_train/runs.csv')
    ref=pd.read_csv(out/'all_runs.csv')
    ref=ref[ref.study.isin(['main','repeat'])&ref.method.isin(['dfs','ce','mc'])]
    both=pd.concat([z,ref])
    assert (both.groupby('seed').init.nunique()==1).all()
    assert (both.groupby('method').size()==10).all()
    b=both.groupby('method')
    summary=b[['checks','products','f1_overall','f1_long','f1_short','probe','rejected','p_null']].mean()
    summary['sd']=b.f1_overall.std()
    summary.to_csv(out/'basis_train.csv')
    v=pd.read_csv(root/'basis_votes/runs.csv',dtype={'scene':str})
    assert v.shape[0]==4*3*12
    h=v.groupby(['dataset','method','seed'])[['tp','pred','truth','changed']].sum()
    h['micro']=2*h.tp/(h.pred+h.truth)
    h['max_error']=v.groupby(['dataset','method','seed']).max_abs_error.max()
    base=h.groupby(['dataset','method']).mean()
    base['sd']=h.groupby(['dataset','method']).micro.std()
    base.to_csv(out/'basis_votes.csv')
    comparisons=[]
    for ds,d in v.groupby('dataset'):
        blocks={}
        for method,m in d.groupby('method'):
            if ds=='full':
                blocks[method]=np.stack([np.load(root/'basis_votes'/ds/'fresh'/str(s)/'clips.npz')[method]
                                         for s in sorted(m.seed.unique())])
            else:
                blocks[method]=np.stack([r.sort_values('scene')[['tp','pred','truth']].to_numpy()
                                         for _,r in m.groupby('seed')])
        for method in ['min_dfs','min_short','split']:
            r=contrast(blocks[method],blocks['dfs'],seed=389)
            r['unit']='clip' if ds=='full' else 'scene'
            r['units']=r.pop('clips')
            r['unit_lo']=r.pop('clip_lo');r['unit_hi']=r.pop('clip_hi')
            comparisons.append(dict(dataset=ds,a=method,b='dfs',**r))
    pd.DataFrame(comparisons).to_csv(out/'basis_contrasts.csv',index=False)

def main(root):
    out=root/'tables'
    out.mkdir(exist_ok=True)
    timing(root,out)
    basis(root,out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    main(p.parse_args().root)
