"""Rebuild and audit all coverage statistics from the stored clip counts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def check(root,df):
    assert len(df)==1584
    assert not df.duplicated(['dataset','scene','seed','method','group']).any()
    assert (df[df.method.isin(['two','split','mc40'])].checks==40).all()
    for (domain,scene,seed),part in df.groupby(['dataset','scene','seed']):
        path=Path(domain)/scene/str(seed)/'clips.npz'
        with np.load(root/'visibility'/path) as saved:
            files={k:saved[k] for k in saved.files}
        for row in part.itertuples():
            a=files[row.method+'__'+row.group]
            np.testing.assert_array_equal(a.sum(0),[row.tp,row.pred,row.truth,row.rows])
        for method in part.method.unique():
            v=lambda group:files[method+'__'+group]
            np.testing.assert_array_equal(v('all'),v('early')+v('new')+v('present'))
            np.testing.assert_array_equal(v('all'),v('early')+v('no_root')+v('reachable'))
            for group in part.group.unique():
                np.testing.assert_array_equal(v(group)[:,2:],files['ce__'+group][:,2:])
        # Both reference studies are independent runs of the same CPU rule.
        with np.load(root/'inference_controls'/path) as saved:
            for method in ['ce','root','dfs','mc','forest']:
                key='mc0' if method=='mc' else method
                np.testing.assert_array_equal(files[method+'__all'][:,:3],saved[key])
        with np.load(root/'basis_votes'/path) as saved:
            np.testing.assert_array_equal(files['split__all'][:,:3],saved['split'])


def summarize(root):
    raw=pd.read_csv(root/'visibility/runs.csv',dtype={'scene':str})
    check(root,raw)
    out=root/'tables'
    out.mkdir(parents=True,exist_ok=True)
    index=['dataset','group','method']
    cols=['tp','pred','truth','rows']
    def scores(d):
        d=d.copy()
        d['f1']=2*d.tp/(d.pred+d.truth).replace(0,np.nan)
        return d
    byseed=scores(raw.groupby(index+['seed'])[cols].sum())
    scene=scores(raw).groupby(index+['scene']).f1.mean().unstack('method')
    scene['split_minus_two_pp']=(scene.split-scene.two)*100
    stats=byseed.groupby(level=index).mean()
    checks=raw.groupby(index)[['checks','terms','edges']].mean()
    stats=stats.join(checks)
    pairs=byseed.f1.unstack('method')
    diff=100*(pairs.split-pairs.two)
    contrast=diff.groupby(level=['dataset','group']).agg(['mean','min','max'])
    contrast.columns=['split_minus_two_pp','min_seed_pp','max_seed_pp']
    z=scene['split_minus_two_pp'].groupby(level=['dataset','group'])
    contrast['positive_scenes']=z.apply(lambda s:int((s>0).sum()))
    contrast['total_scenes']=z.count()
    contrast['min_scene_pp']=z.min()
    contrast['max_scene_pp']=z.max()
    for path,d in [('summary',stats),('scenes',scene),('per_seed',byseed),('contrasts',contrast)]:
        d.reset_index().to_csv(out/('visibility_'+path+'.csv'),index=False)
    print(contrast.round(4).to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    summarize(p.parse_args().root)
