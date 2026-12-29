"""Audit released counts and assignments offline, without loading a neural network."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from commtrack.scenes import generate,truth,label_mask
from commtrack.graphs import FrameGraph
from analyse import micro

def exact_counts(p,y,valid):
    k=y.shape[-1]
    assert y.shape==p.shape and np.all((p>=0)&(p<=k))
    assert np.all(p[~valid]==k)
    z=np.sort(p,axis=-1)
    assert not np.any((np.diff(z,axis=-1)==0)&(z[...,1:]<k))
    return np.stack([r.sum((1,2)) for r in [(p==y)&(p!=k)&valid,(p!=k)&valid,(y!=k)&valid]],axis=1)

def main(root):
    tab=root/'tables'
    path=lambda name:pd.read_csv(tab/(name+'.csv'))
    code=sorted(Path('commtrack').glob('*.py'))+[Path('check_graphs.py'),Path('run.py')]
    version=hashlib.sha256(b''.join(p.read_bytes() for p in code)).hexdigest()
    allruns=path('all_runs')
    assert len(allruns)==232
    recomputed=0
    saved_tables=[]
    for name,data in allruns.groupby('study'):
        folder=root/name
        conf=json.loads((folder/'config.json').read_text())
        assert conf['version']==version
        x=generate('test',conf['n_test'],frames=conf['frames'],k=conf['objects'],minimum=conf['minimum'],
                   noise=conf['noise'],turnover=conf['turnover'])
        g=FrameGraph(conf['frames'],tuple(conf['gaps']),conf['drop'],conf['graph_seed'])
        graph=json.loads((folder/'graph.json').read_text())
        assert g.edges==list(map(tuple,graph['edges'])) and g.all_pairs==graph['pairs']
        assert np.isclose(graph['label_fraction'],label_mask(conf['n_train'],g.E,conf['fraction']).mean())
        ty=truth(x.identity,g.edges)
        live=x.valid[:,g.src]
        assert data.groupby('seed').init.nunique().max()==1
        for row in data.itertuples():
            path0=folder/f'{row.method}_{row.seed}'
            assert (path0/'weights.pt').stat().st_size>0
            pred=np.load(path0/'pred.npz')['assignment']
            direct=exact_counts(pred,ty,live)
            np.testing.assert_array_equal(direct,np.load(path0/'clips.npz')['overall'])
            assert abs(micro(direct.sum(0))-row.f1_overall)<1.e-10
            recomputed+=1
    cfg=json.loads((root/'main/config.json').read_text())
    assert cfg['tune_seed'] not in set(allruns.seed)
    audit=path('checkpoint_audit')
    assert len(audit)==67
    if not audit.changed.sum():
        np.testing.assert_allclose(audit.f1_saved,audit.f1_replay,atol=1.e-12)
    for arm in ['real','real_gt']:
        df=pd.read_csv(root/arm/'runs.csv',dtype={'test_scene':str,'val_scene':str})
        assert len(df)==(161 if arm=='real' else 98)
        for r in df.itertuples():
            assert r.test_scene!=r.val_scene
            folder=root/arm/r.test_scene/f'{r.method}_{r.seed}'
            c=np.load(folder/'clips.npz')['overall']
            np.testing.assert_array_equal(c.sum(0),[r.tp,r.pr,r.gt])
            assert abs(micro(c.sum(0))-r.f1_overall)<1e-10
            saved_tables.append((arm,r.method,r.seed,r.test_scene))
    for arm,n in [('votes',189),('fresh',210),('mot20',504),('tracks',462),
                  ('inference_controls',819),('basis_train',40),('basis_votes',144)]:
        df=pd.read_csv(root/arm/'runs.csv',dtype={'scene':str})
        assert len(df)==n,(arm,len(df),n)
        if arm in ['votes','fresh','mot20']:
            for r in df.itertuples():
                if arm=='votes':
                    f=root/arm/r.dataset/r.scene/str(r.seed)/(r.method+'.npz')
                elif arm=='fresh':
                    f=root/arm/r.dataset/str(r.seed)/(r.method+'.npz')
                else:
                    f=root/arm/('all' if r.dataset=='mot20' else 'filtered')/r.scene/str(r.seed)/(r.method+'.npz')
                with np.load(f) as z:
                    c=z['overall' if arm!='mot20' else 'overall_'+str(r.threshold)]
                np.testing.assert_array_equal(c.sum(0),[r.overall_tp,r.overall_pred,r.overall_true])
                assert abs(micro(c.sum(0))-r.overall_f1)<1.e-10
        if arm=='tracks':
            np.testing.assert_allclose(df.idf1,2*df.idtp/(df.pred+df['gt']),atol=1.e-12)
            assert np.all(df.idtp<=df.pred) and np.all(df.idtp<=df['gt'])
            assert not df.duplicated(['method','scene','dataset','level','seed']).any()
        if arm=='basis_votes':
            assert df.max_abs_error.max()<3.e-5
    assert path('certificate_audit').max_violation.max()<1.e-10
    assert path('lag_timing').max_grad_error.max()<1.e-6
    assert path('training_timing').max_first_grad_diff.max()<3.e-6
    assert path('training_timing')['median'].gt(0).all()
    assert path('vote_timing').max_error.max()<1.e-5
    small=json.loads((tab/'frontier_exhaustive.json').read_text())
    assert small['ordered_inputs']==10400 and small['mismatches']==0
    errors=path('frontier_numeric')
    assert errors[['loss_error','grad_error','vote_error','pair_qr_error']].max().max()<1.e-11
    assert errors.count_mismatches.sum()==0
    scale=path('frontier_scale')
    assert (scale.peak_pairs<=scale.state_bound).all()
    forks=json.loads((tab/'fork_audit.json').read_text())
    assert forks['finite']['labellings']==117649 and forks['finite']['mismatches']==0
    assert forks['mot17']['clips_by_seed']==294 and forks['mot17']['mismatches']==0
    witness=json.loads((tab/'fork_witnesses.json').read_text())
    assert len(witness)==forks['mot17']['masked_misses']==path('fork_mot17').masked_miss.sum()
    from forks import ForkPlan,Witness
    from partial import as_maps
    g=FrameGraph()
    plan=ForkPlan(16,g.edges)
    for data in witness:
        seq,seed,clip=data.pop('scene'),data.pop('seed'),data.pop('clip')
        data['outcomes']=tuple(data['outcomes'])
        ass=np.load(root/'real'/seq/f'ce_{seed}'/'pred.npz')['assignment'][clip]
        assert plan.validate(as_maps(ass),Witness(**data))
    assert json.loads((root/'partial_check.json').read_text())['merge_errors']==0
    assert json.loads((root/'minimum.json').read_text())['temporal'][2]['minimum']==32
    from root_audit import summarize,case
    coverage=pd.read_csv(tab/'root_coverage.csv',dtype={'scene':str})
    assert len(coverage)==849 and not coverage.duplicated(['dataset','scene','seed','clip']).any()
    assert summarize(coverage.to_dict('records'))==json.loads((tab/'root_audit.json').read_text())
    # The selected example is release-specific. Other hardware may give
    # different predictions and therefore a different set of missed clips.
    recorded=json.loads((tab/'root_witness.json').read_text())
    assert case(g=g,root=root)==recorded
    assert json.loads((tab/'root_proxy.json').read_text())['correct_target']==21
    from visibility_summary import check as check_visibility
    check_visibility(root,pd.read_csv(root/'visibility/runs.csv',dtype={'scene':str}))
    plan=json.loads((tab/'cover_audit.json').read_text())
    assert plan['exhaustive']['ordered_inputs']==10400 and not plan['exhaustive']['mismatches']
    assert plan['temporal']['checks']==40 and plan['temporal']['eligible_terms']==175
    assert plan['temporal']['participating_edges']==38
    assert len(path('cover_numeric'))==24
    assert path('cover_numeric')[['loss_error','grad_error','vote_error']].max().max()<1.e-11
    from cover_dfs import CoverPlan
    from collections import Counter
    from basis import split_only
    cp=CoverPlan(g.n,g.edges)
    assert cp.count==122 and cp.reduced==40
    assert Counter(cp.expand(False))==Counter(z for v in split_only(g).values() for z in v)
    from holdout_stats import summarize as holdout_summary
    holdout_summary(root/'holdout', root, check_only=True, verbose=False)
    from sampling_audit import audit as audit_sampling
    from tempfile import TemporaryDirectory
    import contextlib, io
    with TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            audit_sampling(Path(tmp))
        for f in Path(tmp).iterdir():
            prior=root/'sampling'/f.name
            if f.suffix=='.csv':
                pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(prior),check_dtype=False)
            else:
                assert json.loads(f.read_text()) == json.loads(prior.read_text())
    print('Checked the MOT15 follow-up, paired resampling and random-schedule coverage.')
    print('Matched all 40 divergence checks and verified the clip-level visibility study.')
    assert len(list(root.rglob('*.pt')))==506
    print(f'OK. Rebuilt {recomputed} synthetic assignment tables and checked {len(saved_tables)} MOT17 fold rows.')
    print('Verified 506 checkpoints by file inventory. The stored neural replay audit covers',len(audit),'models.')
    print('All view-level counts, timing equivalence checks, sample splits and certificate inequalities passed.')
    print('MOT archives were not required. Use full replication for a new evaluation against raw boxes.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    main(p.parse_args().root)
