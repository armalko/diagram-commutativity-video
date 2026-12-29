"""Compare two entire runs. Report exact matches, differences, F1 and fresh timing.

Use only local checkpoints from this project. Different accelerators may make
different floating point choices. Exit status 1 for a difference is optional.
"""
from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def section(rel):
    if rel.parts[0] in {'real','real_gt','votes','fresh','mot20','tracks',
                       'inference_controls','basis_votes','basis_train'}:
        return rel.parts[0]
    return 'synthetic'


def empty():
    return dict(files=0, arrays=0, elements=0, different_files=0, different_arrays=0,
                different_elements=0, max_abs_difference=0.0)


def load(path):
    if path.suffix=='.pt':
        w=torch.load(path,map_location='cpu',weights_only=True)
        return {k:v.detach().numpy() for k,v in w.items()}
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def compare(a,b):
    if a.keys()!=b.keys():
        raise ValueError('Different fields')
    elements=diff=bad=0
    worst=0.
    for key in a:
        x,y=a[key],b[key]
        if x.shape!=y.shape or x.dtype!=y.dtype:
            raise ValueError(f'Different array structure in field {key}')
        elements+=int(x.size)
        if np.array_equal(x,y,equal_nan=True):
            continue
        same=(x==y)|(np.isnan(x)&np.isnan(y))
        bad+=1
        diff+=int((~same).sum())
        delta=np.abs(x[~same].astype('float64')-y[~same].astype('float64'))
        worst=max(worst,float(np.nan_to_num(delta,nan=1.e308,posinf=1.e308).max()))
    return dict(files=1,arrays=len(a),elements=elements,different_files=int(bad>0),
                different_arrays=bad,different_elements=diff,max_abs_difference=worst)


def tally(totals,item):
    for k,v in item.items():
        totals[k]=max(totals[k],v) if k.startswith('max_') else totals[k]+v


def audit(left,right,pattern):
    files=lambda root:{p.relative_to(root) for p in root.rglob(pattern)}
    old,new=files(left),files(right)
    if not old or old!=new:
        raise ValueError(f'File lists differ for {pattern}. Missing {sorted(old-new)[:5]}, extra {sorted(new-old)[:5]}')
    groups=defaultdict(empty)
    fields=defaultdict(empty)
    stats=empty()
    differences=[]
    for f in sorted(old):
        a,b=load(left/f),load(right/f)
        item=compare(a,b)
        if item['different_files']:
            differences.append(dict(file=f.as_posix(),fields=[k for k in a
                  if not np.array_equal(a[k],b[k],equal_nan=True)],**item))
        tally(groups[section(f)],item)
        tally(stats,item)
        if pattern=='*.npz':
            by_kind=defaultdict(list)
            for k,x in a.items():
                kind=('assignments' if k in ('assignment','prediction') else
                      'trajectory_ids' if k=='component' else
                      'counts' if x.dtype.kind in 'iub' else 'floating_point')
                by_kind[kind].append(k)
            for kind,keys in by_kind.items():
                tally(fields[kind],compare({k:a[k] for k in keys},{k:b[k] for k in keys}))
    return dict(total=stats,groups=dict(groups),by_content=dict(fields),differences=differences)


def extract(root):
    table=lambda f:pd.read_csv(root/'tables'/f)
    scores=table('ten_seeds.csv').set_index('method')
    votes=table('votes_summary.csv').set_index(['study','method'])
    ids=table('track_summary.csv').set_index(['dataset','level','method'])
    training=table('training_timing.csv')
    long=training[(training.frames==128)&(training.method=='parallel')]
    timings={r.device:dict(dfs_ms=r.dfs_ms,scan_ms=r.median,speedup=r.speedup)
             for r in long.itertuples()}
    out=dict(ten_seed_f1=scores.f1_overall.to_dict(),
             dfs_minus_mc_pp=100*float(scores.at['dfs','f1_overall']-scores.at['mc','f1_overall']),
             step_128=timings)
    for data,arm in [('real','mot17'),('mot20','mot20')]:
        v=votes.loc[data].overall
        out[arm]=dict(link_f1=v.to_dict(),dfs_gain_pp=100*float(v.dfs-v.ce),
            height_gain_pp=100*float(v.height-v.ce),
            video_score=ids.loc[arm,'video',:].score.to_dict())
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=Path('results'))
    parser.add_argument('--replica',type=Path,default=Path('replication/full'))
    parser.add_argument('--out',type=Path,default=Path('replication/comparison.json'))
    parser.add_argument('--strict',action='store_true',help='Exit 1 upon numeric differences')
    args=parser.parse_args()
    a,b=args.reference,args.replica
    if a.resolve()==b.resolve():
        raise ValueError('Choose two independent output folders')
    result={'scope':'All saved state tensors and NPZ arrays, comparing dtype, shape and exact values. NaN equals NaN. Timing and logs are not equality targets.'}
    changed=False
    for label,pattern in [('models','*.pt'),('archives','*.npz')]:
        result[label]=audit(a,b,pattern)
        print(label,result[label]['total'],flush=True)
        changed|=result[label]['total']['different_files']>0
    # Later supplements store only counts, metadata and summary statistics.
    # File-by-file equality is an additional check distinct from model equality.
    result['supplements']={}
    for folder in ['holdout', 'sampling']:
        files = lambda root: {x.name for x in (root/folder).iterdir() if x.suffix in {'.json','.csv'}}
        if not files(a) or files(a)!=files(b):
            raise ValueError(f'Different or empty file lists in {folder}')
        diff=[f for f in sorted(files(a)) if (a/folder/f).read_text() != (b/folder/f).read_text()]
        result['supplements'][folder] = {'files':len(files(a)), 'text_differences':diff}
        changed |= bool(diff)
        print(folder,result['supplements'][folder])
    result.update(reference=extract(a),replication=extract(b))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Comparison saved to',args.out)
    if changed and args.strict:
        raise SystemExit(1)


if __name__=='__main__':
    main()
