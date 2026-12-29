"""Reproducible structural, differential and scaling checks for COVER.md."""
import argparse
from collections import Counter,defaultdict
from itertools import permutations,product
from pathlib import Path
import json
import numpy as np
import torch
from check_graphs import checks
from commtrack.graphs import FrameGraph
from commtrack.paths import PathPlan
from cover_dfs import CoverPlan,verify
from cover_loss import evaluate,branch_votes
from fast_votes import common_prefix
from frontier_audit import case
from verification import writecsv
from votes import votes,enumerate_votes


def oracle(p):
    ids={e:i for i,e in enumerate(p.edges)}
    pairs=defaultdict(list)
    for s in range(p.n):
        for a,b in checks(p.adj,s):
            pair=tuple(tuple(ids[e] for e in route) for route in (a,b))
            pairs[s,a[-1][1]].append(pair)
    return pairs


def structural(p):
    checks=oracle(p)
    raw=Counter(z for rows in checks.values() for z in rows)
    core={(a,b) for a,b in raw if a[0]!=b[0]}
    assert Counter(p.expand())==raw
    assert set(p.expand(False))==core
    assert p.ballots.tolist()==list(map(len,enumerate_votes(p,checks)))
    assert p.reduced<=len(p.roots)*p.E and p.count==sum(raw.values())
    return len(core)


def small(n=5):
    choices=[]
    for x in range(n):
        allowed=range(x+1,n)
        choices.append([p for d in range(len(allowed)+1) for p in permutations(allowed,d)])
    total=checks=unique=records=duplicates=0
    for adj in product(*choices):
        p=CoverPlan(n,[(x,y) for x,row in enumerate(adj) for y in row])
        size=structural(p)
        total+=1
        checks+=p.count
        records+=p.reduced
        duplicates+=int(p.reduced>size)
        unique+=size
    return dict(n=n,ordered_inputs=total,checks=checks,records=records,
                distinct_records=unique,inputs_with_duplicate_records=duplicates,
                mismatches=0)


def matched(g):
    initial={key:value for key,value in g.dfs.items() if key[0]<2}
    split={key:[(p,q) for p,q in pairs if p[0]!=q[0]] for key,pairs in g.dfs.items()}
    choices=[(p,q) for row in initial.values() for p,q in row]
    lifted=Counter()
    lengths=Counter()
    for p,q in choices:
        size=common_prefix(p,q)
        lengths[size]+=1
        lifted[p[size:],q[size:]]+=1
    assert lifted==Counter(z for row in split.values() for z in row)
    a,b=(list(map(len,enumerate_votes(g,s))) for s in (initial,split))
    assert a==b
    return dict(checks=len(choices),eligible_terms=sum(a),participating_edges=sum(v>0 for v in a),
                counts_per_edge=a,prefix_lengths=dict(sorted(lengths.items())))


def numeric():
    rows=[]
    for name in ['lags','holes','fan','reverse']:
        for n in [16,32,64]:
            for change in [False,True]:
                p=CoverPlan(n,case(name,n),change)
                core=structural(p)
                ref=oracle(p)
                direct=PathPlan(p,ref)
                rng=np.random.default_rng(34+n)
                # Arbitrary real, signed edge labels avoid relying on stochasticity.
                z=torch.tensor(rng.normal(size=(2,p.E,4,4))/3,
                               dtype=torch.float64,requires_grad=True)
                weights=torch.tensor(rng.integers(0,5,(2,n)),dtype=torch.float64)
                loss=direct(z,weights)
                grad=torch.autograd.grad(loss,z)[0]
                val=evaluate(p,z,weights)
                dv=torch.autograd.grad(val,z)[0]
                prob=np.concatenate([z.detach().numpy(),np.zeros((2,p.E,4,1))],axis=-1)
                truth,cnt=votes(prob,p,ref)
                est=branch_votes(p,z).numpy()
                assert np.array_equal(cnt,p.ballots)
                row=dict(graph=name,n=n,reordered=int(change),roots=len(p.roots),
                    checks=p.count,reduced=p.reduced,distinct=core,
                    loss_error=abs(float(val.detach())-float(loss.detach())),
                    grad_error=float((grad-dv).abs().max()),
                    vote_error=float(np.abs(truth[...,:-1]-est).max()))
                assert max(row[k] for k in ('loss_error','grad_error','vote_error'))<1.e-11
                rows.append(row)
    return rows


def scaling():
    rows=[]
    for n in [16,64,256,1024,4096,16384]:
        for name in ['lags','fan','holes','reverse','chain']:
            if n>256 and name in ['holes','reverse']:
                continue
            edges=case(name,n)
            p=CoverPlan(n,edges)
            if name=='lags':
                assert p.count==n*n-10*n+26 and p.reduced==4*n-24
            if name=='fan':
                assert p.count==(n-2)*(n-1)//2 and p.reduced==n-2
            rows.append(dict(graph=name,n=n,edges=p.E,roots=len(p.roots),
                full_checks=p.count,comparisons=p.reduced,branch_products=p.moves,
                gram_products=2*sum(len(t.order)-1 for t in p.trees),
                weighted_defect_products=p.reduced))
    return rows


def main(root):
    torch.set_num_threads(1)
    out=root/'tables'
    out.mkdir(parents=True,exist_ok=True)
    data=dict(exhaustive=small(),temporal=matched(FrameGraph()))
    print(data,flush=True)
    (out/'cover_audit.json').write_text(json.dumps(data,indent=2)+'\n')
    rows=numeric()
    print('Largest numeric error',max(v for row in rows for k,v in row.items() if k.endswith('_error')),flush=True)
    writecsv(out/'cover_numeric.csv',rows)
    writecsv(out/'cover_scale.csv',scaling())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('results'))
    main(ap.parse_args().root)
