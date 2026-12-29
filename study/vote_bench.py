"""Equivalent offline DFS votes versus controls. Time excludes graph compilation and assignment."""
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
from commtrack.graphs import FrameGraph
from votes import block_votes,enumerate_votes
from cycle_controls import walk_votes,forest_walks
from fast_votes import CompiledTreeVotes,FactoredTreeVotes,direct_products
from lag_plan import LagPlan
from verification import writecsv

def bench(n,b,k,repeats=9):
    rng=np.random.default_rng(405+n+k)
    g=FrameGraph(n)
    logit=rng.normal(size=(b,g.E,k,k+1))+np.eye(k,k+1)[None,None]*4.
    p=np.exp(logit).astype('float32')
    p/=p.sum(-1,keepdims=True)
    def base(terms):
        out=np.zeros_like(p)
        out[...,:-1]=block_votes(p[...,:-1],terms)
        return out
    direct=enumerate_votes(g,g.dfs)
    mc=g.random_pairs(rng)
    mc_terms=enumerate_votes(g,mc)
    forest,r=forest_walks(g)
    original=CompiledTreeVotes(g,g.dfs)
    factored=FactoredTreeVotes(g,g.dfs)
    lag=LagPlan(n)
    info={}
    expect=base(direct)
    fast=lag.votes(p,info)
    np.testing.assert_array_equal(original.num,lag.num)
    tasks={'dfs':(lambda:base(direct),original.naive_products),
           'adjoint':(lambda:original(p),original.mults),
           'gram':(lambda:factored(p),factored.mults),
           'lag':(lambda:lag.votes(p),info['products']),
           'mc':(lambda:base(mc_terms),direct_products(g,mc)),
           'forest':(lambda:walk_votes(p,forest),sum(len(w)-1 for r in forest for w in r))}
    err={}
    for name,(fun,_) in tasks.items():
        z=fun()
        err[name]=None
        if name not in ('mc','forest'):
            err[name]=float(np.abs(z-expect).max())
            np.testing.assert_allclose(z,expect,atol=3.e-6,rtol=3.e-5)
        fun()
    records=[]
    for i in range(repeats):
        for name in rng.permutation(list(tasks)):
            fn,count=tasks[name]
            t=perf_counter()
            fn()
            ms=1000*(perf_counter()-t)/b
            records.append(dict(frames=n,batch=b,k=k,method=name,rep=i,ms_per_clip=ms,
                                products=count,max_error=err[name]))
    print(n,b,k,{name:round(float(np.median([r['ms_per_clip'] for r in records if r['method']==name])),3)
                  for name in tasks},flush=True)
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--repeats',type=int,default=9)
    args=p.parse_args()
    rows=[]
    for n,b,k in [(16,4,12),(16,1,32),(16,1,96),(24,4,12),(32,4,12),(48,4,12),(64,4,12)]:
        rows.extend(bench(n,b,k,args.repeats))
        writecsv(args.root/'vote_timing.csv',rows)
