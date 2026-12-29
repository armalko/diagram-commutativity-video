"""Independent combinatorial, numerical and asymptotic checks for FRONTIER.md."""
from collections import Counter,defaultdict
from itertools import permutations,product
from pathlib import Path
import argparse
import random
import numpy as np
import torch
from check_graphs import checks, temporal_dag
from commtrack.paths import PathPlan
from commtrack.model import kernels
from frontier import FrontierPlan
from head_plan import HeadPlan
from pair_frontier import PairPlan
import frontier_loss
import head_loss
import pair_loss
from pair_qr import evaluate_qr
from run import csvout,savejson
from votes import votes

def oracle(n,edges):
    adj=[[] for _ in range(n)]
    for u,v in edges:
        adj[u].append(v)
    ids={edge:i for i,edge in enumerate(edges)}
    block=defaultdict(list)
    for u in range(n):
        for p,q in checks(adj,u):
            block[u,p[-1][1]].append(tuple(tuple(ids[e] for e in x) for x in (p,q)))
    return block

def exhaustive(n=5):
    choices=[]
    for u in range(n):
        allowed=range(u+1,n)
        choices.append([p for l in range(len(allowed)+1) for p in permutations(allowed,l)])
    total=nontrivial=constraints=0
    for adj in product(*choices):
        edges=[(u,v) for u,nb in enumerate(adj) for v in nb]
        direct=Counter(pair for block in oracle(n,edges).values() for pair in block)
        for kind in [FrontierPlan,HeadPlan,PairPlan]:
            plan=kind(n,edges)
            assert plan.count==sum(direct.values())
            assert Counter(plan.expand())==direct,(kind.__name__,edges)
        total+=1
        nontrivial+=bool(direct)
        constraints+=sum(direct.values())
    return dict(vertices=n,ordered_inputs=total,nonempty=nontrivial,
                checks_with_multiplicity=constraints,mismatches=0)

def case(name,n,seed=74):
    if name=='fan':
        return [(s,t) for s in range(n-1) for t in sorted({s+1,n-1})]
    if name=='chain':
        return [(s,s+1) for s in range(n-1)]
    edges=[]
    r=random.Random(seed)
    for u,vs in enumerate(temporal_dag(n,(2,3,5))):
        if name=='holes':
            vs=[v for v in vs if r.random()>=.20]
            r.shuffle(vs)
        elif name=='reverse':
            vs=vs[::-1]
        elif name!='lags':
            raise KeyError(name)
        edges.extend((u,v) for v in vs)
    return edges

def scale(out):
    rows=[]
    for n in [16,32,64,128,256,512,1024]:
        for name in ['lags','holes','fan','reverse']:
            edges=case(name,n)
            p=PairPlan(n,edges)
            h=HeadPlan(n,edges)
            b=p.width
            assert h.count==p.count and b==h.width
            if name=='fan':
                assert p.count==(n-1)*(n-2)//2 and b==2
            if name=='lags':
                assert p.count==n*n-10*n+26
            if n<=32:
                direct=Counter(pair for block in oracle(n,edges).values() for pair in block)
                assert Counter(p.expand())==Counter(h.expand())==direct
            # The two distinct winners have nested earlier sets. Same-head
            # pairs must be a diagonal winner or include a losing candidate.
            bound=(b*2**(b-1)+2*b*b*2**(b-1)+2*b*(b-1)*3**(b-2))
            assert p.max_pairs<=bound
            rows.append(dict(graph=name,frames=n,edges=p.E,checks=p.count,width=b,
                             peak_lists=h.max_groups,list_updates=h.updates,
                             peak_pairs=p.max_pairs,pair_transitions=p.moves,
                             state_bound=int(bound)))
    csvout(out/'frontier_scale.csv',rows)

def numeric(out):
    rows=[]
    for name in ['lags','holes','fan','reverse']:
        for n in [16,32,64]:
            edges=case(name,n)
            guide=PairPlan(n,edges)
            ref=oracle(n,edges)
            plan=PathPlan(guide,ref)
            assert plan.count==guide.count
            seed=n+107
            rng=np.random.default_rng(seed)
            mask=rng.uniform(size=(2,n,6))>.15
            mask[0,5]=False
            values=rng.normal(size=(2,len(edges),6,7))
            values+=np.eye(6,7)[None,None]*4.
            for e,(u,v) in enumerate(edges):
                values[:,e,:,:-1][~(mask[:,u,:,None]&mask[:,v,None,:])]=-1.e4
            z=torch.tensor(values,dtype=torch.float64,requires_grad=True)
            source=torch.tensor(mask.sum(-1),dtype=torch.float64)
            target=plan(kernels(z),source)
            dz=torch.autograd.grad(target,z)[0]
            prob=z.detach().softmax(-1)
            expected,c=votes(prob.numpy(),guide,ref)
            qr=evaluate_qr(guide,kernels(z).detach().numpy(),source.numpy())
            assert abs(qr-float(target.detach()))<1.e-11
            methods=[(guide,pair_loss),(HeadPlan(n,edges),head_loss)]
            # The candidate-slot sweep is intended for bounded edge cuts.
            if name!='fan' or n<=16:
                methods.append((FrontierPlan(n,edges),frontier_loss))
            for planner,module in methods:
                value=module.evaluate(planner,kernels(z),source)
                derivative=torch.autograd.grad(value,z)[0]
                result,counts=module.branch_votes(planner,prob[...,:-1])
                np.testing.assert_array_equal(counts.numpy(),c)
                row=dict(graph=name,n=n,method=module.__name__,checks=plan.count,
                       loss_error=abs(float(value.detach()-target.detach())),
                       grad_error=float((dz-derivative).abs().max()),
                       vote_error=float(abs(result.numpy()-expected[...,:-1]).max()),
                       count_mismatches=int((counts.numpy()!=c).sum()),
                       pair_qr_error=abs(qr-float(target.detach())) if module is pair_loss else None)
                assert max(row[k] for k in ['loss_error','grad_error','vote_error'])<1.e-11
                rows.append(row)
    csvout(out/'frontier_numeric.csv',rows)
    print('Maximum float64 differences', {k:max(r[k] for r in rows)
                     for k in ['loss_error','grad_error','vote_error']},flush=True)

def cancellation(out):
    rows=[]
    for n in [3,32]:
        p=PairPlan(n,case('fan',n))
        pure=PathPlan(p,oracle(n,p.edges))
        for dtype in [torch.float32,torch.float64]:
            size=torch.ones((1,n),dtype=dtype)
            for exponent in [2,3,4,5,6,7,8,9,10,12]:
                eps=10.**(-exponent)
                k=torch.eye(2,dtype=dtype).repeat(1,p.E,1,1)
                for idx,(u,v) in enumerate(p.edges):
                    if v-u>1:
                        k[0,idx,0]=torch.tensor([1-eps,eps],dtype=dtype)
                rows.append(dict(n=n,dtype=str(dtype),epsilon=eps,direct=float(pure(k,size)),
                                 gram=float(pair_loss.evaluate(p,k,size)),
                                 qr=evaluate_qr(p,k.numpy(),size.numpy())))
    csvout(out/'frontier_cancellation.csv',rows)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--root',type=Path,default=Path('results'))
    args=a.parse_args()
    torch.set_num_threads(2)
    out=args.root/'tables'
    out.mkdir(exist_ok=True,parents=True)
    e=exhaustive()
    print(e,flush=True)
    savejson(out/'frontier_exhaustive.json',e)
    scale(out)
    numeric(out)
    cancellation(out)
