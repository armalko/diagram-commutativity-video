"""The training step shared by all experimental arms."""
import time
import hashlib
import numpy as np
import torch
from .model import PairGNN, kernels, supervision
from .paths import PathPlan, MomentPlan, ids
from .scenes import truth,label_mask


def sync(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith('cuda'):
        torch.cuda.synchronize()


def weights_id(network):
    h=hashlib.sha256()
    for v in network.state_dict().values():
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


class Dataset:
    def __init__(self, scenes, graph, device='cpu', fraction=1., labseed=7127):
        self.g=graph
        self.device=device
        self.x=torch.as_tensor(scenes.features,device=device)
        self.valid=torch.as_tensor(scenes.valid,device=device)
        self.n_src=self.valid.float().sum(-1)
        self.src=ids(graph.src,device)
        self.dst=ids(graph.dst,device)
        self.gap=torch.tensor(graph.gaps,dtype=torch.float32,device=device)[None,:,None,None,None]
        self.y=ids(truth(scenes.identity,graph.edges).astype('int64'),device)
        self.mask=torch.as_tensor(label_mask(len(scenes),graph.E,fraction,labseed),device=device)

    def forward(self,network,index):
        x=self.x.index_select(0,index)
        valid=self.valid.index_select(0,index)
        return network(x,valid,self.src,self.dst,self.gap)

    def __len__(self):
        return self.x.shape[0]


def make_batches(n,batch,steps,seed,device):
    rng=np.random.default_rng(29113+seed)
    seq=np.concatenate([rng.permutation(n) for _ in range((steps*batch+n-1)//n)])
    return ids(seq[:steps*batch].reshape(steps,batch),device)


def build_plan(method,g,device):
    if method in ('ce','mc','local'):
        return None
    if method=='exact':
        return MomentPlan(g,device)
    if method=='all':
        return MomentPlan(g,device,'all')
    if method in ('dfs','triangle','reverse','root'):
        if method=='reverse':
            from .graphs import FrameGraph
            gr=FrameGraph(g.n,adj=g.adj,reverse=True)
            checks=gr.dfs
        elif method=='root':
            checks={p:checks for p,checks in g.dfs.items() if p[0]==0}
        else:
            checks=g.dfs if method=='dfs' else g.triangles
        return PathPlan(g,checks,device)
    raise KeyError(method)


class OptimizerRun:
    def __init__(self, data, method, seed, lam, batch, steps, width=24, lr=0.003):
        self.data=data
        self.device=data.device
        self.method=method
        self.lam=lam
        self.seed=seed
        self.mc_rng=np.random.default_rng(300000+seed)
        torch.manual_seed(seed)
        self.net=PairGNN(width,local=method=='local')
        self.init_hash=weights_id(self.net)
        self.net.to(self.device)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=1.e-4)
        self.order=make_batches(len(data),batch,steps,seed,self.device)
        self.plan=build_plan(method,data.g,self.device)
        self.mc_seconds=0.
        self.plans=None
        self.ncomp=0
        self.nmult=0
        self.iter=0

    def presample(self):
        # Cost kept separate from runtime to avoid a CPU/GPU synchronisation
        # artefact for MC. One new independent set of pairs per update.
        if self.method=='mc':
            self.plans=[PathPlan(self.data.g,self.data.g.random_pairs(self.mc_rng),self.device)
                        for _ in range(len(self.order))]

    def step(self):
        d=self.data
        self.net.train()
        ix=self.order[self.iter]
        plan=self.plan
        if self.plans is not None:
            plan=self.plans[self.iter]
        elif self.method=='mc':
            t=time.perf_counter()
            plan=PathPlan(d.g,d.g.random_pairs(self.mc_rng),self.device)
            self.mc_seconds+=time.perf_counter()-t
        self.opt.zero_grad(set_to_none=True)
        logits=d.forward(self.net,ix)
        ce=supervision(logits,d.y.index_select(0,ix),d.valid.index_select(0,ix).index_select(1,d.src),
                       d.mask.index_select(0,ix))
        if plan is not None:
            residual=plan(kernels(logits),d.n_src.index_select(0,ix))
            self.ncomp+=plan.count
            self.nmult+=plan.mults
        else:
            residual=ce.new_zeros(())
        loss=ce+self.lam*residual
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),5.)
        self.opt.step()
        self.iter+=1
        return torch.stack((ce.detach(),residual.detach(),loss.detach()))
