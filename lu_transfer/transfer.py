"""Postprocess Lu et al. association probabilities without changing the tracker."""
import argparse
import time
import numpy as np
import torch
from basis import split_only
from commtrack.graphs import FrameGraph
from votes import block_votes, enumerate_votes, combine
from lu_transfer.encode import ROOT, SCENES, DETECTORS, get_video, window_scores
from lu_transfer.replay import replay

GRAPHS = {'235':(2,3,5),'1235':(1,2,3,5)}
DEFAULT = ['base','split235','split235_fixed','split1235','split1235_fixed']


def votes_for(base, counts, family, graph, step=1):
    if family in ('bridge','local','revbridge','revlocal'):
        from lu_transfer.bridge import bridge_votes
        return bridge_votes(base,counts,family)
    g = FrameGraph(frames=16, gaps=GRAPHS[graph])
    checks = {'split':split_only(g),'triangle':g.triangles,'dfs':g.dfs}[family]
    triples = enumerate_votes(g,checks)
    if family=='split' and graph=='235':
        assert sum(map(len,checks.values()))==40
    T,M = len(counts)-1, max(counts)
    # Storage [later frame, lag, direction, origin box, destination box].
    shape = (T+1,1+step*int(g.gaps.max()),2)
    contributions = np.zeros(shape+(M,M),np.float32)
    occurrences = np.zeros(shape,np.int32)
    starts = []
    for first in range(1,step+1):
        last = T-(T-first)%step-15*step
        starts.extend(sorted(set([*range(first,last+1,8*step),last])))
    for direction in (0,1):
        for lo in range(0,len(starts),12):
            windows = np.array(starts[lo:lo+12])
            local_M = max(max(counts[s:s+16*step:step]) for s in windows)
            if not local_M:
                continue
            inp = np.zeros((len(windows),g.E,local_M,local_M),np.float32)
            for b,s in enumerate(windows):
                for e,(u,v) in enumerate(g.edges):
                    t = s+step*(v if direction==0 else 15-u)
                    k = step*(v-u)
                    l,r = counts[t-k], counts[t]
                    if l and r:
                        if direction==0:
                            inp[b,e,:l,:r] = base[t][1][-1-k,:l,1:r+1]
                        else:
                            inp[b,e,:r,:l] = base[t][2][:r,-1-k,1:l+1]
            out = block_votes(inp,triples)
            for b,s in enumerate(windows):
                for e,(u,v) in enumerate(g.edges):
                    if not triples[e]:
                        continue
                    t = s+step*(v if direction==0 else 15-u)
                    key = (t,step*(v-u),direction)
                    contributions[key][:local_M,:local_M] += out[b,e]
                    occurrences[key] += 1
    contributions /= np.maximum(1,occurrences)[...,None,None]
    return contributions


def update_rows(p, votes, fixed, beta):
    # The release stores "no match" in column zero. Never multiply through null.
    if fixed in ('absorbing','mass','identity'):
        v = np.zeros_like(p)
        v[:,1:] = votes
        v[:,0] = 1-votes.sum(1)
        assert v[:,0].min() > -1e-5
        v[:,0] = np.maximum(v[:,0],0)
        full = (p+beta*v)/(1+beta)
        if fixed=='absorbing':
            return full
        # The conditional distribution and the total match probability can
        # be ablated independently. If mass is exactly zero use the original.
        weights, source = (p,full) if fixed=='mass' else (full,p)
        m = weights[:,1:].sum(1,keepdims=True)
        z = source.copy()
        z[:,1:] = np.divide(weights[:,1:],m,out=np.zeros_like(weights[:,1:]),where=m>0)*source[:,1:].sum(1,keepdims=True)
        z[m[:,0]==0] = p[m[:,0]==0]
        return z
    if not fixed:
        v = np.zeros_like(p)
        v[:,1:] = votes
        return combine(p,v,beta)
    z = p.copy()
    mass = p[:,1:].sum(1,keepdims=True)
    z[:,1:] = (p[:,1:]+beta*votes*mass)/(1+beta*votes.sum(1,keepdims=True))
    return z


class Adjusted:
    def __init__(self, base, counts, votes, fixed=False, beta=2.):
        self.base,self.counts,self.votes,self.fixed,self.beta = base,counts,votes,fixed,beta

    def __getitem__(self,t):
        data = self.base[t]
        if data is None:
            return None
        idx, fw_orig, bw_orig, n = data
        fw,bw = fw_orig.copy(),bw_orig.copy()
        for k in range(1,min(self.votes.shape[1],t)):
            l = self.counts[t-k]
            if n and l:
                for p,v in [(fw[-1-k,:l,:], self.votes[t,k,0,:l,:n]),
                            (bw[:,-1-k,:l+1], self.votes[t,k,1,:n,:l])]:
                    if v.any():
                        p[:] = update_rows(p,v,self.fixed,self.beta)
        return idx,fw,bw,n


@torch.inference_mode()
def run(scene,detector,methods,redo=False):
    name = f'MOT17-{scene}-{detector}'
    destinations = {m:ROOT/'pred'/m/f'{name}.txt' for m in methods}
    jobs = [m for m in methods if redo or not destinations[m].is_file()]
    if not jobs:
        return
    start = time.monotonic()
    path = ROOT/'cache'/f'{name}.npz'
    video = get_video(scene,detector)
    video.generate_auxiliary_datastructure()
    with np.load(path,allow_pickle=False) as data:
        proj, counts, offsets = (torch.from_numpy(data[key]) for key in ('proj','counts','offsets'))
    assert [0]+[len(video.get_frame(i)) for i in range(1,video.T+1)] == counts.tolist()
    base = {t:window_scores(proj,counts,offsets,t) for t in range(2,video.T+1)}
    counts = counts.tolist()
    current = None
    for method in jobs:
        if method=='base':
            scores = base
        else:
            prefix = method.split('_')[0]
            family = prefix.rstrip('0123456789')
            graph = prefix[len(family):]
            if current != prefix:
                step = round(video.metadata['fps']/7.5) if family.startswith('slow') else 1
                votes = votes_for(base,counts,family.removeprefix('slow'),graph,step)
                current = prefix
            mode = (method.partition('_')[2] or 'absorbing') if family.startswith('rev') else method.endswith('_fixed')
            scores = Adjusted(base,counts,votes,mode)
        out = destinations[method]
        tmp = out.with_suffix('.tmp')
        replay(video,scores,tmp,detector=detector)
        tmp.replace(out)
        print(name,method,round(time.monotonic()-start,2),'s cumulative',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scenes',nargs='+',default=SCENES)
    p.add_argument('--detectors',nargs='+',default=DETECTORS)
    p.add_argument('--methods',nargs='+',default=DEFAULT)
    p.add_argument('--part',type=int,default=0)
    p.add_argument('--parts',type=int,default=1)
    p.add_argument('--redo',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    jobs = [(s,d) for d in args.detectors for s in args.scenes]
    for s,d in jobs[args.part::args.parts]:
        run(s,d,args.methods,args.redo)
