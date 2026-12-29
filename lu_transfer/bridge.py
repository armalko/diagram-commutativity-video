"""Exploratory split votes for links across an occlusion, with 4 frames of lookahead."""
import numpy as np
from commtrack.graphs import FrameGraph
from votes import enumerate_votes
from basis import split_only


def bridge_graph(family):
    g = FrameGraph(6,adj=[[1,3,4,5],[2,3,4,5],[3,4,5],[4],[5],[]])
    checks = {'bridge':split_only(g),'local':g.triangles}[family]
    terms = enumerate_votes(g,checks)[g.idx[2,3]]
    assert len(terms)==(8 if family=='bridge' else 2)
    assert all(len(q)==1 and g.idx[2,3] not in a+q+b for a,q,b in terms)
    return g,terms


def bridge_votes(base,counts,family):
    reverse = family.startswith('rev')
    g,terms = bridge_graph(family.removeprefix('rev'))
    T,M = len(counts)-1,max(counts)
    out = np.zeros((T+1,40,2,M,M),np.float32)
    # Dense on a single direction at a time. A[t,k] is either t-k -> t
    # or t -> t-k. Discard null and all padded rows/columns.
    counts = np.asarray(counts)
    for direction in (0,1):
        A = np.zeros((T+1,48,M,M),np.float32)
        for t in range(2,T+1):
            if base[t] is None or not counts[t]:
                continue
            idx,fw,bw,n = base[t]
            m = fw.shape[1]
            valid = np.arange(m)[None,:]<counts[np.maximum(0,idx),None]
            if not direction:
                A[t,:,:m,:n] = np.where(valid[:,:,None],fw[:,:,1:],0.)[::-1]
            else:
                A[t,:,:n,:m] = np.where(valid[None],bw[:,:,1:],0.).transpose(1,0,2)[::-1]
        # Only the two-frame transitions used inside each triple need reversing.
        if reverse:
            for t in range(3,T+1):
                m,n = counts[t-2],counts[t]
                if m and n:
                    if not direction:
                        A[t,2,:m,:n] = base[t][2][:n,-3,1:m+1].T
                    else:
                        A[t,2,:n,:m] = base[t][1][-3,:m,1:n+1].T
        for gap in range(5,40):
            for low in range(gap+5,T-3,128):
                t = np.arange(low,min(low+128,T-3))
                s = t-gap
                if direction:
                    times = (t+4,t+2,t,s,s-2,s-4)
                else:
                    times = (s-4,s-2,s,t,t+2,t+4)
                memo = {}
                def compose(path):
                    if path not in memo:
                        if len(path)==1:
                            u,v = g.edges[path[0]]
                            x,y = times[u],times[v]
                            memo[path] = A[np.maximum(x,y),abs(y-x)]
                        else:
                            memo[path] = compose(path[:-1]) @ compose(path[-1:])
                    return memo[path]
                votes = np.zeros((len(t),M,M),np.float32)
                for a,q,b in terms:
                    h = compose(q)
                    if a:
                        h = compose(a).swapaxes(-1,-2) @ h
                    if b:
                        h = h @ compose(b).swapaxes(-1,-2)
                    votes += h
                out[t,gap,direction] = votes/len(terms)
        del A
    return out
