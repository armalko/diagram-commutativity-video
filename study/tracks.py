"""Greedy time-exclusive assembly and whole-trajectory identity scoring."""
import numpy as np
from scipy.sparse import coo_matrix,eye,hstack
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from mot17 import box_iou

def windows(frame_count,g,stride=8):
    """Select the centre-most window exactly once per eligible global edge."""
    if frame_count<g.n or (frame_count-g.n)%stride:
        raise ValueError('The time samples must fill the end windows')
    offsets=list(range(0,frame_count-g.n+1,stride))
    best={}
    for j,start in enumerate(offsets):
        for e,(u,v) in enumerate(g.edges):
            pair=(start+u,start+v)
            candidate=(abs(u+v-(g.n-1)),j,e)
            if pair not in best or candidate<best[pair]:
                best[pair]=candidate
    rows=[[] for _ in offsets]
    for _,w,e in best.values():
        rows[w].append(e)
    assert len(best)==sum(frame_count-int(d) for d in set(g.gaps))
    return offsets,[np.asarray(sorted(r),dtype=int) for r in rows]

def links(prob,assignment,frame_ids,offset,g,selected=None):
    """Accepted partial assignments converted to tracked detection indices."""
    k=assignment.shape[-1]
    if selected is None:
        selected=np.arange(g.E)
    sel,i=np.where(assignment[selected]!=k)
    e=selected[sel]
    j=assignment[e,i]
    a=frame_ids[offset+g.src[e],i]
    b=frame_ids[offset+g.dst[e],j]
    score=prob[e,i,j]
    assert np.all(a>=0) and np.all(b>=0)
    return a,b,score

def assemble(frames,a,b,score):
    """Maximum-score-first merging subject to no duplicate detection times."""
    n=len(frames)
    parent=list(range(n))
    masks=[1<<int(i) for i in frames]
    rank=[1]*n
    def find(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    rejected=cycles=0
    for i in np.argsort(-np.asarray(score),kind='stable').tolist():
        u,v=find(int(a[i])),find(int(b[i]))
        if u==v:
            cycles+=1
            continue
        if masks[u]&masks[v]:
            rejected+=1
            continue
        if rank[u]<rank[v]:
            u,v=v,u
        parent[v]=u
        masks[u]|=masks[v]
        rank[u]+=rank[v]
    labels=np.fromiter((find(i) for i in range(n)),dtype=np.int64,count=n)
    reps,ids=np.unique(labels,return_inverse=True)
    return ids,dict(tracks=len(reps),proposals=len(score),rejected=rejected,cycles=cycles)

def identity_hits(gt,det):
    """Maximum overlap summed over a one-to-one matching, including dummies."""
    if len(gt)==0:
        return 0
    _,i=np.unique(gt,return_inverse=True)
    _,j=np.unique(det,return_inverse=True)
    mat=coo_matrix((np.ones(len(i),'int32'),(i,j))).tocsr()
    # All matched/non-matched scores include the same offset one, since
    # the sparse solver treats an explicit zero as an absent edge.
    mat.data+=1
    costs=hstack([mat,eye(mat.shape[0],dtype='int32')],format='csr')
    u,v=min_weight_full_bipartite_matching(costs,maximize=True)
    return int(costs[u,v].sum())-len(u)

class Evidence:
    """All eligible reference/prediction overlaps, computed independently of IDs."""
    def __init__(self,det_boxes,valid,gt_boxes,gold):
        self.nframes=len(valid)
        self.det_id=np.full(valid.shape,-1,dtype=np.int64)
        self.det_id[valid]=np.arange(int(valid.sum()))
        self.frames=np.where(valid)[0]
        self.gt_count=(gold>=0).sum(1)
        self.start=np.r_[0,valid.sum(1).cumsum()]
        a=[]; b=[]
        for t in range(self.nframes):
            exists=gold[t]>=0
            d=valid[t]
            di,gi=np.where(box_iou(det_boxes[t,d],gt_boxes[t,exists])>=.5)
            a.append(self.det_id[t,d][di])
            b.append(gold[t,exists][gi])
        self.d=np.concatenate(a)
        self.g=np.concatenate(b)
        self.slice=np.r_[0,np.cumsum(list(map(len,a)))]
    def score(self,edges,first=0,end=None,save_tracks=False):
        end=self.nframes if end is None else end
        base,finish=self.start[first],self.start[end]
        u,v,w=edges
        ids,summary=assemble(self.frames[base:finish]-first,u-base,v-base,w)
        sl=slice(self.slice[first],self.slice[end])
        mapped=ids[self.d[sl]-base]
        positive=identity_hits(self.g[sl],mapped)
        truth=int(self.gt_count[first:end].sum())
        n=int(finish-base)
        assert 0<=positive<=min(n,truth)
        assert len(np.unique(ids*self.nframes+self.frames[base:finish]))==n
        counts=[positive,n,truth,summary['tracks'],summary['proposals'],summary['rejected']]
        return (counts,ids) if save_tracks else counts
