"""MOT17 training-split geometry only. No pixels, test labels or identity features."""
from configparser import ConfigParser
import hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.optimize import linear_sum_assignment
from commtrack.scenes import Scenes,truth
from commtrack.graphs import FrameGraph
from partial import as_maps,compare,merge_verify

SOURCE='https://motchallenge.net/data/MOT17Labels.zip'
ARCHIVE=Path('.work/MOT17Labels.zip')
SHA256='0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9'
SEQS=('02','04','05','09','10','11','13')


def fetch():
    import urllib.request
    ARCHIVE.parent.mkdir(exist_ok=True,parents=True)
    if not ARCHIVE.exists():
        with urllib.request.urlopen(SOURCE,timeout=60) as f:
            data=f.read(30_000_001)
        if hashlib.sha256(data).hexdigest()!=SHA256:
            raise ValueError('Archive has changed. Review before use.')
        ARCHIVE.write_bytes(data)
    verify_archive()


def verify_archive():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()!=SHA256:
        raise ValueError("Unexpected archive checksum")


def box_iou(a,b):
    """Vectorised IoU of [x, y, w, h] arrays with broadcast prefix dimensions."""
    a=a[..., :,None,:]
    b=b[..., None,:,:]
    hi=np.minimum(a[...,:2]+a[...,2:],b[...,:2]+b[...,2:])
    lo=np.maximum(a[...,:2],b[...,:2])
    inter=np.maximum(hi-lo,0).prod(-1)
    return inter/(a[...,2:].prod(-1)+b[...,2:].prod(-1)-inter+1e-9)


def associate(boxes,gt):
    """Match detections to evaluated pedestrians. Never run inside the model."""
    q=box_iou(boxes,gt[:,2:6])
    # First maximise cardinality of matches above the threshold, then IoU.
    gain=np.where(q>=.50,1.0+q/(1+min(q.shape)),0.)
    i,j=linear_sum_assignment(gain,maximize=True)
    labels=np.full(len(boxes),-1,dtype=np.int32)
    ok=gain[i,j]>0
    labels[i[ok]]=gt[j[ok],1].astype(int)
    return labels


def read_sequence(seq,kind='det',frames=16,seed=4401):
    assert kind in ('det','gt')
    return read_numeric(ARCHIVE,f'train/MOT17-{seq}-FRCNN/',seq,kind,frames,seed,.50)


def read_numeric(archive,base,seq,kind,frames,seed,min_confidence):
    """Shared geometry-only parser. Inputs are already checked archives."""
    cfg=ConfigParser()
    with ZipFile(archive) as z:
        cfg.read_string(z.read(base+'seqinfo.ini').decode())
        info=cfg['Sequence']
        gt=np.loadtxt(z.open(base+'gt/gt.txt'),delimiter=',')
        gt=gt[(gt[:,6]==1)&(gt[:,7]==1)]
        det=np.loadtxt(z.open(base+'det/det.txt'),delimiter=',')
        det=det[det[:,6]>=min_confidence]
    W,H=int(info['imWidth']),int(info['imHeight'])
    stride=round(int(info['frameRate'])/7.5)
    index=np.arange(1,int(info['seqLength'])+1,stride)
    count=len(index)//frames
    rng=np.random.default_rng(seed+int(seq))
    all_frames=[]
    for fi in index[:count*frames]:
        gold=gt[gt[:,0]==fi]
        if kind=='gt':
            boxes=gold[:,2:6]
            conf=np.ones(len(boxes))
            ids=gold[:,1].astype('int32')
        else:
            de=det[det[:,0]==fi]
            boxes=de[:,2:6]
            conf=de[:,6]
            ids=associate(boxes,gold)
        # A distinct singleton ID for each unassigned detection. These
        # detections remain inputs and are never credited as correct links.
        unmapped=ids<0
        ids[unmapped]=100000+int(fi)*1000+np.arange(unmapped.sum())
        perm=rng.permutation(len(ids))
        all_frames.append((boxes[perm],ids[perm],conf[perm],unmapped[perm]))
    k=max(len(f[1]) for f in all_frames)
    shape=(count,frames,k)
    identity=np.full(shape,-1,dtype=np.int32)
    raw=np.zeros((*shape,4),dtype=np.float32)
    feat=np.zeros((*shape,6),dtype=np.float32)
    for idx,(box,labels,conf,_) in enumerate(all_frames):
        c,t=divmod(idx,frames)
        n=len(box)
        identity[c,t,:n]=labels
        raw[c,t,:n]=box
        cx,cy=(box[:,:2]+box[:,2:]/2).T
        w,h=box[:,2:].T
        feat[c,t,:n]=np.stack((5*cx/W,5*cy/H,np.log(w/W),np.log(h/H),np.log(w/h),conf),axis=-1)
    return dict(seq=seq,kind=kind,stride=stride,clips=count,k=k,frames=frames,raw=raw,
                identity=identity,features=feat,unassigned=sum(int(a[-1].sum()) for a in all_frames))


def dataset(records,pad=None):
    k=max(r['k'] for r in records) if pad is None else pad
    def stack(field,value):
        chunks=[]
        for r in records:
            a=r[field]
            p=[(0,0)]*a.ndim
            p[2]=(0,k-r['k'])
            chunks.append(np.pad(a,p,constant_values=value))
        return np.concatenate(chunks,axis=0)
    # Synthetic-specific metadata is deliberately absent.
    return Scenes(stack('features',0.),stack('identity',-1),None,None,None),stack('raw',0.)


def report(root=Path('results')):
    root.mkdir(exist_ok=True,parents=True)
    import json
    verify_archive()
    g=FrameGraph()
    count=sum(map(len,g.dfs.values()))
    report=[]
    for kind in ('gt','det'):
        for seq in SEQS:
            r=read_sequence(seq,kind)
            x,_=dataset([r])
            m=as_maps(truth(x.identity,g.edges))
            strict,masked=compare(g,m,g.dfs)
            ok=merge_verify(g,m)
            row={k:v for k,v in r.items() if not isinstance(v,np.ndarray)}
            row.update(boxes=int(x.valid.sum()),checks=len(x)*count,
                       strict_failures=int(strict.sum()),strict_clips=int((strict>0).sum()),
                       masked_failures=int(masked.sum()),incompatible_clips=int((~ok).sum()))
            report.append(row)
            print(kind,seq,len(x),row['boxes'],row['unassigned'],row['strict_failures'],row['incompatible_clips'])
    (root/'mot_ground_truth.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--root',type=Path,default=Path('results'))
    opt=p.parse_args()
    if opt.fetch:
        fetch()
    report(opt.root)
