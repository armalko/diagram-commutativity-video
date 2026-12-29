"""Extract reusable frozen Lu et al. projections from released MOT17 data."""
import argparse
import configparser
from contextlib import chdir
import time
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
import torch
import skimage.io
from src.utils import eval_tools, data_tools
from src.utils.utils import Video, filter_small_bbox
from src.utils.data_augmentation import crop_and_resize_image

ROOT = Path('.work/lu')
EXPERIMENT = ROOT/'release/log/mot17/public/all/mot/1'
SCENES = ['09','04','02','13','10','11','05']
DETECTORS = ['FRCNN','SDP','DPM']


def load_network():
    exp = eval_tools.ExpRun(str(EXPERIMENT))
    ckpt = exp.select('01-08.acc', 'ckpt_path', patience=0.3)
    config_file = (EXPERIMENT/'args.json').resolve()
    with chdir(ROOT/'path-consistency'):
        _, cfg = eval_tools.load_cfg_json(str(config_file), update_from=eval_tools.get_cfg_defaults())
    # Only for the fixed lag matrix constructed by the original model.
    with patch.object(torch.Tensor, 'cuda', lambda t: t):
        net = eval_tools.Model(cfg)
    net.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True),strict=True)
    net.eval()
    assert cfg.TNET.calayers==0 and cfg.CNET.skq and not cfg.CNET.normalize
    assert cfg.model.step_size==1 and cfg.model.clip_len==48 and cfg.model.null_offset
    assert cfg.model.mask_inp is None and cfg.model.include_confi
    assert torch.equal(net.distM, (torch.arange(48)[:,None]-torch.arange(48)).abs())
    return net, ckpt


def get_video(scene, det):
    name = f'MOT17-{scene}-{det}'
    video = Video(name, str(ROOT/'tracktor_det'/f'{name}.txt'))
    conf = configparser.ConfigParser()
    with ZipFile(ROOT.parent/'MOT17Labels.zip') as z:
        conf.read_string(z.read(f'train/{name}/seqinfo.ini').decode('utf-8-sig'))
    seq = conf['Sequence']
    video.metadata = dict(fps=int(seq['frameRate']), height=int(seq['imHeight']),
                          width=int(seq['imWidth']), number_of_frames=int(seq['seqLength']))
    video = filter_small_bbox(video, crop_size=64)
    video._generate_bbox_id()
    return video


class Patches:
    def __init__(self, video):
        self.video = video
        self.frames = ROOT/'frames'/video.vname.rsplit('-',1)[0]

    def get_images(self, vname, i, bbox_ids):
        dets = self.video.get_frame(i)
        image = skimage.io.imread(self.frames/f'{i:06d}.jpg')
        assert [d['bbox_id'] for d in dets] == bbox_ids
        return np.stack([crop_and_resize_image(image,d,scale=1,CROP_SIZE=64) for d in dets]).transpose(0,3,1,2)


def features(net, boxes, images, counts):
    # In the released checkpoint there is no cross-frame attention. Each real
    # projection depends only on boxes within one frame. No padding is scored.
    B,T,N = boxes.shape[:3]
    valid = torch.arange(N)[None,None,:] < counts[...,None]
    x = torch.zeros((B,T,N,net.cfg.INET.hdim))
    visual = images[valid]
    x[valid] = torch.cat([net.inet(chunk).flatten(1) for chunk in visual.split(128)])
    x = torch.cat((net.null_object_feature.expand(B,T,1,-1),torch.cat((x,boxes),dim=-1)),dim=2)
    x = net.channel_map(x.flatten(0,1))
    mask = torch.arange(N+1)[None,:] > counts.reshape(-1,1)
    for layer in net.salayers:
        x = layer(x,x,x,key_padding_mask=mask)
    return net.cnet.k_proj(x)


def window_scores(proj, counts, offsets, t):
    """Both directions, current against the last 48 frames. Slot 0 is null."""
    idx = np.arange(t-47,t+1)
    loc = np.maximum(idx,0)
    n = int(counts[t])
    m = int(counts[loc].max())
    if m == 0:
        return None
    x = proj[loc,:m+1]
    y = proj[t,:n+1]
    logits = x.flatten(0,1) @ y.T
    logits = logits.reshape(48,m+1,n+1)
    fw = logits[:,1:,:].clone()
    bw = logits[:,:,1:].permute(2,0,1).contiguous().clone()
    fw[:,:,0] += offsets.flip(0)[:,None]
    bw[:,:,0] += offsets.flip(0)[None,:]
    bw.masked_fill_((torch.arange(m+1)[None,:] > counts[loc,None])[None],-torch.inf)
    return idx, fw.softmax(-1).numpy(), bw.softmax(-1).numpy(), n


@torch.inference_mode()
def encode(net, video, ckpt):
    start = time.monotonic()
    video_name = video.vname
    path = ROOT/'cache'/f'{video_name}.npz'
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = torch.tensor([0]+[len(video.get_frame(i)) for i in range(1,video.T+1)])
    proj = torch.zeros(video.T+1, int(counts.max())+1, net.cfg.CNET.hdim)
    offsets = net.null_offset.cumsum(0)
    dataset = Patches(video)
    error = None
    for lo in range(1,video.T+1,48):
        indices = np.arange(lo,min(video.T+1,lo+48))
        batch = data_tools.get_input_batch(dataset,[[video,indices]],include_confi=True)
        if batch is None:
            continue
        boxes, images, nums, _ = batch
        x = features(net, boxes, images, nums)
        proj[indices,:x.shape[1]] = x
        if error is None and len(indices)==48 and nums[0,-1]>0:
            ref = net(boxes,images,nums)[0]
            n = int(nums[0,-1])
            _, fw, bw, _ = window_scores(proj,counts,offsets,int(indices[-1]))
            errors = [np.max(abs(ref[-1,:n].numpy()-bw))]
            for i,k in enumerate(nums[0]):
                if k:
                    errors.append(np.max(abs(ref[i,:k,-1,:n+1].numpy()-fw[i,:k])))
            error = float(max(errors))
            if error > 0.0001:
                raise ValueError((video_name,error))
            print(video_name, 'max |p - original forward|',error,flush=True)
            del ref
    assert error is not None
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp,proj=proj.numpy(),counts=counts.numpy(),offsets=offsets.numpy(),error=error,ckpt=str(ckpt))
    tmp.replace(path)
    print(video_name,video.T, int(counts.sum()),'boxes in',round(time.monotonic()-start,2),'s',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scenes',nargs='+',default=SCENES)
    p.add_argument('--detectors',nargs='+',default=DETECTORS)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--part',type=int,default=0)
    p.add_argument('--parts',type=int,default=1)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    net, ckpt = load_network()
    print('Loaded',ckpt,flush=True)
    jobs = [(s,d) for d in args.detectors for s in args.scenes]
    for s,d in jobs[args.part::args.parts]:
        encode(net,get_video(s,d),ckpt)
