"""Trace the decision to continue track 34 at frame 722 of MOT17-11-DPM."""
import json
from pathlib import Path
import numpy as np
import torch
from lu_transfer.replay import make_tracker
from lu_transfer.transfer import ROOT, get_video, window_scores, Adjusted, votes_for

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    video = get_video('11','DPM')
    video.generate_auxiliary_datastructure()
    with np.load(ROOT/'cache'/f'{video.vname}.npz',allow_pickle=False) as data:
        proj, counts, offsets = (torch.from_numpy(data[key]) for key in ('proj','counts','offsets'))
    base = {t:window_scores(proj,counts,offsets,t) for t in range(2,video.T+1)}
    counts = counts.tolist()
    result = {}
    for method in ('base','revlocal','revbridge'):
        scores = base if method=='base' else Adjusted(base,counts,votes_for(base,counts,method,''),'absorbing')
        tracker = make_tracker(video,'DPM')
        tracked = tracker.track_video(scores)
        rows, appearance, scaling, motion, _ = tracker.match_history[722]
        index = [i for i,b in enumerate(sorted(rows)) if abs(rows[b]['left']-1282.7518310546875)<1e-4][0]
        tid = next(d['track_id'] for d in tracked.get_frame(687) if abs(d['left']-1483.578857421875)<1e-4)
        new = next(d['track_id'] for d in tracked.get_frame(722) if abs(d['left']-1282.7518310546875)<1e-4)
        assert not any(d['track_id']==tid for f in range(688,722) for d in tracked.get_frame(f))
        result[method] = dict(before=int(tid),after=int(new),threshold=tracker.null_threshold,
                              appearance=float(appearance[tid][index]/scaling[tid]),
                              motion=float(motion[tid][index]) if tid in motion else 0.)
        print(method,result[method])
    Path('lu_transfer/trace.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()
