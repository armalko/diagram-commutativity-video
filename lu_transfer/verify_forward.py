"""Run Lu's original dense 48-frame forward pass to check MOT17-09-FRCNN."""
import csv
import numpy as np
import torch

from .encode import Patches, ROOT, data_tools, eval_tools, get_video, load_network
from .replay import make_tracker


class CachedImages(Patches):
    def __init__(self, video):
        super().__init__(video)
        self.cache = {}

    def get_images(self, vname, i, bbox_ids):
        if i not in self.cache:
            self.cache[i] = super().get_images(vname, i, bbox_ids)
        return self.cache[i]


def ids_by_box(lines):
    return {tuple(map(float, r[2:6])): int(r[1]) for r in csv.reader(lines) if int(r[0]) == 157}


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    net, ckpt = load_network()
    video = get_video("09", "FRCNN")
    video.T = 170
    dataset = CachedImages(video)
    print("Full forward", ckpt, flush=True)

    class Dense:
        def __getitem__(self, t):
            indices = (t - np.arange(48))[::-1]
            data = data_tools.get_input_batch(dataset, [[video, indices]], include_confi=True)
            if data is None:
                return None
            boxes, images, counts, _ = data
            prob = net(boxes, images, counts)[0].numpy()
            if t % 25 == 0:
                print("frame", t, flush=True)
            return eval_tools._simplify_model_outputs({t: (indices, prob, counts[0, -1].item())})[t]

    tracker = make_tracker(video)
    tracked = tracker.track_video(Dense())
    raw = ids_by_box(tracked.to_mot().splitlines())
    print("Frame 157 raw ID by left coordinate", {b[0]: i for b, i in raw.items()})
    for folder in ("pred/base", "release/output/MOT17"):
        with (ROOT / folder / f"{video.vname}.txt").open() as f:
            other = ids_by_box(f)
        print(folder, "raw vs saved", [(b[0], raw.get(b), other.get(b)) for b in raw.keys() | other.keys()
                                         if raw.get(b) != other.get(b)])
    dets, appearance, scale, motion, _ = tracker.match_history[157]
    col = max(range(len(dets)), key=lambda j: dets[sorted(dets)[j]]["left"])
    for tid in sorted(appearance.keys() | motion.keys()):
        a = appearance[tid][col] / scale[tid] if tid in appearance else 0.
        m = motion[tid][col] if tid in motion else 0.
        print(f"rightmost box, ID {tid}: appearance {a:.7f} + motion {m:.7f} = {a+m:.7f} (cutoff 0.5)")


if __name__ == "__main__":
    main()
