"""Frozen evaluation of the starting-point choice on the MOT15 holdout.

See holdout_protocol.md. This file does not fit models or choose thresholds.
A single table of clip counts supports all downstream comparisons.
"""
import argparse
from configparser import ConfigParser
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from commtrack.engine import Dataset
from commtrack.evaluate import assign, counts, predict
from commtrack.graphs import FrameGraph
from commtrack.scenes import Scenes
from crosscheck import readnet
from cycle_controls import forest_walks, walk_votes
from mot17 import (ARCHIVE as MOT17, SEQS, associate, dataset, read_numeric,
                   read_sequence, verify_archive)
from mot20 import ARCHIVE as MOT20, TARGETS, verify_target, train_names
from visibility import budgets, subgroup_masks
from votes import combine, votes, options
from holdout_stats import INCLUDED, SEEDS, summarize

ARCHIVE = Path(".work/MOT15Labels.zip")
SOURCE = "https://motchallenge.net/data/MOT15Labels.zip"
DIGEST = "b48ee31a720a3dae558df4303b82924bd862067138bc5376e1c86aadb82f782a"
EXCLUDED = {"ADL-Rundle-6": "09", "ADL-Rundle-8": "10", "ETH-Pedcross2": "05",
            "Venice-2": "02"}


def metadata(z, base):
    parser = ConfigParser()
    parser.read_string(z.read(base + "seqinfo.ini").decode())
    seq = parser["Sequence"]
    return tuple(int(seq[k]) for k in ("seqLength", "frameRate", "imWidth", "imHeight"))


def screen(fetch=False):
    if fetch and not ARCHIVE.exists():
        from urllib.request import urlopen
        with urlopen(SOURCE, timeout=90) as stream:
            data = stream.read(8_000_001)
        if sha256(data).hexdigest() != DIGEST:
            raise ValueError("Review changed MOT15 data before use.")
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        ARCHIVE.write_bytes(data)
    if sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected MOT15 archive checksum.")
    verify_archive()
    with ZipFile(ARCHIVE) as z, ZipFile(MOT17) as ref:
        p = "MOT15Labels/train/"
        mot15 = {name.split("/")[2]: metadata(z, name[:-len("seqinfo.ini")])
                 for name in z.namelist() if name.startswith(p) and name.endswith("/seqinfo.ini")}
        mot17 = {s: metadata(ref, f"train/MOT17-{s}-FRCNN/") for s in SEQS}
    assert set(mot15) == set(INCLUDED) | set(EXCLUDED)
    exact = {a: b for a, x in mot15.items() for b, y in mot17.items() if x == y}
    assert exact == EXCLUDED, (exact, EXCLUDED)
    return {"mot15_sha256": DIGEST, "key": ["length", "fps", "width", "height"],
            "mot15": mot15, "mot17": mot17, "exclude_matching_metadata": exact,
            "included": list(INCLUDED), "model_training": train_names(),
            "protocol_sha256": sha256(Path("holdout_protocol.md").read_bytes()).hexdigest()}


def load15(name):
    """The seventh ground-truth field is mark. The last three are not class labels."""
    rank = INCLUDED.index(name)
    base = f"MOT15Labels/train/{name}/"
    with ZipFile(ARCHIVE) as z:
        length, fps, width, height = metadata(z, base)
        gt = np.loadtxt(z.open(base + "gt/gt.txt"), delimiter=",")
        det = np.loadtxt(z.open(base + "det/det.txt"), delimiter=",")
    assert gt.shape[1] == det.shape[1] == 10
    assert np.all(det[:, 4:6] > 0)
    gt = gt[gt[:, 6] == 1]
    assert np.all((gt[:, 1] >= 0) & (gt[:, 1] < 100000))
    stride = max(1, round(fps / 7.5))
    frames = np.arange(1, length + 1, stride)
    n = len(frames) // 16
    frames = frames[:16*n]
    k = int(max(np.sum(det[:, 0] == f) for f in frames))
    assert n > 0 and 0 < k < 1000
    labels = np.full((n, 16, k), -1, np.int32)
    features = np.zeros((n, 16, k, 6), np.float32)
    raw = np.zeros((n, 16, k, 4), np.float32)
    rng = np.random.default_rng(4401 + rank)
    single = 0
    for j, f in enumerate(frames):
        gold = gt[gt[:, 0] == f]
        assert len(np.unique(gold[:, 1])) == len(gold)
        box = det[det[:, 0] == f, 2:6]
        ids = associate(box, gold)
        miss = ids < 0
        ids[miss] = 100000 + 1000*int(f) + np.arange(miss.sum())
        single += int(miss.sum())
        idx = rng.permutation(len(ids))
        box, ids = box[idx], ids[idx]
        m = len(box)
        c, t = divmod(j, 16)
        labels[c, t, :m] = ids
        raw[c, t, :m] = box
        cx, cy = (box[:, :2] + box[:, 2:]/2).T
        w, h = box[:, 2:].T
        features[c, t, :m] = np.stack((5*cx/width, 5*cy/height, np.log(w/width),
                               np.log(h/height), np.log(w/h), np.ones(m)), axis=-1)
    assert int((labels >= 0).sum()) == int(np.isin(det[:, 0], frames).sum())
    assert np.isfinite(features).all()
    return dict(seq=name, stride=stride, clips=n, frames=16, k=k, raw=raw, identity=labels,
                features=features, kind="det", unassigned=single)


def swap_mass(direction, mass):
    """Use the other direction only on zero-support rows. Scale in float64."""
    p, q = direction.astype("float64"), mass.astype("float64")
    denom = p.sum(-1, keepdims=True)
    target = q.sum(-1, keepdims=True)
    unit = np.divide(p, denom, out=np.zeros_like(p), where=denom > 0)
    result = np.where(denom > 0, unit*target, q).astype(direction.dtype)
    assert np.isfinite(result).all() and np.all(result[..., -1] == 0)
    np.testing.assert_allclose(result.sum(-1, keepdims=True), target, rtol=1e-5, atol=2e-7)
    return result


def predict_rules(p, g, seed, tau, block, include_height):
    plans = budgets(g, seed)
    base = assign(p, tau)
    yield "ce", base
    root, n1 = votes(p, g, plans["two"], block=block)
    split, n2 = votes(p, g, plans["split"], block=block)
    assert np.array_equal(n1, n2) and n1.sum() == 175 and np.all(n1 > 0)
    yield "two", assign(combine(p, root, 2.), tau)
    yield "split", assign(combine(p, split, 2.), tau)
    yield "two_dir_split_mass", assign(combine(p, swap_mass(root, split), 2.), tau)
    yield "split_dir_two_mass", assign(combine(p, swap_mass(split, root), 2.), tau)
    for key in ["mc40", "dfs"]:
        evidence, _ = votes(p, g, plans[key], block=block)
        yield key, assign(combine(p, evidence, 2.), tau)
    if include_height:
        plan = options(g, seed)["height"]
        yield "height", assign(combine(p, votes(p, g, plan, block=block)[0], 2.), tau)
    forest, _ = forest_walks(g)
    yield "forest", assign(combine(p, walk_votes(p, forest), 2.), tau)


def model(root, domain, scene, seed):
    if domain == "mot17":
        f = root / "real" / scene / f"ce_{seed}" / "weights.pt"
        tau = json.loads(f.with_name("stats.json").read_text())["threshold"]
    else:
        f = root / "mot20" / f"ce_{seed}.pt"
        info = json.loads(f.with_suffix(".json").read_text())
        assert info["training"] == train_names() and info["steps"] == 250
        tau = .35
    return readnet(f, "cpu"), tau


def score(root, g, domain, record, seed):
    scene = record["seq"]
    net, tau = model(root, domain, scene, seed)
    x = dataset([record])[0]
    block = min(32, max(1, int(14000 / record["k"]**2)))
    saved = {}
    if domain != "mot15":
        source = root / "visibility" / domain / scene / str(seed) / "clips.npz"
        with np.load(source, allow_pickle=False) as z:
            saved = {k: z[k] for k in z.files}
    for i in range(0, len(x), block):
        sl = slice(i, i + block)
        sub = Scenes(x.features[sl], x.identity[sl], None, None, None)
        d = Dataset(sub, g, "cpu")
        p, _ = predict(net, d, batch=block)
        truth = d.y.cpu().numpy()
        for arm, est in predict_rules(p, g, seed, tau, block, domain == "mot15"):
            if arm == "ce":
                masks = subgroup_masks(sub, g, est)
            for group in ["all", "early", "no_root", "reachable"]:
                m = masks[group]
                rows = np.column_stack((counts(est, truth, m), m.sum((1, 2))))
                key = arm + "__" + group
                if key in saved:
                    np.testing.assert_array_equal(rows, saved[key][sl])
                for j, (tp, pr, gt, live) in enumerate(rows):
                    yield dict(dataset=domain, scene=scene, seed=seed, clip=i+j, arm=arm,
                               group=group, tp=int(tp), pred=int(pr), truth=int(gt),
                               rows=int(live), tau=tau)


def evaluate(root, out, fetch=False):
    torch.set_num_threads(3)
    out.mkdir(parents=True, exist_ok=True)
    if fetch:
        from mot17 import fetch as obtain_mot17
        obtain_mot17()
    metadata = screen(fetch)
    verify_target(fetch)
    (out / "screen.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    g = FrameGraph()
    rows, info = [], []
    for domain, names in [("mot15", INCLUDED), ("mot17", SEQS), ("mot20", TARGETS)]:
        for name in names:
            if domain == "mot15":
                rec = load15(name)
            elif domain == "mot17":
                rec = read_sequence(name)
            else:
                rec = read_numeric(MOT20, "MOT20Labels/train/MOT20-"+name+"/",
                                   name, "det", 16, 4401, 0.)
            info.append(dict(dataset=domain, scene=name, clips=rec["clips"], stride=rec["stride"],
                             capacity=rec["k"], boxes=int((rec["identity"] >= 0).sum()),
                             unmatched=rec["unassigned"]))
            for seed in SEEDS:
                rows.extend(score(root, g, domain, rec, seed))
            print(domain, name, "complete", flush=True)
        pd.DataFrame(rows).to_csv(out / "clips.csv", index=False)
        pd.DataFrame(info).to_csv(out / "data.csv", index=False)
    summarize(out, root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("replication/holdout"))
    p.add_argument("--fetch", action="store_true", help="Obtain missing MOT15, MOT17 and MOT20 label archives")
    a = p.parse_args()
    evaluate(a.root, a.out, a.fetch)
