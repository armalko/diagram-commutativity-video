"""Offline checks and paired comparisons for the MOT15 follow-up."""
import argparse
from hashlib import sha256
from itertools import combinations_with_replacement
from math import factorial, prod
import json
from pathlib import Path

import numpy as np
import pandas as pd


INCLUDED = ("ETH-Bahnhof", "ETH-Sunnyday", "KITTI-13", "KITTI-17",
            "PETS09-S2L1", "TUD-Campus", "TUD-Stadtmitte")
SEEDS = (11, 23, 47)
KEY = ["dataset", "scene", "seed", "clip"]
COLS = ["tp", "pred", "truth", "rows"]
METHODS = {"two", "split", "ce", "two_dir_split_mass", "split_dir_two_mass",
           "mc40", "dfs", "forest"}


def micro(arr):
    den = arr[..., 1] + arr[..., 2]
    return np.divide(2*arr[..., 0], den, out=np.zeros_like(den, dtype=float), where=den > 0)


def scored(frame):
    return frame.assign(f1=micro(frame[COLS].to_numpy()))


def verify(folder, root):
    table = lambda name: pd.read_csv(folder / (name + ".csv"), dtype={"scene": str})
    clips, meta = table("clips"), table("data")
    screen = json.loads((folder / "screen.json").read_text())
    assert screen["protocol_sha256"] == sha256(Path("holdout_protocol.md").read_bytes()).hexdigest()
    assert screen["mot15_sha256"] == "b48ee31a720a3dae558df4303b82924bd862067138bc5376e1c86aadb82f782a"
    assert sorted(screen["included"]) == list(INCLUDED)
    assert set(INCLUDED).isdisjoint(screen["exclude_matching_metadata"])
    assert sorted(meta[meta.dataset == "mot15"].scene) == list(INCLUDED)
    assert len(meta) == 18 and not meta.duplicated(["dataset", "scene"]).any()
    assert set(meta.dataset) == {"mot15", "mot17", "mot20"}
    assert not clips.duplicated(KEY+["arm", "group"]).any() and not clips.isna().any().any()
    assert (clips[COLS] >= 0).all().all()
    assert (clips.tp <= clips.pred).all() and (clips.tp <= clips.truth).all()
    assert (clips.pred <= clips.rows).all() and (clips.truth <= clips.rows).all()
    assert (clips[clips.dataset != "mot17"].tau == .35).all()
    assert set(clips.group) == {"all", "early", "no_root", "reachable"}
    assert set(clips.seed) == set(SEEDS)
    for r in meta.itertuples():
        s = clips[(clips.dataset == r.dataset) & (clips.scene == r.scene)]
        methods = METHODS | ({"height"} if r.dataset == "mot15" else set())
        assert set(s.arm) == methods and set(s["clip"]) == set(range(r.clips))
        assert len(s) == len(methods) * 4 * len(SEEDS) * r.clips
        if r.dataset == "mot15":
            n, fps, _, _ = screen["mot15"][r.scene]
            assert r.stride == max(1, round(fps / 7.5))
            assert r.clips == len(range(1, n+1, r.stride)) // 16
    assert clips.groupby(KEY + ["group"])[["rows", "truth"]].nunique().max().max() == 1
    core = clips.set_index(KEY + ["arm", "group"])[COLS].sort_index()
    group = lambda k: core.xs(k, level="group")
    pd.testing.assert_frame_equal(group("all"), group("early")+group("reachable")+group("no_root"))
    early = group("early")
    pd.testing.assert_frame_equal(early.xs("two", level="arm"), early.xs("split", level="arm"))
    # Cross-check every overlapping arm and group of the historical comparison.
    old = clips[(clips.dataset != "mot15") & clips.arm.isin(["two", "split", "ce", "dfs", "mc40", "forest"])]
    for (domain, scene, seed), sub in old.groupby(["dataset", "scene", "seed"]):
        file = root / "visibility" / domain / scene / str(seed) / "clips.npz"
        with np.load(file, allow_pickle=False) as data:
            for (arm, groupname), part in sub.groupby(["arm", "group"]):
                np.testing.assert_array_equal(part.sort_values("clip")[COLS].to_numpy(),
                                              data[arm+"__"+groupname])
    return clips, meta


def primary(clips):
    s = clips[(clips.dataset == "mot15") & (clips.group == "all")]
    grid = s.groupby(["scene", "seed", "arm"])[COLS].sum()
    counts = np.array([[[grid.loc[(scene, seed, arm)].to_numpy() for arm in ("split", "two")]
                        for seed in SEEDS] for scene in INCLUDED])
    def per_seed(a):
        scores = micro(a)
        return 100*(scores[..., 0] - scores[..., 1])
    rng = np.random.default_rng(4839)
    videos = rng.integers(0, len(INCLUDED), (20000, len(INCLUDED)))
    models = rng.integers(0, len(SEEDS), (20000, len(SEEDS)))
    pooled = per_seed(counts[videos].sum(1))
    draws = np.take_along_axis(pooled, models, axis=1).mean(1)
    se = per_seed(counts.sum(0))
    vi = per_seed(counts).mean(1)
    loo = per_seed(counts.sum(0)[None, ...]-counts).mean(1)
    return dict(contrast="split minus two initial frames, link micro-F1 pp",
                delta_pp=float(se.mean()), seed_pp=dict(zip(map(str, SEEDS), se.tolist())),
                sequence_pp=dict(zip(INCLUDED, vi.tolist())),
                positive_scenes=int((vi > 0).sum()), equal_video_pp=float(vi.mean()),
                without_ETH_pp=float(per_seed(counts[2:].sum(0)).mean()),
                leave_out_pp=dict(zip(INCLUDED, loo.tolist())),
                crossed_95_pp=np.quantile(draws, [.025, .975]).tolist(),
                video_only_95_pp=np.quantile(pooled.mean(1), [.025, .975]).tolist(),
                paired_draws=len(draws), resampling_seed=4839)


def weight_combos(n):
    m = np.array([np.bincount(k, minlength=n) for k in combinations_with_replacement(range(n), n)])
    c = np.array([factorial(n) // prod(factorial(int(x)) for x in row) for row in m])
    assert c.sum() == n**n
    return m,c

def quantile(values, weight):
    y, w = values.ravel(), weight.ravel()
    ids = np.argsort(y)
    pos = np.searchsorted(np.cumsum(w[ids]), np.array([.025,.5,.975])*w.sum())
    return y[ids[pos]]

def distribution(c):
    nv, ns = c.shape[:2]
    v, vw = weight_combos(nv)
    u, uw = weight_combos(ns)
    scores = micro(np.einsum('iv,vstp->istp', v, c))
    effects = (scores[:,:,0]-scores[:,:,1])*100
    values = effects @ u.T / ns
    weight = vw[:,None]*uw[None,:]
    return dict(crossed_pp=quantile(values,weight).tolist(),
                video_only_pp=quantile(effects.mean(1), vw).tolist(),
                outcomes=values.size, resamples=int(weight.sum()))

def sensitivity(clips):
    """Post hoc. Exact bootstrap and net count changes on the frozen scores."""
    df = clips.query("dataset=='mot15' and group=='all'")
    grid = df.groupby(['scene','seed','arm'])[['tp','pred','truth']].sum()
    c = np.array([[[grid.loc[(v,s,t)].to_numpy() for t in ('split','two')] for s in SEEDS] for v in INCLUDED])
    z = grid.xs('split', level='arm') - grid.xs('two', level='arm')
    z = z.assign(fp=z.pred-z.tp).drop(columns='truth').groupby('scene').sum()
    z = z.join(grid.xs('two', level='arm').groupby('scene').truth.first())
    loc = np.stack([c[:2].sum(0),c[2:4].sum(0),c[4],c[5:].sum(0)])
    assert np.array_equal(loc.sum(0),c.sum(0))
    z = z.rename(columns={"tp": "net_correct_3seeds", "pred": "net_predicted_3seeds",
                          "fp": "net_false_3seeds", "truth": "true_per_seed"})
    return z, dict(quantiles=[.025, .5, .975], videos=distribution(c),
                   families=distribution(loc), with_no_eth=distribution(c[2:]))


def outputs(clips, meta):
    main = primary(clips)
    sel = meta[meta.dataset == "mot15"]
    main["data"] = {k: int(sel[k].sum()) for k in ["clips", "boxes", "unmatched"]}
    group = ["dataset", "group", "arm"]
    by_seed = scored(clips.groupby(group+["seed"])[COLS].sum())
    by_video = scored(clips.groupby(group+["scene", "seed"])[COLS].sum())
    avg = by_seed.groupby(level=group).mean()
    wide = avg.f1.unstack("arm") * 100
    a, b = wide["two"], wide["two_dir_split_mass"]
    c, d = wide["split_dir_two_mass"], wide["split"]
    swap = pd.DataFrame(dict(two_pct=a, split_pct=d, delta_pp=d-a,
        mass_pp=((b-a)+(d-c))/2, direction_pp=((c-a)+(d-b))/2,
        at_split_mass_pp=d-b, at_two_mass_pp=c-a))
    np.testing.assert_allclose(swap.delta_pp, swap.mass_pp + swap.direction_pp, atol=1e-12)
    view = by_video.f1.groupby(level=group+["scene"]).mean().unstack("arm")
    view["delta_pp"] = 100*(view.split-view.two)
    assert abs(swap.loc[("mot15", "all"), "delta_pp"] - main["delta_pp"]) < 1e-10
    return dict(by_seed=by_seed, summary=avg, scenes=view, components=swap), main


def summarize(folder, root, check_only=False, verbose=True):
    clips, meta = verify(folder, root)
    frames, main = outputs(clips, meta)
    frames["changes"], audit = sensitivity(clips)
    for file, obj in [("primary.json", main), ("sensitivity.json", audit)]:
        path = folder / file
        if check_only:
            assert json.loads(path.read_text()) == obj
        else:
            path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    for name, df in frames.items():
        data = df.reset_index().rename_axis(None, axis="columns")
        path = folder / (name + ".csv")
        if check_only:
            saved = pd.read_csv(path, dtype={"scene": str})
            pd.testing.assert_frame_equal(data, saved, check_dtype=False, atol=1e-12, rtol=1e-12)
        else:
            data.to_csv(path, index=False)
    print("Verified", len(clips), "rows of clip counts, their partitions and earlier results.")
    if not verbose:
        return
    print(json.dumps(main, indent=2))
    print(frames["components"].round(5).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    summarize(a.out or a.root/"holdout", a.root, a.check)
