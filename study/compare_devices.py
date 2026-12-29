"""Audit the main 39 fits after an independent CPU training run.

Recompute pooled link F1 from assignments and the fixed synthetic test set.
Compare real rows only. No checkpoints, accelerator or raw videos required.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyse import contrast, micro
from commtrack.scenes import generate, truth
from verify_results import exact_counts


def read(folder, name):
    return json.loads((folder / name).read_text())


def compare(reference, cpu, out):
    if reference.resolve() == cpu.resolve():
        raise ValueError("Provide two independent output directories.")
    records = []
    groups = {}
    selections = {}
    for study in ["main", "repeat"]:
        left, right = (d / study for d in (reference, cpu))
        a, b = [read(folder, "config.json") for folder in (left, right)]
        assert b["device"] == "cpu"
        for key in ("methods", "seeds", "steps", "grid", "tune_seed", "tune_steps",
                    "eval_every", "batch", "width", "lr", "n_train", "n_test", "n_val",
                    "frames", "gaps", "drop", "noise", "turnover", "minimum",
                    "objects", "fraction", "version", "graph_seed"):
            assert a[key] == b[key], key
        edges = read(left, "graph.json")["edges"]
        assert edges == read(right, "graph.json")["edges"]
        selections[study] = {k: read(f, "selection.json")
                             for k, f in (("reference", left), ("cpu", right))}
        data = generate("test", a["n_test"], a["frames"], a["objects"], a["minimum"],
                        a["noise"], a["turnover"])
        y = truth(data.identity, edges)
        active = data.valid[:, np.asarray(edges)[:, 0]]
        for seed in a["seeds"]:
            for method in a["methods"]:
                folders = [x / f"{method}_{seed}" for x in (left, right)]
                stats = [read(f, "stats.json") for f in folders]
                assert stats[0]["init"] == stats[1]["init"]
                pred = []
                for device, folder, row in zip(["reference", "cpu"], folders, stats):
                    with np.load(folder / "pred.npz", allow_pickle=False) as file:
                        p = file["assignment"]
                    counts = exact_counts(p, y, active)
                    with np.load(folder / "clips.npz", allow_pickle=False) as file:
                        np.testing.assert_array_equal(file["overall"], counts)
                    assert abs(micro(counts.sum(0)) - row["f1_overall"]) < 1e-10
                    groups.setdefault((device, method), {})[seed] = counts
                    pred.append(p)
                changed = (pred[0] != pred[1]) & active
                records.append(dict(study=study, method=method, seed=seed,
                    n_active=int(active.sum()), changed=int(changed.sum()),
                    clips_with_change=int(np.any(changed, axis=(1, 2)).sum()),
                    reference_f1=stats[0]["f1_overall"], cpu_f1=stats[1]["f1_overall"],
                    delta_pp=100*(stats[1]["f1_overall"]-stats[0]["f1_overall"]),
                    reference_tau=stats[0]["threshold"], cpu_tau=stats[1]["threshold"],
                    reference_lambda=stats[0]["lam"], cpu_lambda=stats[1]["lam"]))
    assert len(records) == 39
    result = dict(reference_device=a["device"], repeated_device=b["device"],
                  scope="Independent retuning and 39 fits on identical synthetic data. "
                        "Totals count model decisions, including repeats on the same clips.",
                  selections=selections, matching_selections=all(s["cpu"] == s["reference"]
                      for s in selections.values()), models=len(records),
                  changed_models=sum(t["changed"] > 0 for t in records),
                  changed_assignments=sum(t["changed"] for t in records),
                  active_assignments=sum(t["n_active"] for t in records),
                  largest_abs_f1_shift_pp=max(abs(t["delta_pp"]) for t in records))
    for device in ["reference", "cpu"]:
        counts = {m: np.stack([c for _, c in sorted(groups[device, m].items())])
                  for m in ("ce", "dfs", "mc")}
        assert all(len(c) == 10 for c in counts.values())
        result[device] = dict(f1={m: float(micro(c.sum(1)).mean()) for m, c in counts.items()},
            dfs_minus_mc=contrast(counts["dfs"], counts["mc"]))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "selections"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=Path("results"))
    p.add_argument("--cpu", type=Path, default=Path("replication/main"))
    p.add_argument("--out", type=Path, default=Path("replication/device_audit"))
    args = p.parse_args()
    compare(args.reference, args.cpu, args.out)
