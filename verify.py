"""Recompute headline results from archived counts, offline with Python 3.10+."""

import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

from study.check_graphs import checks, summary, temporal_dag

ROOT = Path(__file__).resolve().parent


def check(label, actual, expected, tolerance=0):
    if not isclose(actual, expected, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{label}: expected {expected}, found {actual}")


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def graph_counts(graph, expected):
    pairs, dfs = summary(graph)[2:4]
    split = sum(p[0] != q[0] for s in range(len(graph)) for p, q in checks(graph, s))
    if (pairs, dfs, split) != expected:
        raise ValueError(f"{len(graph)} frames: expected {expected}, found {(pairs, dfs, split)}")
    print(f"{len(graph):2} frames    {pairs:,} path pairs, {dfs} DFS checks, {split} split checks")


def link_scores():
    # Pool detections within each seed before averaging F1 across seeds.
    data = rows(ROOT / "study/results/holdout/by_seed.csv")
    for dataset, expected in [("mot20", 0.388), ("mot15", 0.401)]:
        scores = {}
        for arm in ("two", "split"):
            subset = [r for r in data if r["dataset"] == dataset
                      and r["group"] == "all" and r["arm"] == arm]
            if sorted(r["seed"] for r in subset) != ["11", "23", "47"]:
                raise ValueError(f"{dataset} {arm}: expected one row for each of seeds 11, 23, 47")
            values = []
            for r in subset:
                f1 = 2 * int(r["tp"]) / (int(r["pred"]) + int(r["truth"]))
                check(f"{dataset} {arm} seed {r['seed']} F1", f1, float(r["f1"]), 1e-12)
                values.append(f1)
            scores[arm] = 100 * mean(values)
        delta = scores["split"] - scores["two"]
        check(f"{dataset} split minus two (pp)", delta, expected, 0.0005)
        print(f"{dataset.upper()}        Link F1 {scores['two']:.3f}% -> {scores['split']:.3f}% "
              f"({delta:+.3f} pp)")


def tracker_scores():
    folder = ROOT / "lu_transfer"
    data = rows(folder / "comparison.csv")
    files = {p.stem: p for p in (folder / "scores").glob("*.json")}
    if len(files) != 20 or sorted(files) != sorted(r["method"] for r in data):
        raise ValueError("Expected 20 distinct methods with matching JSON and CSV records")
    keys = {f"{s}-{d}" for s in ("02", "04", "05", "09", "10", "11", "13")
            for d in ("FRCNN", "SDP", "DPM")}
    scores = {}
    for row in data:
        name = row["method"]
        detail = json.loads(files[name].read_text(encoding="utf-8"))
        counts = detail["id_counts"]
        if set(counts) != keys:
            raise ValueError(f"{name}: expected seven videos with three detectors each")
        tp, fp, fn = map(sum, zip(*counts.values(), strict=True))
        idf1 = 200 * tp / (2 * tp + fp + fn)
        switches = sum(detail[k]["IDSW"] for k in keys)
        for saved, tol in [(detail["combined"], 1e-10), (row, 0.0000005)]:
            check(f"{name} pooled IDF1", idf1, float(saved["IDF1"]), tol)
            check(f"{name} ID switches", switches, int(saved["IDSW"]))
        scores[name] = idf1, switches
    before, after = scores["base"], scores["revbridge"]
    print(f"MOT17 train  IDF1 {before[0]:.3f} -> {after[0]:.3f} "
          f"({after[0] - before[0]:+.3f} pp), ID switches {before[1]} -> {after[1]}")
    print("All checks passed, including 20 tracker variants across 21 video/detector pairs.")


if __name__ == "__main__":
    graph_counts([[1, 3, 4, 5], [2, 3, 4, 5], [3, 4, 5], [4], [5], []], (80, 15, 8))
    graph_counts(temporal_dag(16, (2, 3, 5)), (10365, 122, 40))
    link_scores()
    tracker_scores()
