"""Exact structural coverage of endpoint-matched random path checks.

See RANDOM_CHECKS.md and THEORY.md for the query model. No neural net needed.
"""
import argparse
from collections import Counter
from fractions import Fraction
from math import comb, factorial, prod
from pathlib import Path
import json

import numpy as np
import pandas as pd

from basis import interval, split_only
from commtrack.graphs import FrameGraph, triploid


def partitions(items):
    """Enumerate each partition once by inserting items in order."""
    if not items:
        yield ()
        return
    x = items[-1]
    for blocks in partitions(items[:-1]):
        yield blocks + ((x,),)
        for i, block in enumerate(blocks):
            yield blocks[:i] + (block + (x,),) + blocks[i+1:]


def class_info(graph, s, t):
    """Count paths in each interval class by their first edge."""
    mapping, groups = interval(graph, s, t)
    idx = {}
    sizes = Counter()
    for child in graph.adj[s]:
        count = graph.count[child][t]
        if count:
            j = groups.index(0 if child == t else mapping[child])
            idx[graph.idx[s, child]] = j
            sizes[j] += count
    assert len(sizes) == len(groups) and sum(sizes.values()) == graph.count[s][t]
    return idx, tuple(sizes[i] for i in range(len(groups)))


def connected_probability(sizes, b, draws=1):
    """Probability that the union over independent rounds connects all classes."""
    n = sum(sizes)
    total = comb(n, 2)
    if not (0 <= b <= total) or draws < 1 or not sizes or min(sizes) < 1:
        raise ValueError("Invalid numbers of classes, comparisons or rounds")
    if len(sizes) == 1:
        return Fraction(1)
    if b * draws < len(sizes)-1:
        return Fraction(0)
    if b > total - min(c*(n-c) for c in sizes):
        return Fraction(1)
    denominator = comb(total, b)
    acc = Fraction()
    for blocks in partitions(tuple(range(len(sizes)))):
        within = sum(comb(sum(sizes[i] for i in c), 2) for c in blocks)
        k = len(blocks)
        acc += (-1)**(k-1) * factorial(k-1) * Fraction(comb(within, b), denominator)**draws
    assert 0 <= acc <= 1
    return acc


def class_connected(mapping, c, pairs):
    links = list(range(c))
    for p, q in pairs:
        i, j = links[mapping[p[0]]], links[mapping[q[0]]]
        if i != j:
            links = [i if x == j else x for x in links]
    return len(set(links)) == 1


def constraints(g):
    critical = {}
    for s in range(g.n):
        for t in range(s+1, g.n):
            if g.count[s][t] > 1:
                m, sizes = class_info(g, s, t)
                if len(sizes) > 1:
                    critical[s, t] = (m, sizes)
    return critical


def sufficient(critical, checks):
    return all(class_connected(m, len(s), checks.get(key, ()))
               for key, (m, s) in critical.items())


def quota(plan):
    return {k: len(v) for k, v in plan.items()}


def probability(critical, quotas, draws=1):
    return prod((connected_probability(s, quotas.get(key, 0), draws)
                 for key, (_, s) in critical.items()), start=Fraction(1))


def short_witness(g, checks, key):
    """Exhibit a hard-map failure at an unconnected endpoint, if present."""
    m, sizes = class_info(g, *key)
    pairs = checks.get(key, ())
    assert not class_connected(m, len(sizes), pairs)
    seen = {0}
    for _ in sizes:
        for p, q in pairs:
            labels = {m[p[0]], m[q[0]]}
            if seen.intersection(labels):
                seen.update(labels)
    paths = [g.path(*key, i) for i in range(g.count[key[0]][key[1]])]
    active = {e for p in paths if m[p[0]] in seen for e in p}
    lives = lambda p: all(e in active for e in p)
    assert {lives(p) for p in paths} == {False, True}
    assert all(lives(p) == lives(q) for pairs in checks.values() for p, q in pairs)
    assert any(lives(p) != lives(q) for pairs in g.dfs.values() for p, q in pairs)
    def trace(p):
        return [g.edges[p[0]][0]] + [g.edges[e][1] for e in p]
    return dict(endpoints=list(key), class_sizes=list(sizes),
                identity_edges=[list(g.edges[e]) for e in sorted(active)],
                loss_edges=[list(e) for i, e in enumerate(g.edges) if i not in active],
                tested=[[trace(p), trace(q)] for p, q in pairs],
                paths=[dict(route=trace(p), survives=lives(p)) for p in paths])


def graph_cases():
    g = FrameGraph()
    yield "main", g, g.dfs
    yield "split40", g, split_only(g)
    yield "two_roots", g, {k: v for k, v in g.dfs.items() if k[0] < 2}
    for name, graph in [("triangle_free", FrameGraph(gaps=(2, 3))), ("frames24", FrameGraph(24))]:
        yield name, graph, graph.dfs
    for k in range(500, 505):
        graph = FrameGraph(drop=.20, seed=k)
        yield "sparse" + str(k), graph, graph.dfs
    graph = triploid()
    yield "triploid444", graph, graph.dfs


def audit(out):
    rows, details, examples = [], [], {}
    for name, g, plan in graph_cases():
        req, q = constraints(g), quota(plan)
        p = probability(req, q)
        k = sum(len(sizes)-1 for m, sizes in req.values())
        rows.append(dict(study=name, edges=g.E, minimum=k, checks=sum(q.values()),
                         fixed_complete=sufficient(req, plan), complete_1_exact=str(p),
                         complete_1=float(p), complete_2=float(probability(req, q, 2)),
                         complete_5=float(probability(req, q, 5))))
        for (s, t), (m, sizes) in req.items():
            b = q.get((s, t), 0)
            e = connected_probability(sizes, b)
            if e < 1:
                details.append(dict(study=name, start=s, end=t, sizes=" ".join(map(str, sizes)),
                                    quota=b, probability=str(e)))
        if name.startswith("sparse"):
            draws = 500
            rr = []
            for seed in (11, 23, 47):
                rng = np.random.default_rng(300000 + seed)
                count = 0
                for j in range(draws):
                    checks = g.random_pairs(rng)
                    if sufficient(req, checks):
                        count += 1
                    elif name not in examples:
                        key = next(key for key, (m, sizes) in req.items()
                                   if not class_connected(m, len(sizes), checks[key]))
                        examples[name] = dict(training_seed=seed, update=j+1,
                                              **short_witness(g, checks, key))
                rows[-1]["complete_seed_"+str(seed)] = count
                rr.append(count)
            rows[-1]["draws"] = draws*len(rr)
            rows[-1]["observed"] = sum(rr)/(draws*len(rr))
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    for col in ["draws", "complete_seed_11", "complete_seed_23", "complete_seed_47"]:
        summary[col] = summary[col].astype("Int64")
    summary.to_csv(out / "random_coverage.csv", index=False)
    pd.DataFrame(details).to_csv(out / "random_endpoints.csv", index=False)
    (out / "random_witnesses.json").write_text(json.dumps(examples, indent=2) + "\n")
    print(summary[["study", "minimum", "checks", "fixed_complete", "complete_1_exact",
                   "complete_1", "complete_5", "observed"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("replication/sampling"))
    audit(p.parse_args().out)
