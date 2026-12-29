"""Check the analytic calculation against small explicit finite spaces."""
from fractions import Fraction
from itertools import combinations, product
from math import comb
import numpy as np

from basis import split_only
from commtrack.graphs import FrameGraph, triploid
from sampling_audit import (class_connected, connected_probability, constraints,
                            probability, quota, sufficient, short_witness)


def brute(sizes, b, repeats):
    labels = [i for i, count in enumerate(sizes) for _ in range(count)]
    pairs = list(combinations(range(len(labels)), 2))
    rounds = list(combinations(pairs, b))
    hits = 0
    for draw in product(rounds, repeat=repeats):
        seen = {0}
        for _ in range(len(sizes)):
            for selected in draw:
                for u, v in selected:
                    if labels[u] in seen or labels[v] in seen:
                        seen.update([labels[u], labels[v]])
        hits += len(seen) == len(sizes)
    return Fraction(hits, len(rounds)**repeats)


def test_partition_inversion_against_enumeration():
    for sizes in [(1,), (1, 1), (2, 1), (2, 2), (1, 1, 1), (1, 1, 1, 1), (1, 2, 1)]:
        for b in range(comb(sum(sizes), 2)+1):
            for repeats in [1, 2]:
                assert connected_probability(sizes, b, repeats) == brute(sizes, b, repeats)


def test_real_schedules_and_singleton_intervals():
    for n in [6, 8, 16, 24]:
        g = FrameGraph(n)
        req = constraints(g)
        assert {t-s for s, t in req}.issubset({5, 6})
        assert all(all(z == 1 for z in sizes) for _, sizes in req.values())
        for plan in [g.dfs, split_only(g)]:
            assert sufficient(req, plan)
            assert probability(req, quota(plan)) == 1
            assert sufficient(req, g.random_pairs(np.random.default_rng(4), quota(plan)))


def test_probability_on_sparse_graphs_and_triploid():
    for seed, exact in enumerate([1, Fraction(14, 15), Fraction(4, 9),
                                  Fraction(28, 45), Fraction(2, 3)], start=500):
        g = FrameGraph(drop=.2, seed=seed)
        assert probability(constraints(g), quota(g.dfs)) == exact
    g = triploid()
    assert probability(constraints(g), quota(g.dfs)) == Fraction(4, 5)**16


def test_explicit_sparse_counterexample():
    g = FrameGraph(drop=.2, seed=502)
    req = constraints(g)
    draw = g.random_pairs(np.random.default_rng(300011))
    info = short_witness(g, draw, (5, 12))
    assert not sufficient(req, draw)
    assert info["tested"] == [[[5, 8, 10, 12], [5, 10, 12]]]
    assert info["paths"][0] == {"route": [5, 7, 12], "survives": True}
    assert sufficient(req, g.dfs)


def test_every_small_graph_local_probability():
    # All 1,024 simple DAGs consistent with this topological order.
    edges = list(combinations(range(5), 2))
    for mask in range(1, 2**len(edges)):
        adj = [[] for _ in range(5)]
        for i, (s, t) in enumerate(edges):
            if (mask >> i) & 1:
                adj[s].append(t)
        g = FrameGraph(5, adj=adj)
        for (s, t), (mapped, sizes) in constraints(g).items():
            paths = [g.path(s, t, r) for r in range(g.count[s][t])]
            b = len(g.dfs[s, t])
            pairs = list(combinations(paths, 2))
            count = sum(class_connected(mapped, len(sizes), draw)
                        for draw in combinations(pairs, b))
            assert Fraction(count, comb(len(pairs), b)) == connected_probability(sizes, b)
