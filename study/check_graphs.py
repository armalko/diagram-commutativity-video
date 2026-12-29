"""Reproduce the planning counts and a tracking counterexample. Python 3.9+."""

from math import comb


def temporal_dag(frames, gaps):
    return [
        [t + gap for gap in gaps if t + gap < frames]
        for t in range(frames)
    ]


def path_counts(graph):
    """Number of nonempty paths from each source, in chronological order."""
    for s in range(len(graph)):
        counts = [0] * len(graph)
        counts[s] = 1
        for u in range(s, len(graph)):
            for v in graph[u]:
                assert v > u
                counts[v] += counts[u]
        yield counts


def checks(graph, s):
    """Pairs of parallel paths checked during one DFS from s. No early exit."""
    path = {s: ()}

    def visit(u):
        for v in graph[u]:
            candidate = path[u] + ((u, v),)
            if v in path:
                yield path[v], candidate
            else:
                path[v] = candidate
                yield from visit(v)

    yield from visit(s)


def summary(graph):
    pairs = sum(comb(n, 2) for row in path_counts(graph) for n in row)
    dfs = sum(1 for s in range(len(graph)) for _ in checks(graph, s))
    triangles = sum(w in graph[u] for u, out in enumerate(graph)
                    for v in out for w in graph[v])
    return len(graph), sum(map(len, graph)), pairs, dfs, triangles


def verify_new_arrival():
    # ID 0 is the absorbing "no match" state. Person 2 enters in frame 1.
    graph = [[1], [2, 3], [4], [4], []]
    maps = {(0, 1): (0, 1), (1, 2): (0, 1, 2), (1, 3): (0, 1, 2),
            (2, 4): (0, 1, 2), (3, 4): (0, 1, 0)}

    def compose(path):
        result = maps[path[0]]
        for edge in path[1:]:
            result = tuple(maps[edge][i] for i in result)
        return result

    def errors(s):
        return sum(compose(p) != compose(q) for p, q in checks(graph, s))

    assert len(list(checks(graph, 0))) == 1
    assert errors(0) == 0 and errors(1) == 1
    print("New arrival: the first root misses the conflict, the next detects it.")


if __name__ == "__main__":
    print("graph                frames  edges  all_pairs  DFS_checks  triangles")
    for frames, gaps in [(16, (2, 3)), (16, (2, 3, 5)), (24, (2, 3, 5))]:
        graph = temporal_dag(frames, gaps)
        print(f"gaps={str(gaps):<14}", *summary(graph), sep="  ")
    triploid = [list(range(4, 8)) for _ in range(4)]
    triploid += [list(range(8, 12)) for _ in range(4)] + [[] for _ in range(4)]
    assert summary(triploid) == (12, 32, 96, 48, 0)
    print("triploid 4x4x4     ", *summary(triploid), sep="  ")
    verify_new_arrival()
