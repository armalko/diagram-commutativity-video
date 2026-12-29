"""Compile the all-source DFS comparisons by sweeping a topological order.

Input: forward edges in the same per-tail order as DFS. There is no reachability
matrix. Each active signature is a tuple of endpoint labels, grouped by target.
The first slot of a target carries the lexicographically first pending path.
The other slots can be in any order. See FRONTIER.md for the proof and bounds.
"""
from collections import defaultdict
from dataclasses import dataclass

@dataclass(frozen=True)
class Update:
    before: tuple
    after: tuple
    first: int
    candidates: int
    keep: tuple
    reorder: tuple
    sources: int

    @property
    def birth(self):
        return self.first < 0

def step(before, u, children, size):
    """Replace the first occurrence of u, remove all other u, regroup."""
    if not before:
        return Update((), tuple(children), -1, 0, (), tuple(range(len(children))), 1)
    i = before.index(u)
    d = before.count(u)
    keep = tuple(j for j in range(len(before)) if not i <= j < i+d)
    # Initially store surviving products first and child products last.
    slots = list(range(len(keep)))
    labels = [before[j] for j in keep] + list(children)
    slots[i:i] = range(len(keep), len(labels))
    # Group by first occurrence. Within each group only the winner matters.
    blocks = defaultdict(list)
    for j in slots:
        blocks[labels[j]].append(j)
    order = tuple(j for block in blocks.values() for j in block)
    return Update(before, tuple(labels[j] for j in order), i, d, keep, order, size)


class FrontierPlan:
    def __init__(self, n, edges):
        if n < 1:
            raise ValueError("need at least one vertex")
        self.n = n
        self.edges = tuple(map(tuple,edges))
        self.E = len(self.edges)
        self.adj = [[] for _ in range(n)]
        self.indices = [[] for _ in range(n)]
        seen = set()
        delta = [0]*(n+1)
        for e,(u,v) in enumerate(self.edges):
            if not 0 <= u < v < n or (u,v) in seen:
                raise ValueError("expected a simple DAG in topological order")
            self.adj[u].append(v)
            self.indices[u].append(e)
            seen.add((u,v))
            delta[u] += 1
            delta[v] -= 1
        self.max_width = self.max_groups = self.max_slots = self.count = 0
        self.layers = []
        self.updates = self.products = self.stored_blocks = 0
        frontier = {}
        width = 0
        for u, children in enumerate(self.adj):
            width += delta[u]
            self.max_width = max(self.max_width,width)
            items = []
            following = defaultdict(int)
            for old,size in frontier.items():
                if u not in old:
                    following[old] += size
                else:
                    items.append(step(old, u, children, size))
            if children:
                items.append(step((), u, children, 1))
            for action in items:
                if action.after:
                    following[action.after] += action.sources
                self.count += max(0,action.candidates-1)*action.sources
                d = len(children)
                # Child self block costs d + d*d products (birth skips I).
                # Cross with survivors costs one product per new off-diagonal.
                self.products += d*d + (0 if action.birth else d*(1+len(action.keep)))
                self.stored_blocks += len(action.after)**2
            self.layers.append(items)
            self.updates += len(items)
            self.max_groups = max(self.max_groups,len(following))
            self.max_slots = max(self.max_slots,max(map(len,following),default=0))
            frontier = dict(following)
        assert not frontier and self.max_slots <= self.max_width

    def expand(self):
        """Slow oracle for small tests only. Replay all source paths explicitly."""
        buckets = defaultdict(list)
        for u, layer in enumerate(self.layers):
            old = {a.before:buckets.pop(a.before) for a in layer if not a.birth}
            for a in layer:
                origins = [()] if a.birth else old[a.before]
                assert len(origins)==a.sources
                for paths in origins:
                    prefix = () if a.birth else paths[a.first]
                    for j in range(1, a.candidates):
                        yield prefix, paths[a.first+j]
                    if not a.after:
                        continue
                    new = [paths[j] for j in a.keep] + [prefix+(e,) for e in self.indices[u]]
                    buckets[a.after].append(tuple(new[j] for j in a.reorder))
        assert not buckets
