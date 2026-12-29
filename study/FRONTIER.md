# Computing all-source losses on graphs with missing edges

The [mathematical supplement](output/pdf/All_source_path_losses.pdf) gives the formal statements, proofs and operation models. This guide maps them to the implementations. [COVER.md](COVER.md) gives a separate path-cover parameterization. [THEORY.md](THEORY.md) derives the faster complete-lag special case.

## Problem and interface

Assume a simple directed acyclic graph in topological order. Edge IDs follow the supplied list. Within a tail, the list order is the DFS tie-break. For all-source DFS, every edge from a reachable tail gives a candidate route formed by extending the tree route to that tail. The first route to a vertex is its winner. Every other candidate is compared to that winner. The goal is to sum their squared matrix differences with their original multiplicities. Checking only whether all differences vanish is a different task.

Use a batch of square matrices of shape `(batch, edges, k, k)`. Include the absorbing state in the loss. The source counts have shape `(batch, n)`. Each contribution is divided by the larger of one and the number of active detections at its source. For votes, pass only the observed square blocks. The following example uses a diamond followed by an edge that receives no vote.

```python
import torch
from pair_frontier import PairPlan
from pair_loss import evaluate, branch_votes

edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]
p = PairPlan(5, edges)
z = torch.arange(20, dtype=torch.float64).reshape(1, 5, 2, 2)
A = (z / 100).requires_grad_()
loss = evaluate(p, A, torch.ones((1, 5), dtype=A.dtype))
grad, = torch.autograd.grad(loss, A)
votes, denominators = branch_votes(p, A.detach())
assert p.count == 1 and grad.shape == A.shape
assert denominators.tolist() == [1, 1, 1, 1, 0]
```

Here the matrices are arbitrary numerical inputs. For the tracking use case, `commtrack/model.py` produces the padded stochastic kernels. The shape of the observed block for votes is one smaller per axis than the full kernel.

## Three ways to retain the pending routes

A cut just before vertex $u$ has frontier $B_u$ consisting of the unprocessed targets of edges from processed vertices. Let $b$ be the maximum frontier cardinality, lower bounded by one in the estimates. A graph can have many crossing edges with only a few such targets.

1. **Candidate slots** in [frontier.py](frontier.py) and [frontier_loss.py](frontier_loss.py) retain a slot per pending extension, grouped by destination. First occurrences determine the winners. The number of slots is bounded by the number of crossing edges. Replacing one winner by the ordered list of its children and regrouping by first occurrence leaves the winning route unchanged. This representation can grow substantially at a high-indegree sink.
2. **Ordered destinations** in [head_plan.py](head_plan.py) and [head_loss.py](head_loss.py) retain a single list of distinct winners for each active group of sources and accumulated loser moments. The list is an ordered subset of the frontier, so there are at most $\sum_{j=0}^{b}b!/(b-j)!$ different orders. This version can use fewer states in practice. It can also have factorial dependence on $b$.
3. **Pairs of tags** in [pair_frontier.py](pair_frontier.py) and [pair_loss.py](pair_loss.py) remove the need to retain a whole permutation. Each winner at $v$ is tagged with the set $P$ of destinations preceding it. A loser at $v$ is tagged with a special symbol. Since a losing path never becomes the winner again, a pair of two losers can be dropped. For two winners the two sets of predecessors are nested. Each other destination belongs to one of three priority regions. The number of states and transitions per cut is $O(b^2 3^b)$.

### How the pair update works

An outgoing list is an ordered block replacing the expanded winner. For a child, earlier destinations consist of its parent's earlier set and its preceding siblings. A child whose destination was already earlier loses. An unprocessed winner is unchanged if the expanded vertex was later. If it was earlier, the winner loses whenever its destination is in the new list. Otherwise replace the expanded vertex in its earlier set by the new list's destinations. A parked loser waits until its destination is processed.

A pair always represents two actual pending paths from **the same source**. Extend both members independently and take the Cartesian product of their successor lists. Accept a winner followed by a loser at the current vertex before discarding that loser. Never join the product sums of unrelated sources. Store multiplicity and

$$U=\sum w X^\top X,\quad V=\sum w X^\top Y,\quad W=\sum w Y^\top Y.$$

The multipliers $A,B$ move these blocks to $A^\top U A$, $A^\top V B$ and $B^\top W B$. Merge identical states by addition. On acceptance read $\mathrm{tr}(U+W-2V)$. Each path pair has a unique predecessor in the ungrouped process. The transition depends only on the tags and is linear in the blocks. This proves the invariant.

The arithmetic bound for the sum and its gradients is $O(nb^2 3^b k^3)$. The streaming forward state uses $O(b^2 3^b k^2)$ numerical storage per clip. The Python compiler stores the schedule. An automatic differentiation tape also depends on the sequence length. This is a parameterized bound. A wide cut can make the simple cached DFS faster.

### Branch votes and numerical limitations

For a cross term, suppress the gradient into a preceding cross block exactly when both candidates are the same winner. Keep the gradient into their new multipliers. The candidates share a tree prefix up to the divergence and have no shared edges afterwards. A scalar pass with all edge labels equal to one gives the per-edge denominators. The squared loss always propagates through the common prefix.

The Gram trace formula can lose precision when subtracting nearly equal numbers. For a 32-vertex example whose direct residual is about $2\cdot10^{-16}$, the float64 Gram expression rounds to zero. [pair_qr.py](pair_qr.py) instead stacks factors, reduces them by QR and reads the norm of a difference of two factor blocks. This is a forward diagnostic. It supplies no general relative-error bound or guarantee for derivatives at rank changes. Use direct path products as a reference near zero.

## A separate hard-map decision algorithm

[forks.py](forks.py) seeds a pair of outgoing edges with a common real source row. Keep the two current endpoints and their images. Advance the earlier endpoint in the topological order. Merge identical records, test for a disagreement at a meeting, and suppress an agreeing meeting. Any future disagreement after an agreeing meeting can start a fresh pair at its next split. On a conflicting pair of routes consider the first meeting at which their outputs disagree. The preceding meeting and the two disjoint interiors supply a fork that is followed by the algorithm.

Strict mode compares the missing state like any other outcome. In compatible mode discard a record as soon as either side is missing. The decision algorithm has a bound of $O(n+b|E|(k+1)^2)$ with indexed sets. The sparse Python version uses hashing. The extra trace needed to emit a pair of paths is optional. The [per-source union algorithm](partial.py) is an independent reference.

## Validation and scope

Run `python reproduce.py frontier` for the matrix algorithms and unit tests. Run `python fork_audit.py --root results` to reproduce the hard-map study from the stored assignments. The latter rewrites its own audit tables. The entire procedure can also run in an extracted copy.

- [All 10,400 five-vertex ordered inputs](results/tables/frontier_exhaustive.json) give 38,604 reference pairs and zero differences in the expanded paths and multiplicities.
- [Numerical audit](results/tables/frontier_numeric.csv) checks losses, gradients, denominators and votes on complete, irregular, reversed and long-edge graph families. [Cancellation study](results/tables/frontier_cancellation.csv) records the precision limitation.
- [Scaling](results/tables/frontier_scale.csv) records 110 peak pair states for the full 1,024-step gap graph and 211 for one graph with edge deletions. The full comparison counts are 1,038,362 and 714,989. A state count is not a wall-clock time.
- [Hard audit](results/tables/fork_audit.json) checks all 117,649 labellings of six edges by two-state partial injections and 294 held-out MOT17 predictions. [Masked failures](results/tables/fork_witnesses.json) record concrete conflicting paths.

The speed measurements in the course report belong to the specialized full-lag prefix scan. The general schedules above are research implementations intended for correctness and scaling tests.
