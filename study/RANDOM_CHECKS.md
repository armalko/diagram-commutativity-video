# The random control sometimes proves exactly as much as DFS

The primary experiment compares a fixed all-source DFS schedule to fresh random path pairs. We matched the number of checks **separately for every pair of endpoints**. This choice has a strong consequence. On the complete 16-frame graph, each draw of the random control suffices to certify exact path independence. The two losses can still differ in weighting, timing and gradients. This observation was made after the performance experiments.

## Why every draw works on the complete graph

Write a path as a word of time gaps. On an interval of length five, the words are 5, 23 and 32. The DFS quota is two distinct comparisons, so any draw connects all three words. On an interval of length six, the only two words are 222 and 33. The quota is one and forces their equality. All those intervals occur at every possible offset.

Replace 5 by 23, commute 2 and 3 as needed, and replace 222 by 33 until at most two copies of 2 remain. The total length fixes the remaining count of 2 modulo three and then fixes the count of 3. The normal form is unique. Equality is preserved by arbitrary common prefixes and suffixes. Every selected set therefore includes a sufficient 32-comparison basis. This applies both to the full 122-pair control and to random pairs matched to the 40 split comparisons. It need not hold if the budget is matched only in total, pairs are drawn with replacement, or some time edges are absent.

Zero discrepancy for all of these equations on a fixed clip would certify strict agreement on that clip. It gives no guarantee about labels, unseen samples or compatibility after ignoring missing outputs. In particular, training uses different clips and changing weights across updates.

## An exact calculation for a general ordered DAG

The open-interval argument in [THEORY.md, §3](THEORY.md) partitions the paths from $s$ to $t$ into classes. Each connected component of the internal vertices gives a class. A direct edge has a separate class. Assume all smaller-interval equalities hold. All paths in each class then agree. A family of individual path-equality queries is sufficient on the whole DAG if and only if its projected comparisons connect the classes at every interval. The one-live-state witness in the proof of necessity also works for partial injections.

Let $n_1,\ldots,n_c$ be the numbers of paths per class, $N=\sum_i n_i$ and $M=\binom{N}{2}$. They can be computed by summing the number of suffix paths over first edges in each class. For a partition $\pi$ of the classes, let

$$
M_\pi=\sum_{B\in\pi}\binom{\sum_{i\in B}n_i}{2}.
$$

Of the $M$ candidate pairs, exactly $M_\pi$ have both paths in the same block. For a uniform draw of $b$ different pairs without replacement, repeated in $r$ independent rounds, the probability that their union connects the classes is

$$
p_{s,t}(r)=\sum_\pi (-1)^{|\pi|-1}(|\pi|-1)!
\left(\frac{\binom{M_\pi}{b}}{\binom{M}{b}}\right)^r .
$$

To verify this, fix any actual union with $j$ connected components. It only contributes to partitions coarser than its component partition. Its aggregate coefficient is the sum over partitions of $j$ elements of $(-1)^{k-1}(k-1)!$ for $k$ blocks. This sum is one when $j=1$ and zero otherwise. For instance, use the identity $x^j=\sum_k S(j,k)x(x-1)\cdots(x-k+1)$, where $S(j,k)$ counts such partitions, and compare the coefficients of $x$. Taking expectations gives the formula. Independent draws at different endpoints give the product of these probabilities. This uses the ideal uniform sampling model. The code reproduces finite pseudo-random draws separately.

There is a quick test for a guarantee. For $c\ge2$, a single draw is sufficient with certainty precisely when $b>M-\min_i n_i(N-n_i)$. A disconnected draw avoids a cut. The smallest possible number of crossing path pairs is the size of the cut isolating a smallest class, since $x(N-x)$ increases up to $N/2$. If the budget is no larger than the number of pairs left inside that cut, a disconnected choice exists. The implementation enumerates set partitions when it needs the exact probability. This can be expensive for large $c$. Here $c$ is at most the outdegree of $s$ and no greater than four in the studied graphs.

## Checks against the actual training schedules

| Graph | Checks | Probability one random schedule suffices | Observed complete schedules | Probability the union of five suffices |
|---|---:|---:|---:|---:|
| Complete, 16 steps | 122 | 1 | Every draw by proof | 1 |
| Same graph, split endpoint quotas | 40 | 1 | Every draw by proof | 1 |
| Same graph, only two start frames | 40 | 0 | None by proof | 0 |
| Deletion seed 500 | 91 | 1 | 1500 / 1500 | 1 |
| Deletion seed 501 | 65 | 14/15 | 1396 / 1500 | 0.999999 |
| Deletion seed 502 | 81 | 4/9 | 666 / 1500 | 0.991786 |
| Deletion seed 503 | 65 | 28/45 | 958 / 1500 | 0.995883 |
| Deletion seed 504 | 70 | 2/3 | 1059 / 1500 | 0.995885 |
| Complete three-layer graph, 4 × 4 × 4 | 48 | (4/5)¹⁶ ≈ 0.02815 | Structural control | 0.999980 |

The five irregular graphs use the archived Bernoulli deletion rate 0.20. Each row replays 500 updates for each of the three seeds 11, 23 and 47. The fifth column concerns a union on one fixed diagram. Five updates need not refer to that same diagram. The fixed all-source DFS family is complete on every graph in this table. The two-root family is a restriction of it and is incomplete on the 16-frame graph.

## A failed random comparison with a concrete labelling

Take deletion seed 502. The path counts in the two classes at each of $(2,9)$ and $(5,12)$ are one and two. There are three candidate pairs and the quota is one. A random comparison crosses classes with probability $2/3$ at each endpoint, giving $4/9$ overall. The very first draw of training seed 11 at $(5,12)$ compares

- $5\to8\to10\to12$ with $5\to10\to12$.

Let only the edges $5\to7$ and $7\to12$ preserve a single real state. Send the real state to the absorbing state on all other edges. The tested pair agrees on the missing output. The alternative $5\to7\to12$ preserves the real state. All 81 comparisons of this draw pass and the full DFS fails. This is a constructed labelling on an actual training-time graph and draw. It makes no claim about the trained network's error rate.

Run `python sampling_audit.py` to reconstruct the [probabilities](results/sampling/random_coverage.csv), [problematic intervals](results/sampling/random_endpoints.csv) and [witnesses](results/sampling/random_witnesses.json). The tests independently enumerate individual pairs in every relevant interval of all 1,024 forward DAGs on five labelled vertices, and include multiple draws on smaller classes. The interval characterization is based on [Murota and Fujishige, 1987](https://www.sciencedirect.com/science/article/pii/0166218X87900102). The probability calculation here is an application of ordinary partition inversion.
