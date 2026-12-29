# Path consistency for non-invertible tracking maps

This note separates three questions. Which equations certify path independence? What can a small error on them tell us? How can we compute their loss and evidence for a learned association model? The verification guarantee, numerical identities and empirical results have different scopes.

## 1. Two graphs and two meanings of consistency

The time graph is a directed acyclic graph (DAG). A vertex is a frame, and each edge goes forward. The neural network runs on a second graph, the bipartite graph of detections between two frames. An edge of the time graph stores its prediction. The two graph constructions have different roles.

For a real source row, let $A_{uv}[i,j]$ be the predicted probability of detection $j$ in frame $v$. Add an absorbing state $\bot$ and require $A_{uv}[\bot,\bot]=1$. Unused rows also go to $\bot$. Write row vectors on the left and compose by $P_p=A_{e_1}\cdots A_{e_r}$. The empty product is the identity. Padding is a convenience. Without it the maps can be rectangular. Composition is associative, and an inverse need not exist.

**Strict path independence** requires $P_p=P_q$ whenever $p,q$ start and end at the same vertices. In the hard case this includes equality of their domains. If an object is missing at an intermediate time but reappears at the end, a correct direct match can disagree with a correctly lost indirect match.

**Compatibility of partial maps** asks only that two *defined* results for the same source detection agree. This weaker task needs different reasoning. Exact agreement of every pair of soft probability vectors is not a definition of this second property.

### Why one root can fail

Suppose all detections in the first frame reach only person A at a later frame $u$. Person B arrives at $u$. Two routes out of $u$ agree about A and disagree about B. Precomposition with the map from the original frame erases the distinguishing row. The script `check_graphs.py` contains this example. The first frame reaches all vertices in that example, so graph disconnection is not the cause.

For an invertible system one can sometimes transport an equation back using an inverse. The transpose of a learned row-stochastic matrix is usually neither an inverse nor a calibrated reverse conditional. In this study it is used as a linear adjoint.

## 2. All-source verification

Use the procedure in [Malko and Spiridonov, §6.3, pp. 20-21](https://arxiv.org/pdf/2509.11331#page=21), specialized to a simple DAG. For each source $s$, let $T_{su}$ be a single tree path to every reachable $u$. Put $C_{su}=P_{T_{su}}$. For every reachable edge $e=(u,v)$ require

$$ C_{su} A_e = C_{sv}. $$

Tree edges satisfy the equation by construction. Check every other edge. If all comparisons pass, an induction along an arbitrary path shows that the product of each prefix equals the reference at its endpoint. Two parallel paths therefore agree. Necessity follows by considering the checked paths themselves. The argument works with any directed reference tree per source. It uses no cancellation.

If $V_s,E_s$ are the reachable vertices and edges, the number of nontrivial checks is $\sum_s(|E_s|-|V_s|+1)$. Computing reference products along trees and extensions takes $O(|V|(|E|+1))$ compositions for the all-source algorithm. Constructing explicit Python tuples of paths or enumerating path pairs can take additional time. With identical ordered neighbours, DFS and the variant used below have the same comparisons. In the learning experiment every comparison contributes, even after a discrepancy.

## 3. An exact minimum on a simple DAG

This is the classical acyclic homotopy-basis problem. See [Murota, 1984](https://infoshako.sk.tsukuba.ac.jp/~databank/pdf/238.pdf) and [Murota and Fujishige, 1987](https://www.sciencedirect.com/science/article/pii/0166218X87900102). Here is a self-contained formulation that makes the hard-map lower bound explicit. We count **fixed equality queries comparing two individual parallel path products**. The cost of computing products, general matrix queries, and deciding compatibility under missing values are separate questions.

**Proposition.** For every reachable pair $s\ne t$, form the set $I_{st}$ of intermediate vertices on $s$-to-$t$ paths. Take the connected components of the subgraph induced by this set after dropping orientations. If there is a direct edge, add one extra class for it. Call the resulting number $c_{st}$. The smallest number of universal path-equality queries for strict commutativity is

$$ \sum_{s\leadsto t,\ s\ne t}(c_{st}-1). $$

**Sufficiency.** Induct on the distance between endpoint indices in a topological order. Two paths sharing an internal vertex are equal by applying the induction hypothesis to their two subpaths. If internal vertices $x,y$ are adjacent, a path through both exists, by adjoining a suitable prefix and suffix to that edge. Connectivity therefore makes all paths using a given component equal. A direct edge has its own class. Choose a representative from each class and compare them along any spanning tree of classes. This takes $c_{st}-1$ comparisons.

**Necessity.** Project the proposed comparisons at $(s,t)$ to the classes just defined. If they fail to connect these classes, split them into nonempty sets $U,W$ with no tested cross-pair. Use a single real state and an absorbing state at each vertex. Label every edge on an $s$-to-$t$ path from a class in $U$ by identity. Label all other edges by the map sending every state to $\bot$. Every path in $U$ survives. Every path in $W$ dies. A path with another pair of endpoints that survives lies within the chosen interval. Any alternative between those endpoints has to stay inside the same active component because at least one endpoint is internal. Paths extending outside the interval all die. Thus every proposed comparison passes while the desired property fails. These labels are partial one-to-one maps on the real states. The argument also applies to stochastic matrices containing these deterministic examples. A strictly positive softmax family with no exact zeros is not needed for this lower bound.

**Our temporal graph.** For gaps $2,3,5$ and $n\ge6$ there are three routes of total distance five, namely $(5),(2,3),(3,2)$. Their equality costs two tests at each offset. At distance six, compare $(2,2,2)$ with $(3,3)$. These generate all relations. Replace every 5 by 2 followed by 3, commute adjacent 2s and 3s, and replace triples of 2s by pairs of 3s until fewer than three 2s remain. The number of 2s is now fixed by the total distance modulo 3, so the normal form is unique. All replacements fit in the same time interval. The corresponding lower bounds apply independently at distances 5 and 6, proving the minimum $2(n-5)+(n-6)=3n-16$.

At $n=16$ there are 38 edges, 23 independent undirected fundamental cycles, **32 required path equations**, 40 checks of the ordered DFS with different first edges, 122 total DFS checks and 10,365 parallel path pairs. An undirected spanning tree can be useful as a scoring heuristic. A single equality for each chord cannot universally certify this graph. The rank count is about the specified query model. Stronger data structures may process many equations at once.

On the complete temporal graph, sampling the DFS number of **distinct** pairs within each pair of endpoints always includes a basis. In each interval of length five every set of two distinct comparisons connects the three paths. The required comparison at length six is forced. On graphs with deleted edges, this guarantee need not survive. See [the exact probability and counterexamples](RANDOM_CHECKS.md).

For a complete three-layer graph with layer sizes $a,b,c$, the formula gives $ac(b-1)$. At $4,4,4$ this is 48. The graph has 21 fundamental cycles and no triangles.

The script `basis.py` checks 1,024 forward DAGs on five ordered vertices, including the empty graph. It compares the oracle and two minimum families on 59,049 binary labellings in total. The two families are a subset of DFS and a star of short representatives. A different star may select different soft comparisons. No universal claim about the optimal *soft* objective follows from this counting result.

## 4. Certificates for approximate path independence

Use total variation $d(p,q)=\frac12\lVert p-q\rVert_1$. Right multiplication by a stochastic matrix cannot increase TV. More precisely, $\alpha_e=\max_{i,j}d(A_e[i,:],A_e[j,:])$ is a contraction factor. Write $p-q$ as the difference of its normalized positive and negative parts times $d(p,q)$. The two propagated parts lie in the convex hull of the rows, whose diameter is bounded by $\alpha_e$. The absorbing row implies $\alpha_e=1-\min_i A_e[i,\bot]$. Every other row shares at least the minimum bottom mass with every row, and the row with least bottom mass achieves the bound against the absorbing row.

Fix $s$ and one real input row. For an edge into $v$, measure the reference defect $r_e=d(C_{su}A_e,C_{sv})$ on that row. Initialize $R_s=W_s=0$. For each reachable vertex in order, let

$$ b_e=\min(1,r_e+\alpha_e R_u),\qquad R_v=\max_{e:u\to v} b_e. $$

Then $R_v$ bounds the maximum distance of a path from its reference. A diameter bound for *any* two paths into $v$ is

$$ W_v=\min\left(1,\max\left\{\max_{e:u\to v}\alpha_e W_u,\ \max_{e\ne f\text{ into }v}(b_e+b_f)\right\}\right). $$

Use zero for an empty maximum. Paths with the same last edge use the first case. Paths with different last edges use the triangle inequality through the reference. The second case requires just the two largest entries. A lower bound is the largest observed reference defect into $v$. Both calculations use the original comparisons.

**Uniform bound and tree selection.** If every non-tree defect is at most $\epsilon$, replace every contraction by 1, remove the cap at 1 and measure in units of $\epsilon$. A tree edge adds 0 and any other edge adds 1 to the predecessor height. Choose the incoming tree edge from a predecessor of largest height. This simultaneously minimizes the propagated height and width *in this recurrence*. To see why, for $x\ge y$ the choice $(x,y+1)$ has a no-larger maximum than $(x+1,y)$ and equal sum. The largest one or two entries cannot increase after the exchange, even in the presence of other entries. The carry-over width does not depend on that choice. Both recurrences are monotone, so induction proves the assertion at all vertices. For the standard graph the worst multiplier decreases from 10 to 7. Changing the tree changes the observed defects. A smaller multiplier does not guarantee tighter data-dependent bounds for every prediction.

**Independent envelope.** For a fixed target $t$, start with $L_{tt}=U_{tt}=I$. For each predecessor $s$ use entrywise minima and maxima over outgoing edges that can reach $t$,

$$ L_{st}=\min_{e=(s,v)} A_e L_{vt},\qquad U_{st}=\max_{e=(s,v)} A_e U_{vt}. $$

Nonnegative multiplication preserves coordinate inequalities, so every path product lies in this box. On a probability row, $d(p,q)=1-\sum_j\min(p_j,q_j)=\sum_j\max(p_j,q_j)-1$. Hence $\min(1-\sum_jL_j,\sum_jU_j-1)$ is also an upper bound. The interval can be loose because different coordinates could require different paths. Combining it with the tree costs additional work.

This certificate uses TV on individual rows. The training loss averages squared Euclidean residuals, so its value cannot be inserted directly as $\epsilon$. See `certificates.py` and `certify.py`. Threshold classifications retain an unresolved region and never force a binary decision.


## 5. Missing observations and hard partial maps

A person can be present at both endpoints but missing in between. In this setting define $\bot$ as undefined. Two paths conflict when both produce real, different targets for the same detection. Comparing every other path to one chosen reference while ignoring undefined outcomes can fail. For example, the three outputs $\bot,a,b$ pass both comparisons to the first route while the last two contradict one another.

**Compatible union.** For a source $s$, initialize the partial identity at $s$ and no information at other vertices. Visit reachable vertices in topological order. For every outgoing edge, compose its partial map with the accumulated map and merge into the destination. Two different defined targets in a row reject the instance. One defined target and a missing target give the defined target. Two missing targets remain missing.

Inductively the accumulated map is the union of all compatible path maps up to that point. Extension along a fixed edge distributes over compatible union. Every populated entry has a path witness, so a merge conflict is a genuine pair of paths. If no conflict occurs, induction covers all reachable vertices. Repeat for every source. At most $K$ real detections per frame give $O(K|V|(|E|+1))$ work and $O(K|V|)$ extra space for one clip, processing only the reachable subgraph per source. The output unions are partial functions, not necessarily injections. This tests forward path compatibility. It does not enforce a globally unique identity system for every undirected walk.

In a three-layer graph consider fixed queries that test only *common-domain agreement*. Omitting any pair of middle choices for a given source and sink allows just those two paths to return distinct defined targets, with all others undefined. Disable all edges outside the selected source, two middle nodes and sink. Thus these restricted comparisons can require $ac\binom{b}{2}$ tests. A union merge is a richer operation than comparing two prescribed paths. This lower bound is specific to the common-domain query type.

## 6. Exact average squared residuals without enumerating all pairs

For a target $t$ let $N_{st}$ be the count of paths from $s$ to $t$, with $N_{tt}=1$. Condition a uniform path on its first edge $e=(s,v)$ with weight $w_e=N_{vt}/N_{st}$. Let $P$ be its random product. Store $\mu=E[P]$ and $V=E[(P-\mu)(P-\mu)^\top]$. At $t$ these are $I,0$. Working backwards gives

$$ M_e=A_e\mu_{vt},\qquad \mu_{st}=\sum_e w_e M_e, $$
$$ V_{st}=\sum_e w_e\left[A_e V_{vt} A_e^\top+(M_e-\mu_{st})(M_e-\mu_{st})^\top\right]. $$

This is the law of total covariance, with target columns contracted. The conditional cross term vanishes. For two independent paths with replacement the mean squared Frobenius difference is $2\,\mathrm{tr}(V_{st})$. Conditioning on *distinct* paths multiplies the answer by $N_{st}/(N_{st}-1)$ since equal draws contribute zero. Divide by the number of real input rows, clamped to at least one. Empty-start comparisons contribute zero. Padded and absorbing rows agree automatically.

In `exact`, average the endpoint values with weights equal to their counts in the DFS schedule. This equals the expectation of the matched-budget Monte Carlo loss at given weights. It does not make the optimization trajectories identical. In `all`, use weights $\binom{N_{st}}{2}$. Long intervals with many routes can dominate the latter. The program requires polynomially many matrix operations. The implementation pads some zero-weight branches. Counts of represented pairs are distinct from executed products.

**Categorical extension.** On the real-output block let $B=\mathbf 1\mathbf 1^\top-I$. Independent categorical outcomes from different paths disagree while both defined with row probability $pBq^\top$. To count mismatch with the absorbing state too, include its column and row in the square kernels and in $B$. The absorbing state makes the real block of a product equal to the product of real blocks. Compute $H=E[PBP^\top]$ from $H_{tt}=B$ and $H_{st}=\sum_e w_e A_e H_{vt} A_e^\top$. Removing same-path draws gives

$$ \frac{N_{st}\,\mathrm{tr}(\mu_{st} B\mu_{st}^\top)-\mathrm{tr}(H_{st})}{(N_{st}-1)\max(1,n_s)}. $$

This counts disagreements of draws and can be positive even for identical diffuse distributions. It therefore favors sharp predictions. All-null maps are degenerate solutions of every pure consistency objective here. Supervision anchors the model. See `commtrack/paths.py` and `conflict.py`.

## 7. Inferring a link using paths that exclude that link

Restrict $A$ to its observed-to-observed block and write $R_p$ for the product along path $p$. A check $(p,q)$ can provide evidence for $e$ on $p=aeb$ if $q$ omits $e$. The gradient of the Frobenius inner product with respect to that edge is

$$ \frac{\partial\,\langle R_a A_e R_b,R_q\rangle_F}{\partial A_e}
   = R_a^\top R_q R_b^\top. $$

This follows by inserting an arbitrary differential $dA_e$ into the trace and moving factors cyclically. The expression contains no $A_e$. It uses products of alternative probabilities. In a check with common edges we exclude those edges from voting for themselves. The other edges can still use evidence that has travelled through the common part. The complementary direction swaps $p,q$. See `votes.py` for the direct definition and `tests/test_votes.py` for finite differences.

Let $V_e$ be the mean of the eligible contributions for $e$, zero if none are available. With $P$ the original predicted row including bottom, form

$$ P'_{i,:}=\frac{P_{i,:}+\beta [V_{i,:},0]}{1+\beta\sum_j V_{ij}}. $$

The result is a probability row by nonnegativity and normalization. It is unchanged when no evidence survives. The transpose operation is justified by the derivative, without an assumption of invertibility. This score is heuristic. Path votes can be highly correlated, and the contribution of an edge elsewhere in the computation can be statistically dependent on the scored edge through shared detections. This is a single offline correction, with no guarantee of exact commutativity, global optimality or calibrated posteriors.

The common assignment step maximizes the sum of $P'_{ij}-\tau$ over partial one-to-one matches. Adding one zero-profit dummy per source permits independent rejection. Count $2\,TP/(\#\mathrm{predicted}+\#\mathrm{true})$. A wrong target costs both a false positive and a false negative.

**Generic tree factorization.** For a tree check $(Cp,Cq)$ with shared prefix $C$, the two remaining branches share no edges. The gradients for the branch edges can be computed from $\langle R_p, (R_C^\top R_C)R_q\rangle_F$. Holding $C$ fixed omits self-votes on the prefix. For identical split paths, sum the Gram matrices $R_C^\top R_C$ before doing the branch calculations, retaining the original vote count as denominator. This preserves contexts that would be lost by simply deleting shared prefixes. `fast_votes.py` also provides a reverse accumulation implementation that subtracts the extra adjoints at the last shared prefix. Both use tree checks. A general pair of MC paths can reconverge and share later edges, and uses the direct algorithm instead.

## 8. Linear work for the original squared loss on a fixed lag graph

**Graph and assumptions.** Put frames at $0,\dots,n-1$. Fix a nonempty finite set of positive integer gaps $S$, independent of $n$. Include *every* feasible edge $u\to u+h$ with $h\in S$, and order neighbours by increasing gap. Matrix labels can vary arbitrarily with the edge and the clip. We require no stationarity of the learned operators. Let $m=\min S$.

**Claim.** All non-tree comparisons from the original all-source DFS can be grouped into finitely many comparison templates translated in time. Their original mean squared loss and every original branch vote can be computed in $O_S(n)$ dense matrix products. The resulting loss has the same derivative with respect to the free prediction parameters as direct evaluation, in exact arithmetic. This claim concerns the evaluation schedule on this family. It is separate from general graph lower bounds.

### 8.1 Factor the ordered DFS paths

Let $H$ be the additive semigroup generated by $S$, including zero. On this DAG the first DFS path to a reachable displacement $d$ is its lexicographically first gap word $T(d)$. Indeed, DFS exhausts each branch before the next. An earlier visit to a merged vertex has already expanded its descendants in the same order. Equivalently, the path starts with the smallest feasible $h$ for which $d-h\in H$ and continues with $T(d-h)$. The empty word is $T(0)$.

For a displacement $d$ and a possible last gap $h$, compare $T(d)$ with $T(d-h)h$. Ignore identical words. If $d-m$ and $d-h-m$ both lie in $H$, both words start with $m$. Remove this shared first gap and repeat. The stopping displacement $d_0$ satisfies

$$ d_0\in B\ \cup\ (B+S),\qquad B=\{a\in H:\ a-m\notin H\}. $$

The set $B$ has one member in every reachable residue class modulo $m$. If two different members had the same residue, the larger could subtract $m$ and stay in $H$. Hence $|B|\le m$ and all core word lengths are bounded in terms of $S$. The argument also covers gaps having a nontrivial common divisor.

Conversely, for a surviving core pair $(p,q)$ of total length in frames $d_0$, every translate with split frame $i$, $0\le i<n-d_0$, has exactly the prefixed copies $m^j p,m^j q$ starting at $i-jm$ for $0\le j\le\lfloor i/m\rfloor$. Prepending $m$ is always the first feasible choice for both words. The decomposition is unique by removing the maximum common run of minimum gaps. This gives a bijection, preserving multiplicities and sources. A core pair can still share a prefix consisting of larger gaps.

For $S=\{2,3,5\}$, write words as tuples of frame increments.

| Total gap | Left word | Right word |
|---|---|---|
| 5 | $(2,3)$ | $(3,2)$ |
| 5 | $(2,3)$ | $(5)$ |
| 6 | $(2,2,2)$ | $(3,3)$ |
| 8 | $(2,2,2,2)$ | $(3,5)$ |

At 16 frames these give 40 translated core checks and 122 checks after restoring all prefixes. They differ from the 32 minimum checks. The gap-8 equality is redundant for exact consistency but contributes a nonzero soft signal in general.

### 8.2 Evaluate all shifted losses by Gram sums

Write $F_i$ for the real-to-real block of the transition from $i-m$ to $i$. Let $C_{s,i}$ be the product of real blocks along the repeated $m$ prefix from $s$ to $i$, with $C_{i,i}=I$. For the loss define $D_i=I/\max(1,n_i)$, where $n_i$ is the number of real detections. Set

$$ W_i=\sum_{j=0}^{\lfloor i/m\rfloor}
 C_{i-jm,i}^\top D_{i-jm} C_{i-jm,i}
 =D_i+F_i^\top W_{i-m}F_i. $$

For $i<m$ keep only $D_i$. For a core pair shifted to frame $i$ let $\Delta_i$ be the difference of the two full products with the final absorbing *row* removed, retaining the absorbing column. The contribution of all prefixed copies is

$$ \sum_j \frac{\lVert C_{i-jm,i}\Delta_i\rVert_F^2}{\max(1,n_{i-jm})}
 = \mathrm{tr}(\Delta_i^\top W_i\Delta_i). $$

The absorbing row of the full difference is zero, justifying real prefix blocks. A padded start row has zero difference, also for the empty prefix. Sum over core pairs and positions and divide by the original number of comparisons and the batch size. Automatic differentiation must flow through $W_i$ as well as the core products. Dropping the $W_i$ gradient would change training.

### 8.3 Reuse the recurrence for votes

For inference use $D_i=I$. The gradient for a branch edge on the core path $p=aeb$ is $R_a^\top W_i R_q R_b^\top$. Skip any edge also in $q$. The lifted prefix only contributes through $W_i$ because both original paths share it. Add $1+\lfloor i/m\rfloor$ to the denominator for every eligible branch edge at each position. This is an algebraic reordering of the original votes. It does not discard any check.

### 8.4 Cost, parallel depth and boundaries

For each fixed $S$ there are a constant number of bounded-length templates and $O(n)$ positions. Each update of $W_i$ uses two dense products. The serial recurrence runs independently along residues modulo $m$. The affine actions $X\mapsto D+A^\top X A$ also compose associatively. Applying $(A,D)$ and then $(B,E)$ gives $(AB,E+B^\top D B)$. A work-efficient parallel prefix scan therefore has $O_S(n)$ matrix products with $O(\log n)$ sequential levels. The provided implementation stores $O_S(n K^2)$ values per clip before backend-specific buffers. Each dense product costs $O(K^3)$ with ordinary multiplication. Constants depend on the gaps. If gaps grow with the horizon or arbitrary edges are deleted, these bounds do not follow.

Use `lag_plan.py`, `lag_loss.py` and `tests/test_lags.py`. Paths, gradients and re-scored matrices are compared against independently evaluated explicit products. Timing includes forward and backward propagation of the loss, excluding GNN evaluation and plan construction. Floating-point associativity is approximate. Empirical equality on a benchmark is reported with numerical errors.

The grouping and validation here are project derivations. Priority over the literature has not been established. For related approaches see [Path-Invariant Map Networks](https://arxiv.org/abs/1812.11647), [Lu et al. on path consistency for tracking](https://arxiv.org/abs/2404.05136), [Wang et al. on multi-graph matching by paths](https://pubmed.ncbi.nlm.nih.gov/32340936/) and [Hu et al. on consistent multi-object matching](https://openaccess.thecvf.com/content_cvpr_2018/papers/Hu_Distributable_Consistent_Multi-Object_CVPR_2018_paper.pdf). None of the experimental baselines is a full implementation of those systems.


## 9. Further algorithms and independent checks

- [COVER.md](COVER.md) proves that a small collection of DFS trees can *generate* all split comparisons by changing the start of the test to the lowest common ancestor. Each tree can restore the entire original objective with a Gram recurrence and a unique owner per source. This also explains the paired 40-check study on real predictions.
- [FRONTIER.md](FRONTIER.md) covers arbitrary deleted edges, a width-dependent dynamic program, the forward QR diagnostic and a separate fork test for hard maps.
- [The mathematical supplement](output/pdf/All_source_path_losses.pdf) includes the full statements, proofs and operation models. The [course report](output/pdf/Path_consistency_for_object_association.pdf) places the results in the empirical study.
- [training_bench.py](training_bench.py) measures the complete update including the network, supervised loss, path penalty, differentiation, clipping and AdamW. This complements the loss-only timings above. Neither benchmark includes data preparation or validation.
