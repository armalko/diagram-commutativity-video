# Research brief · Path consistency after occlusion

**Question.** When a pedestrian returns after an occlusion, can a small set of alternative routes through nearby frames help a frozen tracker decide whether to reconnect the track? How much comes from the choice of paths, how much from estimating the probability of any match, and how much from seeing four more frames?

**Starting point.** [Course project](README.md) at [41ff87b](https://github.com/armalko/diagram-commutativity-video/tree/41ff87b1d29fdca0be7ee03f4497b55a92113e1e). The MOT17 result is exploratory. The next study should try to disprove its simplest explanations before expanding the method. A well-supported negative result is useful.

## Start here

1. **Use `research/path-consistency` for all new research.** Keep `main` and `master` untouched. Check the remote, current branch and working tree first. Resume the research branch if it exists. Otherwise create it from the revision containing this brief. Preserve unrelated work. Never force-push or merge into the default branch.
2. Run the offline audit below. Read [the tracker experiment](lu_transfer/README.md), [its chronological protocol](lu_transfer/PROTOCOL.md) and [the full results](lu_transfer/comparison.csv). The cloud checkout has the stored scores. It does not contain the original videos, Lu weights or the local feature cache.
3. Before evaluating new scenes, commit the protocol in `research/PROTOCOL.md` on the research branch. Record the split, checkpoint, exclusions, methods, parameter choices, primary comparison, uncertainty calculation and a sampling plan. Use a separate output directory for each run. The existing scoring and summary commands overwrite tracked files when run in place. Existing course tables are the reference record.
4. Keep a small progress file at `research/STATUS.md` with completed steps, commands, current experiment IDs, remaining work and the next safe command. Check it on resumption to avoid repeating paid jobs. Keep private billing details outside this public repository.

From the repository root, with Python 3.10+ (3.12 recommended), no packages or GPU required:

```sh
git status --short --branch
git branch --show-current
python3 --version
python3 verify.py
```

Expected counts for all path pairs, DFS comparisons and retained checks are `80 / 15 / 8` and `10,365 / 122 / 40`. Look for a gain of 0.389 IDF1 points and 498 → 479 switches. The audit checks stored results. A fresh forward pass needs the [external inputs and pinned revisions](lu_transfer/REPRODUCE.md). For the GNN tests, install [requirements.txt](requirements.txt) in a fresh environment and run `python -m pytest -q` at the root. See [data credits](DATA.md) before handling any dataset.

## Evidence to preserve

### Whole trajectories with a frozen tracker

We changed the probabilities **after inference and before assignment** in [Lu et al., CVPR 2024](https://arxiv.org/abs/2404.05136). The MOT17 checkpoint `net-37500.pth`, Tracktor++ detections, motion model, thresholds, filtering and interpolation stayed fixed. There was no retraining and no extra training loss in this experiment.

| MOT17 train | IDF1 | Change vs. local base, points | HOTA | ID switches |
| --- | ---: | ---: | ---: | ---: |
| Authors' archived tracks, `release` | 69.041 | −0.202 | 62.122 | 544 |
| Paired baseline, `base` | 69.242 | 0 | 62.317 | 498 |
| Prespecified 16-frame rule, `split235` | 69.224 | −0.019 | 62.300 | 499 |
| Two local paths, `revlocal` | 69.476 | +0.233 | 62.407 | 498 |
| Eight paths, `revbridge` | 69.632 | +0.389 | 62.504 | 479 |
| Only probability of any match, `revbridge_mass` | 69.575 | +0.333 | 62.459 | 486 |
| Only conditional identity, `revbridge_identity` | 69.284 | +0.041 | 62.359 | 498 |

Changes use unrounded scores. The difference between the archive and our baseline remains unexplained. Compare paired local runs. The 21 detector–video combinations cover **seven videos**, 5,316 distinct frames. All seven are development data. We chose the eight-path rule after inspecting earlier results here. It improved six videos. It has up to four frames of lookahead, about 133 ms at 30 fps before computation. There is no hidden-test result or SOTA claim.

Eight paths exceeded two by 0.156 points. The descriptive paired video bootstrap range of −0.099 to +0.644 includes zero. Against the full eight-path update, the mass-only version trailed by just 0.056 points. Omitting MOT17-11 changes the full-minus-mass difference to −0.001 while full-minus-base remains +0.324. Recompute these from [pooled identity counts](lu_transfer/scores/) by dropping all three detector rows for that scene. Both components use the same paths and their effects need not add. A simple calibration control without path products is still missing.

**Example.** In [MOT17-11-DPM](lu_transfer/Occlusion_Example.png), pedestrian 39 has 34 intervening frames without a detection between 687 and 722. At the 0.300 cutoff, the original tracker scores 0.009, two alternatives score 0.128 and eight score 0.452. The latter keeps ID 34 instead of starting ID 41. Both runs still have 14 switches on this sequence. Use the [trace](lu_transfer/trace.json) to explain one decision.

### Individual links with a small GNN

[The separate GNN study](study/README.md) used geometry and confidence. Its link F1 measures detection pairs. Do not pool it with trajectory IDF1.

- The DFS training penalty reduced a held-out consistency residual by 37.3% relative to supervision alone. It did not improve link F1 over matched random checks across ten paired seeds (−0.018 points).
- Frozen inference with DFS votes improved MOT20 link F1 from 86.082 to 87.186. In a separate matched comparison on [seven further MOT15 videos](study/HOLDOUT.md), starting comparisons where paths diverge gained 0.401 points over two early starts. The GNN's own whole-track evaluation was inconclusive.
- The [mathematical draft](study/paper/All_source_path_losses.tex) studies an **aggregate squared loss and its gradient** on ordered DAGs. At fixed matrix dimension and frontier width the arithmetic cost is linear in graph length. The specialized fixed-lag implementation reduced a 128-frame training update from 58.65 to 17.04 ms on one Apple M5 Pro GPU. Direct evaluation was faster at 16 frames. This timing concerns training, separate from Lu inference. [Benchmarks](study/results/tables/training_timing.csv) · [Algorithms](study/FRONTIER.md).

## What the algorithm does

[Algorithm 6 of Malko and Spiridonov](https://arxiv.org/abs/2509.11331) starts DFS at each source. Each search stores the first path to every reachable vertex and compares subsequent incoming extensions against it. A person entering late may be outside the image of every earlier path. With noninvertible maps, equality after a common prefix can hide disagreement on that person. The project retains comparisons that diverge immediately. See [theory and counterexamples](study/THEORY.md), [matched controls](study/COVER.md) and [random-check analysis](study/RANDOM_CHECKS.md).

- On 16 frames with jumps 2, 3 and 5, there are 10,365 parallel path pairs, 122 DFS comparisons and 40 that diverge immediately. The exact minimum in the stated fixed equality-query model is 32. Random checks matched by endpoint quotas also certify exact agreement on this particular graph.
- For a candidate link from frame $s$ to $t$, use the chains $(s-4,s-2,s)$ and $(t,t+2,t+4)$ with all nine forward cross-gap edges. Six vertices and 13 edges give 80 parallel pairs, 15 DFS comparisons and eight retained comparisons. These eight can be listed by hand. Identical lists must give identical votes. This graph alone cannot establish an advantage from DFS.

**From checks to votes.** For gaps $5 \le t-s \le 39$ with full context, leave the central edge out of its own estimate. One alternative follows $s \to s-2 \to t+2 \to t$. Use learned reverse transitions on backward legs. They need not invert the forward matrices. Let $A$ contain only probabilities assigned to real boxes, with padding excluded. Compose the legs and restore the missing probability in column zero:

$$
W = A_{s,s-2} A_{s-2,t+2} A_{t+2,t}, \qquad
q_i = \left(1-\sum_j W_{ij}, W_{i,:}\right).
$$

Average the eight distributions to obtain $Q$ and apply $P'=(P+2Q)/3$ in each direction. An entirely empty vote block leaves the scores unchanged. [Path construction](lu_transfer/bridge.py) · [Row updates](lu_transfer/transfer.py) · [Tracker replay](lu_transfer/replay.py).

**Central ambiguity.** A person can be present at both endpoints but missing at an intermediate frame. A path can lose probability even when the direct match is correct. If each step has conditional survival 0.95, five steps retain only $0.95^5 \approx 0.774$. Test for length bias and shared-edge dependence. Exact consistency alone gives no guarantee of correct identities.

## The first independent experiment

**Primary question.** Does the frozen `revbridge` rule improve pooled IDF1 over the same unmodified tracker on unseen videos? Freeze the rule above, preserve both directions, and keep all candidate boxes, weights and downstream tracker settings paired. Treat superiority over a control with equal future access as a separate claim.

1. **Check data access before renting compute.** Start with [PersonPath22](https://amazon-science.github.io/tracking-dataset/personpath22.html) and [the authors' release](https://github.com/amazon-science/path-consistency#pretrained-model). Verify the actual checkpoint, FCOS detections, frame sources, annotations, licenses, available storage and evaluation dependencies. The dataset describes 236 videos. The [pinned Lu split](https://github.com/amazon-science/path-consistency/blob/f4b7d26d91bf06dab119e0b57373f54049913f86/src/utils/video_names.py) lists 137 train and 98 test IDs. Record the exact manifest and exclusions. Screen for overlap with earlier development scenes.
2. **Use the native PersonPath pipeline.** Follow [inference_personpath.py](https://github.com/amazon-science/path-consistency/blob/f4b7d26d91bf06dab119e0b57373f54049913f86/src/inference_personpath.py). Insert the correction after `_simplify_model_outputs` and before `tracker.track_video`. Preserve the PersonPath filters and evaluator. The existing MOT17 wrapper hardcodes a different checkpoint, paths, filters and interpolation. The upstream preprocessing script mixes `data/personpath/` and `data/personpath22/`. Its frame extractor has a blank input path. Resolve these in a documented adapter. Ensure annotation IDs never enter prediction features.
3. **Validate on training scenes only.** Compare an unchanged replay with native inference before judging any correction. Check indexing, null and padding, empty frames, boundaries, both directions, nonnegative normalized rows and exclusion of the held-out edge. Validate cached probabilities against dense forward passes. The current [MOT17 encoder](lu_transfer/encode.py) uses CPU tensors and [voting](lu_transfer/bridge.py) uses NumPy. Profile before paying for GPU time.
4. **Lock the evaluation.** Fit or choose controls only on development data. If the whole test split is infeasible, select a deterministic subset before scoring, save its ordered IDs and label the result a pilot. Log failures and common coverage. Never substitute a different test subset after seeing scores.

| Comparison | Explanation it tests |
| --- | --- |
| Paired original tracker vs. frozen eight paths | Overall benefit including future information |
| Threshold adjustment and a calibrated probability of any match using gap, null score, entropy, confidence and motion | Whether direct scores already explain the gain |
| A smoother with access through $t+4$ using neighboring scores without path composition | Whether the extra frames suffice |
| Two local paths, one highest-confidence path, eight paths, mass-only and identity-only | How much depends on path count and which probability changes |
| Matched random, shortest and confidence-ranked routes vs. the proposed selection on irregular graphs | Whether graph structure helps at equal cost |

For calibration, define a positive as a source with a valid same-ID target detection under a fixed annotation-matching rule. Specify treatment of distractors, unmatched boxes and ignored regions. Evaluate held-out Brier score and reliability by gap as well as trajectory metrics. Preserve the conditional identity ranking in mass-only controls. Report any extra supervision used.

**Analysis.** Pool IDTP, IDFP and IDFN before computing IDF1. Resample whole paired videos, keeping detector versions together. Publish per-video effects, 95% intervals, leave-one-video-out sensitivity, ID switches, runtime, peak memory and buffering. Add HOTA and AssA where the dataset evaluator supports them. Separate restored identities from false reconnections. Report all tested variants and effect sizes, including regressions.

## The algorithmic question

Can a small budget of comparisons on an irregular graph predict which associations are worth correcting? Test missing edges, new arrivals, reappearance and shared noisy edges. Use explicit enumeration on small graphs as an oracle. Scale to 16, 32, 64 and 128 frames. Match endpoint access, future frames, matrix products and measured latency where feasible. Distinguish work saved by caching from any improvement in route selection.

For a theoretical contribution, start with the existing total-variation bounds in [Section 4](study/THEORY.md#4-certificates-for-approximate-path-independence). Study how a budgeted choice of checks affects the worst-case disagreement bound, or derive a correction rule that accounts for path survival and correlated votes. State assumptions and look for small counterexamples. A bound on disagreement needs an additional statistical argument to imply accuracy. Compare with [Zhang et al., CVPR 2019](https://arxiv.org/abs/1812.11647) on path-invariance bases, [Jiang et al., TPAMI](https://pubmed.ncbi.nlm.nih.gov/32340936/) on choosing composition paths, and [Lu et al.](https://arxiv.org/abs/2404.05136) on learning with path consistency. Update the literature review before claiming novelty.

## Decisions and handoff

- **If the gain survives calibration and matched lookahead**, test a second compatible tracker and analyze occlusion length. This would strengthen the computer vision case.
- **If calibration ties the method**, report that outcome. Test whether path evidence improves match probability at equal supervision or costs less to compute. If eight paths tie two, prefer the cheaper rule unless a larger graph changes that conclusion.
- **If external data or GPU access fails**, continue with stored counts, graph oracles, synthetic missingness, proof checks and CPU benchmarks. Identify the missing evidence explicitly. These checks cannot establish independent tracking performance.
- **Before ending**, leave a reproducible protocol, run manifest, scripts, tests, raw per-scene counts, summary tables and a concise English research note under `research/`. Link claims to files and commands. Separate measured results, conjectures and proposed experiments. Give a critical assessment of a vision submission versus a broader ML contribution. For a NeurIPS draft, emphasize a general result that survives these controls. For a CVPR draft, emphasize an independently verified effect on trajectories. If the evidence falls short, specify the next decisive test.

Remote compute requires a separate spending authorization in the active task. Use a bounded job with a verifiable shutdown mechanism, store results outside the worker, release only resources created for this run and confirm shutdown. Keep credentials, private usage records, raw video and external weights out of Git. Do not submit benchmark results, papers or external messages as part of a research run.
