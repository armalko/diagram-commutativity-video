# Does the advantage of starting at the split transfer to new videos?

**Yes in pooled link F1 on this test.** With a fixed model and the same 40 pairs of branches, the two starting frames scored 70.842% and the split points scored 71.244%. The difference computed before rounding was **+0.401 percentage points**. Five of seven videos improved. This tests where to compare paths. It cannot establish that one exact family or one tracking system is optimal.

![The seven scene differences and the pooled estimate](artifacts/figures/12-mot15-holdout.png)

The numbers beside the video names count reference links. Each per-video bar averages the three paired model effects. The diamond pools counts within each model before taking the mean change. The 95% interval is from the prespecified paired bootstrap.

## What was known at each stage

1. MOT17 and MOT20 revealed an advantage for evaluating the branches after removing the common prefix. That comparison was exploratory. At this stage we had also examined the MOT15 archive layout, annotations format, score ranges and sequence metadata.
2. Before any MOT15 predictions we wrote [the evaluation protocol](holdout_protocol.md). This was an internal plan. There was no external preregistration. The [MOT15](https://motchallenge.net/data/MOT15/) and [MOT17](https://motchallenge.net/data/MOT17/) catalogs and the two archives show four exact matches on video length, frame rate, width and height, with matching scene descriptions. We removed all four suspected overlaps before scoring. [The metadata record](results/holdout/screen.json) names all exclusions and the hash of the protocol.
3. The evaluation used 125 nonoverlapping 16-frame clips across seven public training videos. There were 11,331 detections, including 3,873 without a matched annotation and 15,069 reference links on the specified frame pairs. The frozen network was trained solely on MOT17. It uses geometry and the differences of detector confidences. We set the latter feature to a constant on MOT15 because the detector score range differs. Unassigned detections receive singleton labels. None of these identities enter the network.
4. The vote weight of 2, rejection cost of 0.35 and partial assignment rule were fixed. Both schedules include exactly 175 eligible contributions, with the same number on each edge. Per-edge running time still differs. See [the construction and proof](COVER.md). The other methods and subgroup analyses are secondary.
5. After seeing the results, we tabulated changes in correct and incorrect links and enumerated the exact bootstrap distribution. These additional analyses are labelled separately below.

## Performance and uncertainty

| Matching rule | Link micro-F1 |
|---|---:|
| Supervised GNN alone | 69.922% |
| Undirected forest with transpose walks | 70.744% |
| Two initial frames, 40 comparisons | 70.842% |
| Original all-source DFS, 122 comparisons | 71.114% |
| Random pairs with split endpoint quotas, 40 comparisons | 71.133% |
| Start at each split, 40 comparisons | 71.244% |
| Height tree, 122 comparisons | 71.307% |

**Fixed primary contrast.** The split advantage over the two starts was +0.486, +0.346 and +0.373 percentage points at seeds 11, 23 and 47. For each model we pooled counts and then computed F1. In each of 20,000 draws we independently resampled videos and seeds with replacement and used those same indices for both methods. The central 95% interval was **[+0.052, +0.971] pp**. Resampling videos alone gave [+0.074, +0.931] pp. With seven videos and three models, both intervals are conditional on a very small empirical population.

**Sensitivity.** The change ranged from +0.198 to +0.709 pp when leaving out each video in turn. Giving each video equal weight, the mean difference was +0.167 pp. Omitting both ETH videos gave +0.233 pp. On rows not reached by either root under the GNN's hard predictions, pooled F1 changed from 47.913% to 48.860%, a gain of 0.946 pp. This subset is defined by the baseline model. Soft products can still send mass there.

**Additional check of the intervals.** For each multiset of $k$ sampled indices, give its histogram $a$ weight $k!/\prod_i a_i!$. There are only 1,716 video histograms and ten seed histograms. Evaluating their Cartesian product covers all $7^7 3^3=22,235,661$ ordered resamples. The resulting discrete percentile interval is [+0.055, +0.962] pp. For the stricter five-video subset the analogous interval is [−0.006, +0.759] pp. The estimate remains positive, but the latter interval includes zero. A diagnostic resampling four source families (ETH, KITTI, PETS, TUD) gives [+0.176, +0.873] pp. Such a small number of families cannot justify a broad population claim.

### What happened on the two negative videos?

The following net differences sum the counts across all three models on the same clips. They are repeated decisions on shared data. These totals are useful for accounting and do not represent independent trials.

| Video | Clips | Reference links per seed | Net correct | Net false | F1 change (pp) |
|---|---:|---:|---:|---:|---:|
| ETH-Bahnhof | 31 | 3,349 | +220 | +39 | +1.057 |
| ETH-Sunnyday | 11 | 694 | +6 | +31 | −0.384 |
| KITTI-13 | 21 | 743 | +29 | +51 | +0.418 |
| KITTI-17 | 9 | 852 | +41 | −6 | +0.958 |
| PETS09-S2L1 | 49 | 8,940 | +125 | +47 | +0.197 |
| TUD-Campus | 1 | 63 | −2 | +5 | −1.197 |
| TUD-Stadtmitte | 3 | 428 | +1 | −3 | +0.121 |

ETH-Sunnyday shows the cost of accepting more links when most of the net increase consists of mistakes. TUD-Campus contributes just one clip. The negative result there is large on a percentage scale even though relatively few decisions changed. PETS09-S2L1 supplies 59% of all reference links. The table and the leave-one-video-out check show why the weighting matters.

## A separate question about how the score changes

A nonnegative vector of votes can be written as its total mass times the conditional distribution of its target. A common prefix can affect both. We swapped these two quantities row by row between the two schemes, then recomputed normalization, one-to-one assignment and F1. A requested zero mass gives a zero vector. When one arm supplies zero mass, both positive-mass versions use the other arm's target distribution. This shared convention assigns support changes to mass.

Let $A$ be the score with two initial frames and $D$ the score at the split. $B$ uses rooted target proportions with split mass. $C$ uses split proportions with rooted mass. The last two columns below average the two possible orders of the changes. They sum exactly to $D-A$ before rounding.

| Data | Change in target proportions at rooted mass $C-A$ | At split mass $D-B$ | Mean mass contribution | Mean target contribution |
|---|---:|---:|---:|---:|
| MOT15 | +0.146 | +0.222 | +0.218 | +0.184 |
| MOT17 | +0.128 | +0.490 | −0.014 | +0.309 |
| MOT20 | +0.136 | +0.488 | +0.076 | +0.312 |

All numbers are percentage points of link F1. Switching the target proportions helps at both matched masses. Different total vote strengths alone cannot explain these changes under this particular intervention. The assignment couples rows, and this arithmetic decomposition does not identify a causal effect of visibility.

## Reproduction

- Run `python reproduce.py holdout` to rescore the three existing sets of videos with the archived networks. It fetches any missing numerical source archives and writes results to `replication/holdout`.
- Run `python holdout_stats.py --check` for offline recalculation from the saved clips. The checker also compares every shared arm and mask to the previous MOT17 and MOT20 run.
- The two separate training runs produced identical follow-up tables. See [the comparison record](results/replication_check.json), [primary result](results/holdout/primary.json), [all methods](results/holdout/summary.csv), [scene deltas](results/holdout/scenes.csv), [link counts](results/holdout/changes.csv), [intervals](results/holdout/sensitivity.json) and [mass swaps](results/holdout/components.csv).

This is a frozen offline link evaluation against a proxy built from public training annotations. There is no official test submission, per-pixel tracker or whole-trajectory result for this additional sample. Credits and data terms are in the [README](README.md).
