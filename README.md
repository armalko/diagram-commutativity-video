# Diagram commutativity for video tracking

**Artem Malko** · AI Through the Lens of Mathematics · Course project

When a pedestrian disappears behind someone else, a tracker may assign a new identity when they return. Can several routes through nearby frames help the tracker recover the original identity?

[**Read the 16-page report**](study/output/pdf/Path_consistency_for_object_association.pdf) · [Mathematical supplement](study/output/pdf/All_source_path_losses.pdf) · [Six-frame example](lu_transfer/README.md) · [Verification script](verify.py)

![Three views of a pedestrian in MOT17-11. The original tracker assigns ID 41 on reappearance. The eight-path correction keeps ID 34.](lu_transfer/Occlusion_Example.png)

*Selected example from [MOTChallenge, MOT17-11](https://motchallenge.net/data/MOT17/), originally introduced in MOT16. Cropped frames with tracking annotations and measured scores, [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The tracker makes the decision at frame 722. The right image shows the person more clearly at frame 730. [Decision trace](lu_transfer/trace.json) · [Frame-level evidence](lu_transfer/example.csv)*

## Check the results in a minute

From the repository root, run the following command with Python 3.10 or later. It uses only the standard library and the records in this repository.

```sh
python3 verify.py
```

The script counts path comparisons, recalculates link F1 from per-seed counts and checks the pooled IDF1 and identity switches for all 20 rows of the tracker comparison. It works offline without a GPU, model loading or dataset downloads. For a full rerun, see the [GNN instructions](study/README.md#quick-start) and the [tracker instructions](lu_transfer/REPRODUCE.md).

## What the algorithm contributes

A vertex represents a video frame. An edge carries a matrix of probabilities for matching detections, including the option that no match exists. Following a path multiplies these matrices. Two paths with the same endpoints can disagree about the identity of the same person.

A pedestrian who enters halfway through a clip may be unreachable from the first frame. A check starting only there can miss the error. [Algorithm 6 of Malko and Spiridonov (2025)](https://arxiv.org/abs/2509.11331) runs depth-first search (DFS) from every possible start. Each search keeps the first path to each vertex and compares later arrivals with that reference.

| Frame graph | All pairs of paths with shared endpoints | DFS comparisons | Pairs that split immediately |
| --- | ---: | ---: | ---: |
| 16 frames with jumps of 2, 3 and 5 | 10,365 | 122 | 40 |
| 6 frames around an occlusion | 80 | 15 | 8 |

The paper gives a test for exact path agreement. The project uses the selected paths as evidence for **noisy predictions**. To score one link, we build alternative routes that omit that link, average their votes and update the model’s probabilities before assignment. The six-frame example is small enough to enumerate by hand. The search provides a general procedure for other graphs. Exact agreement alone cannot guarantee correct identities.

[DFS implementation](study/check_graphs.py) · [Why common prefixes matter](study/COVER.md) · [A counterexample in MOT17](study/results/tables/root_witness.json) · [Derivation of the eight votes](lu_transfer/README.md#why-80-path-pairs-become-15-checks-and-eight-votes)

## 1. Matching individual detections

The first study uses a small graph neural network (GNN) that sees box geometry and detector confidence. Its **link F1** measures individual associations between frames. Differences below use unrounded results and are in percentage points.

| Experiment | Reference | Alternative | Change |
| --- | ---: | ---: | ---: |
| Synthetic training, DFS penalty vs. matched random penalty | 86.938 | 86.920 | −0.018 |
| MOT20, frozen GNN with and without DFS votes | 86.082 | 87.186 | +1.104 |
| MOT20, 40 checks starting at the split vs. two early frames | 86.947 | 87.335 | +0.388 |
| MOT15, same fixed comparison on seven further videos | 70.842 | 71.244 | +0.401 |

The planned training experiment showed no accuracy gain over the random control. The improvement came at inference with the trained weights frozen. On MOT15, five of seven videos improved. The paired 95% interval was +0.052 to +0.971 points. The small GNN’s own trajectory assembly showed no reliable improvement.

[Training comparisons](study/results/tables/ten_seeds.csv) · [MOT20 votes](study/results/tables/votes_summary.csv) · [Matched comparisons](study/results/holdout/summary.csv) · [MOT15 protocol and sensitivity](study/HOLDOUT.md) · [Full study](study/)

## 2. Transfer to a published tracker

We tested whether the idea also helps [Lu et al., CVPR 2024](https://github.com/amazon-science/path-consistency) preserve identities over complete trajectories. We kept their checkpoint, Tracktor++ detections, motion model, matching thresholds and postprocessing fixed. We modified the association probabilities just before matching.

| MOT17 train, pooled with TrackEval | IDF1 ↑ | HOTA ↑ | MOTA ↑ | ID switches ↓ |
| --- | ---: | ---: | ---: | ---: |
| Unmodified tracker, our run | 69.242 | 62.317 | 64.826 | 498 |
| Original 16-frame voting rule | 69.224 | 62.300 | 64.818 | 499 |
| Two local alternatives | 69.476 | 62.407 | 64.837 | 498 |
| Eight alternatives with a no-match vote | **69.632** | **62.504** | 64.830 | **479** |

**The exploratory eight-path variant improved IDF1 by 0.389 points and produced 19 fewer ID switches.** IDF1 measures identity agreement across trajectories. The gain appeared on six of seven videos. A control that changed only the probability of any match recovered 0.333 points of IDF1.

The prespecified transfer rule lost 0.019 points. We developed the eight-path rule after seeing these results. It uses up to four future frames. The seven training videos include 5,316 distinct frames, each evaluated under three detector settings. Our baseline differs from the authors’ archived predictions, so all reported gains compare paired runs of the same local pipeline. The study does not establish a hidden-test ranking or a general advantage of eight paths over two.

[Method and limitations](lu_transfer/) · [Experiment history](lu_transfer/PROTOCOL.md) · [All 20 conditions](lu_transfer/comparison.csv) · [Per-video counts](lu_transfer/scores/) · [Scoring code](lu_transfer/score.py)

## Reproduction and credits

- [Study guide](study/README.md) maps each claim to code, protocols and output files. It includes the training runs, timing experiments and the archived GNN checkpoints.
- [Tracker guide](lu_transfer/REPRODUCE.md) specifies the external model, data checksums, evaluation code and commands. The external weights and raw video archives remain with their providers.
- [Project record](study/TEAM.md) describes the project contribution, computational assistance and experimental challenges. [Data credits](DATA.md) document the sources and reuse terms.

The project builds on Artem Malko and Igor Spiridonov, [*Tight complexity bounds for diagram commutativity verification*](https://arxiv.org/abs/2509.11331), and Z. Lu et al., [*Self-Supervised Multi-Object Tracking with Path Consistency*](https://arxiv.org/abs/2404.05136), CVPR 2024. The mathematical supplement is a working draft.
