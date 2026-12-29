# GNN experiments on matching people across video frames

**Artem Malko · AI Through the Lens of Mathematics**

When matching detections across time, a new arrival can be invisible to every path from the first frame. Can commutativity checks uncover such errors, and do they help a GNN match people?

- [Read the course report](output/pdf/Path_consistency_for_object_association.pdf) for the original hypothesis, data, results, limitations and project record.
- [Open the offline demo](artifacts/demo/crossing.html) in a browser. It starts with a real MOT17 error. The other tabs show successful and harmful votes and conflicts hidden by missing detections.
- [Explore the pretrained tracker extension](../lu_transfer/README.md) for the trajectory results on MOT17 and the six-frame example.
- [Read the mathematical supplement](output/pdf/All_source_path_losses.pdf) for the proofs. It is a working draft for independent review.
- [Project record and challenges](TEAM.md) · [Repository overview](../README.md)

## Results at a glance

Link micro-F1 is $2TP/(\mathrm{predicted}+\mathrm{true})$. Counts are pooled within a seed and the F1 values are averaged over seeds. A change in pp is a percentage-point difference. The units are links between detections on specified time edges. Whole tracks are evaluated separately.

| Experiment | Baseline | Alternative | Change |
|---|---:|---:|---:|
| Synthetic training, 10 paired seeds | Random checks 86.938% | All-source DFS 86.920% | −0.018 pp |
| MOT17, validation-selected vote weight | Supervised 89.003% | DFS votes 89.591% | +0.588 pp |
| MOT20, fixed primary transfer | Supervised 86.082% | Height-tree votes 87.181% | +1.099 pp |
| MOT20, fixed DFS transfer | Supervised 86.082% | DFS votes 87.186% | +1.104 pp |
| MOT20, exploratory matched 40 comparisons | Two initial frames 86.947% | Starting at each split 87.335% | +0.388 pp |
| MOT15, held-out matched 40 comparisons | Two initial frames 70.842% | Starting at each split 71.244% | +0.401 pp |

**The primary training hypothesis was unsupported.** The 95% paired interval for DFS minus random was [−0.040, +0.003] pp when resampling seeds and clips. DFS lowered a common held-out path residual by 37.3% relative to supervision alone. Small average disagreement is compatible with incorrect assignments. The [random control also contains a sufficient basis](RANDOM_CHECKS.md) on this graph because of its fixed endpoint quotas. This changes on irregular graphs.

**Inference was more promising.** Votes use a frozen supervised model. Each route alternative estimates an edge from the other edges in that comparison. The original DFS beat 122 matched random pairs by 0.140 pp on four MOT20 videos. A custom sampled whole-video identity score moved from 48.69% to 48.26% on MOT17 and from 34.32% to 34.35% on MOT20. This GNN assembly experiment showed no reliable whole-track gain. The [pretrained tracker experiment](../lu_transfer/README.md) uses a different pipeline and official TrackEval metrics on public training videos. Neither study uses hidden test labels.

**The starting point matters.** In MOT17-04, clip 13, seed 23, all 5,450 pairs from frame 0 and 2,524 from frame 1 agree. Neither start reaches detection 9 at frame 7. Its direct assignment to frame 12 gives 17 and its two indirect routes give 21. The annotation proxy supports 21. The interactive demo reconstructs all three routes. The paired 40-check experiment holds the two branches and all 175 vote opportunities fixed while removing their common prefixes. See [COVER.md](COVER.md).

**Seven further videos.** Before computing scores on MOT15, we fixed a [separate protocol](holdout_protocol.md) and excluded four videos that may overlap with MOT17. At identical branch counts, starting at each split gained 0.401 pp, with a paired 95% interval of [+0.052, +0.971] pp. Five of seven videos improved. Dropping both ETH videos gave +0.233 pp and an interval including zero. [The follow-up](HOLDOUT.md) includes all scene results and the control that changes vote proportions at fixed mass. All deltas use unrounded values.

**Numerical speedup.** The specialized complete-lag recurrence at 128 frames reduced one full training update from 58.65 to 17.04 ms on the local Apple M5 Pro GPU. The two methods agreed within the recorded floating-point tolerances. The cached direct evaluation was faster at 16 frames on that GPU. The general-DAG algorithms have separate bounds and tests.

## Quick start

Run the following commands from the `study/` directory. The scripts use relative paths to this directory for all outputs and data.

Python 3.12 is recommended. The archive contains all saved outputs needed for offline verification, including fitted weights and clip-level counts. The demo needs only a browser.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_graphs.py
python reproduce.py verify
python reproduce.py smoke --device cpu
```

On Windows activate with `.venv\Scripts\Activate.ps1` in PowerShell. For the exact study environment on Apple Silicon, use [requirements-lock-mac.txt](requirements-lock-mac.txt) in place of `requirements.txt`. An alternative is `uv venv --python 3.12` followed by `uv pip install -r requirements.txt`. Python 3.12.13, PyTorch 2.16.0, NumPy 2.6.0 and SciPy 1.18.1 were used for the archived training runs. The graphics accelerator used the MPS backend. The fixed transfer models and several evaluations run on CPU.

### Commands and expected outputs

| Command | What it does |
|---|---|
| `python check_graphs.py` | Requires only the standard library. Prints the graph counts and checks the new-arrival counterexample. |
| `python reproduce.py verify` | Rebuilds the 232 synthetic assignment tables, checks 259 MOT17 fold rows, stored counts, graph invariants, real counterexample and checkpoint inventory. Requires no raw data or torch execution. |
| `python -m pytest -q tests` | Runs the unit and numerical tests, including direct comparisons with explicit paths and gradients. |
| `python reproduce.py smoke --device cpu` | Runs the tests and a tiny 12-step pipeline in `replication/smoke`. Its accuracy has no scientific interpretation. |
| `python reproduce.py main --device auto` | Regenerates the primary synthetic experiment, validation search and seven additional seeds under `replication/main`. |
| `python reproduce.py frontier` | Checks the graph algorithms and generates the structural and numeric audits in `replication/frontier`. |
| `python reproduce.py holdout` | Uses the archived weights to repeat the matched test and vote swaps, downloading missing source archives into `.work`. Writes to `replication/holdout`. |
| `python holdout_stats.py --check` | Recalculates the additional held-out results, including exact resampling, from the stored counts. No raw data needed. |
| `python sampling_audit.py` | Calculates exact coverage under random sampling and constructs sparse-graph witnesses in `replication/sampling`. |
| `python reproduce.py tables` | Regenerates summary CSVs in `results/tables` and plots in `replication/figures`. It rewrites derived tables. Use a copy if preserving every archived byte matters. |
| `python reproduce.py full --device auto` | Runs the full experimental suite under `replication/full`. It obtains three checksum-verified MOTChallenge archives if absent. |
| `python compare_replication.py` | Compares a new full run against the archived 506 sets of weights and all NPZ payloads. Writes `replication/comparison.json`. |

The training commands accept `--device cpu`, `--device mps`, `--device cuda` or `--device auto`. Auto selects CUDA, MPS, then CPU. Use `--root` for a fresh directory after changing a setting. The main synthetic run and several follow-ups cache completed work. An entirely fresh output directory provides a clean rerun. Rebuilding the entire suite takes much longer than verification. Some stages, including Hungarian matching, data processing and the reference inference controls, run on the CPU even when training uses a GPU. The archived results were obtained locally. CUDA was not tested.

### Data and provenance

The synthetic generator constructs clips from fixed seeds. The GNN experiments use only numerical detections, labels and sequence metadata. The separate tracker extension uses RGB images. The full command reads [MOT15](https://motchallenge.net/data/MOT15/), [MOT17](https://motchallenge.net/data/MOT17/) and [MOT20](https://motchallenge.net/data/MOT20/) public training data. The repository excludes the source archives. The only video imagery in the report is the credited [illustration](../DATA.md) in the tracker extension. To run without network access once dependencies are installed, put the original archives at the following locations before the full command.

| Local path | Official file | SHA-256 |
|---|---|---|
| `.work/MOT15Labels.zip` | [MOT15 labels and detections](https://motchallenge.net/data/MOT15Labels.zip) | `b48ee31a720a3dae558df4303b82924bd862067138bc5376e1c86aadb82f782a` |
| `.work/MOT17Labels.zip` | [MOT17 labels and detections](https://motchallenge.net/data/MOT17Labels.zip) | `0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9` |
| `.work/MOT20Labels.zip` | [MOT20 labels and detections](https://motchallenge.net/data/MOT20Labels.zip) | `95decf629c332f80ace18024bf876996e6be89908ec593f05cda000270d6d9ad` |

Credit to MOTChallenge, the original sequence contributors, the detector authors and the annotated benchmark teams. The [MOT15](https://motchallenge.net/data/MOT15/), [MOT17 dataset page](https://motchallenge.net/data/MOT17/) and [MOT20 dataset page](https://motchallenge.net/data/MOT20/) specify [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). This academic study subsamples the public training sequences, filters detections as documented, assigns proxy labels, permutes the detection order and evaluates predicted correspondences. Consult the linked dataset terms before redistribution or reuse.

For MOT17, take FRCNN detections with confidence at least 0.50. Each video is evaluated once, with the next video held for validation and the remaining five used for training. For MOT20 train new models on all seven MOT17 scenes. Keep all released MOT20 detections in the primary transfer. Match marked pedestrian annotations by a maximum-cardinality assignment at IoU ≥ 0.50, breaking ties by total overlap. Unmatched boxes get unique singleton labels. The proxy can itself be wrong. The model receives geometry and detector confidence, with no appearance embeddings or ground-truth identity features.

### Reproduction record

A second run trained the entire suite in a clean output tree on the same Mac using the same cached raw data. [The numeric comparison](results/replication_check.json) covers 506 checkpoints and 2,050 compressed array files. All 972 assignment arrays, 231 trajectory component arrays and 8,800 count arrays matched. Of 506 checkpoints, 223 differed in some floating-point entries, with maximum absolute difference below 0.000027. The 128-frame GPU training speed ratio was 3.44× initially and 3.20× on repetition. The deterministic graph audits were also rerun separately. All ten follow-up holdout files and three sampling files agreed across the two runs. The optional raw-data test is skipped when the corresponding archives are absent. This is a same-machine reproducibility check. Timing, floating-point weights and some assignments can differ on other machines.

A further [CPU-only training run](results/cpu_audit/summary.json) repeated validation and the 39 primary fits. The selected coefficients matched. Two of 5,261,295 active model decisions changed, both in one CE clip. The ten-seed difference between DFS and MC was identical. Reproduce this check with `python reproduce.py main --device cpu` in a fresh `replication/main` and then `python compare_devices.py`. See [per-fit differences](results/cpu_audit/per_seed.csv).

`verify` checks the saved checkpoint inventory. A recorded independent CPU replay covers 67 models. Only a new `full` run plus `compare_replication.py` compares the whole set of fitted state tensors. Exact numerical comparison intentionally ignores timing fields and ZIP metadata. Do not run the verifier with Python optimization enabled because it uses assertions.

## Where each claim comes from

| Topic | Code | Protocol and output |
|---|---|---|
| Mathematical definitions | [Generation](commtrack/graphs.py), [DFS](check_graphs.py), [minimum sets](basis.py) | [Proofs](THEORY.md), [minimum counts](results/minimum.json) |
| Data, GNN and optimization | [Generator](commtrack/scenes.py), [model](commtrack/model.py), [training step](commtrack/engine.py), [assignment](commtrack/evaluate.py) | [Original plan in Russian](PLAN.md), [study protocol](study_protocol.md), [10 seeds](results/tables/ten_seeds.csv), [paired intervals](results/tables/contrasts.csv) |
| Other training tests | [Series](series.py), [extensions](extensions.py), [graph penalties](commtrack/paths.py) | [Extensions](extension_protocol.md), [all training studies](results/tables/by_study.csv) |
| Real data | [MOT17 parser](mot17.py), [training](run_real.py), [transfer](mot20.py) | [Real protocol](real_protocol.md), [frozen transfer](external_protocol.md), [scores](results/tables/votes_summary.csv) |
| Frozen voting and controls | [Votes](votes.py), [efficient votes](fast_votes.py), [controls](inference_controls.py) | [Initial rule](rerank_protocol.md), [controls](controls_protocol.md), [basis study](basis_protocol.md), [method comparison](results/tables/inference_summary.csv) |
| Invisible discrepancies | [Root audit](root_audit.py), [matched comparison](visibility.py), [partial maps](partial.py), [forks](forks.py) | [Design](visibility_protocol.md), [subgroup analysis](results/tables/visibility_summary.csv), [hard witnesses](results/tables/fork_witnesses.json) |
| New test and matched vote mass | [Scoring](holdout.py), [offline statistics](holdout_stats.py) | [Fixed design](holdout_protocol.md), [interpretation](HOLDOUT.md), [results](results/holdout/primary.json) |
| Random schedule sufficiency | [Calculation](sampling_audit.py) | [Proof](RANDOM_CHECKS.md), [coverage](results/sampling/random_coverage.csv) |
| Whole-video identities | [Assembler](tracks.py), [evaluation](track_eval.py) | [Diagnostic](tracking_protocol.md), [scores](results/tables/track_summary.csv) |
| Approximate agreement | [Bounds](certificates.py), [audit](certify.py) | [Certified coverage](results/tables/certificate_audit.csv) |
| Exact aggregation | [Lag recurrence](lag_loss.py), [pair sweep](pair_frontier.py), [path cover](cover_dfs.py) | [Frontier guide](FRONTIER.md), [cover guide](COVER.md), [step timing](results/tables/training_timing.csv) |

Rows in `clips.npz` for link scores are ordered as correct links, predicted links, reference links. The visibility study adds the number of active rows as the fourth column. In `pred.npz`, `assignment` stores zero-based target indices with the padded capacity as the missing state. The demo uses zero-based indices in the sampled clips.

## Regenerating the report and demonstration

Open [the interactive demo](artifacts/demo/crossing.html) directly from disk. For a fresh HTML build run `python build_demo.py`. The teaching cases refer to the archived predictions. `python example_data.py` rebuilds their synthetic data from the original checkpoint. The real traces come from the verified hard predictions. The HTML file contains no external requests.

Install `requirements-report.txt` to rebuild the documents. Run `python equations.py`, `python figures.py`, then `python render_report.py`. The report text refers to the archived results and is not a template for automatic interpretation of new experiments. For the supplement, compile the [LaTeX source](paper/All_source_path_losses.tex) with Tectonic via `python paper/build_note.py`. Its first build may download TeX packages. Use `--cached` if the required resources are present. The PDFs are already included.

The main algorithmic starting point is [Malko and Spiridonov, §6.3](https://arxiv.org/pdf/2509.11331#page=21). Related work includes [Murota and Fujishige on acyclic homotopy bases](https://www.sciencedirect.com/science/article/pii/0166218X87900102), [Path-Invariant Map Networks](https://arxiv.org/abs/1812.11647), [Jiang et al. on graph-based data association](https://arxiv.org/abs/1907.05315), [Lu et al. on path consistency in tracking](https://arxiv.org/abs/2404.05136) and [Ristani et al. on identity measures](https://arxiv.org/abs/1609.01775). The report and mathematical draft include full references and distinguish the implementations used here.
