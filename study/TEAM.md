# Project record

**Artem Malko** co-authored the diagram verification paper with Igor Spiridonov, proposed testing its algorithm in machine learning and selected the study of non-invertible video correspondences. He asked when one spanning tree could miss a discrepancy and proposed transferring the correction to an existing tracker. The [paper](https://arxiv.org/abs/2509.11331) predates the course project.

## Methods and tools

The project used AI assistance for the literature search, experimental design, coding, execution, mathematical derivations, numerical checks and drafting. The [study protocol](study_protocol.md), [transfer chronology](../lu_transfer/PROTOCOL.md) and [reproduction record](README.md#reproduction-record) distinguish the original hypotheses from follow-up work. The mathematical supplement is a working draft.

## Challenges and evidence

| Problem | Response | Inspect |
|---|---|---|
| People can enter after the first frame. | Restricted the graph to reachable vertices, then separately checked both initial frames. Recovered an error invisible from either one. | [Observed example](results/tables/root_witness.json), [coverage](results/tables/root_audit.json) |
| A missing match can hide two contradictory answers. | Compared strict equality with compatibility, verified two exact algorithms, and stored nine missed conflicts from actual predictions. | [Case viewer](artifacts/demo/crossing.html), [finite audit](results/partial_check.json) |
| The original regularizer lowered disagreement without improving accuracy. | Preserved the original analysis. Evaluated a distinct inference rule and froze the transfer design before the new accuracy test. | [Training](results/tables/contrasts.csv), [transfer design](external_protocol.md) |
| Frame-level gains may disappear on whole tracks. | Matched complete trajectories on the sampled videos and documented the difference from official benchmark evaluation. | [Track study](tracking_protocol.md), [scores](results/tables/track_summary.csv) |
| The all-source loss repeats long prefixes. | Grouped contributions by a weighted Gram recurrence, checked gradients and measured full updates at several lengths. | [Proof](THEORY.md), [timing](results/tables/training_timing.csv) |
| Gains on the new tracker might reflect a different baseline. | Used the same saved probabilities on both sides of a paired comparison and reported the archived tracker outputs separately. | [Tracker results](../lu_transfer/README.md), [all conditions](../lu_transfer/comparison.csv) |
