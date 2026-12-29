# Frozen Lu et al. transfer experiment

Written before scoring any of our modified tracks. The reference is the authors' released MOT17 public checkpoint selected by their 01-08.acc rule, original Tracktor++ boxes, tracker settings, interpolation and track filtering. Only the association probabilities input to the tracker change. No training, labels for scoring only. Validate reproduction against their distributed predictions, and use our own paired run for all differences.

Evaluate all seven MOT17 train scenes, each with FRCNN, SDP, DPM, through TrackEval with standard MOTChallenge preprocessing. The primary statistic is pooled IDF1 over 21 sequence/detector combinations. Secondary measures are HOTA, MOTA, ID switches, per-detector and per-video stability. Effect sizes are in percentage points. Scene is the unit of replication. This is in-sample for the released model. It is neither a hidden-test submission nor evidence of a new SOTA.

1. Primary direct transfer uses the existing 16-frame DAG with gaps 2,3,5 and the split subset of all-source DFS (40 comparisons). Use the existing leave-one-edge-out non-null votes at beta 2. Take windows at stride 8 plus the last full window. Average contributions for an edge across windows. Apply in each temporal direction separately with the same graph in local time. Keep null in the normalization. Untouched lags and the downstream tracker are frozen. This is offline inference with limited lookahead.
2. Secondary, add gap 1 to the same DAG, since the published tracker uses recent observations. Same split rule and beta. Also test both graphs with redistribution confined to the original non-null mass, leaving the learned probability of disappearance fixed. Report every variant.
3. If a secondary variant looks good, it is exploratory. For a check of specificity compare to short triangle votes at the same settings. No picking a detector, scene or metric after the fact to declare a win. Any follow-up tuning needs a separate description and a fresh test.

## Exploratory follow-up after the initial four results

The direct variant moved IDF1 by -0.019 points. The original project sampled at about 7.5 fps (mot17.py), unlike the native video rate used above. Repeat split235 on each temporal phase at step round(fps / 7.5), without dropping any frames fed to the tracker. Compare with triangle votes at the same step. Also test a second construction designed for re-entry after an occlusion. Across long gaps, compare a candidate edge with alternative paths through nearby observations before and after it. No adjustments to weights, matching parameters or the primary analysis.

The long-gap test uses a six-vertex DAG at indices (s−4, s−2, s, t, t+2, t+4), with all nine left-to-right edges and the consecutive edges within each triple. Apply only to the central s→t edge with 5 ≤ t−s ≤ 39 and enough context on both sides. The eight split comparisons use the other eight cross-gap links as evidence. Two triangles are the local control. Run both with and without preserving null at beta 2. The model's longest supported lag is 47. This is an exploratory extension of the same algorithm and has no effect on the pre-specified conclusion.

## Last exploratory check

After the long-gap results, test the same six-vertex graph with actual reverse transitions supplied by Lu's model in place of transposes of prefix and suffix. This makes every alternative a substochastic walk. Average the complete distributions including residual missing mass with beta 2, falling back to the original for a completely empty block. Compare the eight paths to two local triangles. Keep the same lag bounds. This tests whether allowing paths to vote for absence can reduce spurious matches and is not a fresh test.

## Mechanism controls after observing the positive reverse-walk result

Repeat base, revbridge and revlocal and check the outputs by file hash. To isolate where the change came from, keep only the corrected probability of any match and redistribute it proportionally to the original conditional distribution (revbridge_mass). Conversely, keep only the corrected relative distribution across candidates, preserving the original probability of any match (revbridge_identity). The full output mixes original and corrected paths with weights 1/3 and 2/3. These are diagnostic ablations of the selected result. They are not new validation data.
