# A prospective check of the common-prefix effect on MOT15

This internal plan was written after the MOT17 and MOT20 studies. At this point the MOT15 archive layout, score ranges, column definitions, box validity and sequence metadata have been inspected. No MOT15 associations, predictions or performance metrics have been computed. This record is local and was not registered with an external service.

## Question and primary outcome

Will moving both paths from their initial frame to their first divergence increase the mean link F1 on videos held out from development of this contrast? Use the exact same two schedules from [visibility_protocol.md](visibility_protocol.md). There are 40 equations in each, 175 eligible branch terms and the same multiplicity on each of the 38 time edges. The only primary contrast for this follow-up is split minus two roots in percentage points of pooled link micro-F1, averaged over the three frozen training seeds. Evaluate the sign of this effect. Provide a paired interval and all scene results regardless of the sign. A positive point estimate is descriptive evidence. A claim of a statistically resolved improvement would also require the interval to exclude zero. The earlier primary training and MOT20 outcomes remain unchanged.

## Exclusions fixed from metadata

Use the [MOT15 training labels and public detections](https://motchallenge.net/data/MOT15/), SHA-256 `b48ee31a720a3dae558df4303b82924bd862067138bc5376e1c86aadb82f782a`. The [MOT17 training sequences](https://motchallenge.net/data/MOT17/) can reuse footage from MOT15. Exclude these four possible source overlaps altogether, including from secondary comparisons.

| MOT15 | MOT17 | Frames | FPS | Dimensions |
|---|---|---:|---:|---|
| ADL-Rundle-6 | 09 | 525 | 30 | 1920 × 1080 |
| ADL-Rundle-8 | 10 | 654 | 30 | 1920 × 1080 |
| ETH-Pedcross2 | 05 | 837 | 14 | 640 × 480 |
| Venice-2 | 02 | 600 | 30 | 1920 × 1080 |

Use all seven remaining videos in alphabetical order. They are ETH-Bahnhof, ETH-Sunnyday, KITTI-13, KITTI-17, PETS09-S2L1, TUD-Campus and TUD-Stadtmitte. Before scoring, verify metadata against the MOT17 training archive. As a conservative secondary analysis, exclude both ETH videos too in case of shared cameras or environments. The screen relies on sequence metadata. It cannot establish independence of locations or rule out all overlapping footage.

## Fixed procedure

1. Use the three supervised networks trained on all seven MOT17 videos for [the earlier transfer](external_protocol.md), with no further training. Use only boxes and detector features. Keep every public detection. The MOT15 scores extend well beyond one and are not probabilities comparable with FRCNN confidences. Set confidence to a constant one, hence a zero confidence difference for every real pair. Use all annotated rows marked one in the seventh column. MOT15 has world coordinates in the last three columns, unlike the class column used in MOT17. Match labels via the same maximum-cardinality IoU ≥ 0.50 proxy and singleton rule. Do not use ground truth for prediction or selection.
2. Starting with frame 1 use stride max(1, round(fps/7.5)) and non-overlapping complete clips of 16 steps. No minimum density or extra filter. Use RNG seed 4401 plus the zero-based rank among the seven videos for each within-frame permutation. Apply the standard graph with directed lags 2, 3 and 5. Fix vote weight 2, rejection cost 0.35 and the existing partial Hungarian rule. Use CPU inference. Keep the initial costs unchanged on the previous data for any further diagnostic.
3. Sum TP, predicted and reference link counts over scenes and clips within each model, then compute F1. Use 20,000 paired bootstrap draws, sampling seven videos and three model seeds with replacement independently and carrying all their clips together. Use NumPy default RNG seed 4839 and report the 2.5% and 97.5% quantiles. Also give the seven sequence effects, seed range, leave-one-video-out range, mean effect with equal video weights and the restricted five-video result. A scene with no denominator receives zero in that arm, consistent with the scored model. The limited number and related origins of the videos constrain interpretation. No multiple testing conclusion will use the following diagnostics.

## Secondary checks

- Include the supervised model, original all-source DFS, height tree, single spanning forest with transposes and a random 40-pair schedule with the same endpoints as the split family. Use exactly the random draw rule of the previous study. Examine rows unreachable by either initial frame under the original hard associations, retaining the same masks across methods. Report restricted support and subgroup effects. Do not tune on them.
- For MOT15, MOT17 and MOT20, decompose the split-versus-two contrast. Let A and D be the original two-root and split scores. Define B by combining the conditional destination distribution of the rooted vote with the total mass of the split vote, separately on each row before mixing with the GNN. Define C with the opposite swap. If the requested direction has zero mass, use the direction of the other arm. A requested mass of zero gives a zero vote. Use the symmetric arithmetic decomposition into a mass contribution ((B−A)+(D−C))/2 and a direction contribution ((C−A)+(D−B))/2. This convention attributes changes in support to mass. Because final assignment is nonlinear, these components are descriptive and depend on the chosen intervention. They do not identify a causal mechanism.
- On the older two datasets the fresh count tables must agree with those of the recorded visibility study for every shared method and mask. Run the new analysis twice using the two independently trained sets of frozen weights. Keep all project supplements separate from the original replication archive counters.
