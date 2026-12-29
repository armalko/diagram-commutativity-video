# Which detections can a rooted check observe?

This analysis follows the MOT17 and MOT20 results. It is exploratory. The original comparison and the previously specified transfer outcome remain unchanged. All models and the rejection cost remain frozen.

## Verification

Use the supervised predictions at the three real-data seeds. Enumerate every path from each of the first two frames and every later frame. A strict conflict is a pair of different endpoints including the missing state. A defined conflict requires two different observed detections. Count by clip and seed and by (start frame, detection row, target frame). A row is invisible from the initial frames if no predicted hard path from either frame can reach it. Every nontrivial test is also checked against a DFS decision.

First restrict the graph to the vertices reachable from frame 0, excluding only vertex 1. Compare the single-root decision with the all-source decision on this same subgraph. Then allow both indegree-zero vertices 0 and 1, which together reach all frames, and compare on the entire graph. A false pass is a prediction flagged only by the full test. The case in MOT17-04 was selected for illustration after examining the results. Recheck the two matches against the proxy labels.

## Fixed comparison budget at inference

The two initial DFS trees together give 21 + 19 = 40 equations. Removing shared initial edges from the full family and deduplicating yields 40 distinct comparisons with different first edges on this graph. Their overall scores have been studied already. Compare the two 40-equation schedules at fixed beta = 2 with identical models, assignment rule and costs. Equal numbers of equations need not have the same lengths, covered edges, number of votes or runtime. Use the previously studied CE, one root, forest, full DFS and random schedule as references. Include a fresh 40-pair random baseline with exactly the split schedule's endpoint quotas. Use the existing MC seed generation, one draw per model. No fitting on subgroup scores.

Alongside the aggregate result, examine all real source rows with starting step at least two. Group by whether the underlying proxy identity has a detection at step 0 or 1. Separately group by whether any assigned path from these steps reaches the row in the original CE prediction. Validation, test and model parameters stay fixed. Preserve the masks across methods. New and unmatched proxy labels may be detector errors or singletons. Soft paths can put mass on an unreachable hard row. These groups describe observations, not a causal attribution.

Compute micro-F1 from pooled per-clip counts for each model seed and then average across the three seeds. Include scene-level contrasts and the ranges across seeds. With only seven and four videos, treat this as descriptive evidence. Report adverse findings. An advantage over the two roots does not establish the necessity of a unique algorithm.
