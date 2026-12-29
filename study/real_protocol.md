# Exploration on MOT17

The synthetic experiment is primary. This extension follows the observation that real detector outputs can have missing interior observations even when an identity has an annotation. The exploratory design below is fixed before training on MOT17. We have already inspected counts, visibility, and feasibility of ground-truth consistency. There are no images or claims of a full tracking score.

## Data

Use the public [MOT17 labels and detections](https://motchallenge.net/data/MOT17/) from the seven training scenes, selecting the FRCNN copy only. Sample every round(FPS/7.5) frames, starting with frame 1. Keep disjoint 16-step clips, dropping the tail from each scene. This gives 98 clips. Evaluate marked pedestrians of class 1. Keep detections at confidence >= 0.5 and annotate them by maximum-cardinality one-to-one matching to the evaluated pedestrian boxes at IoU >= 0.50, breaking ties by summed IoU. Every unassigned detection receives a separate singleton label. It receives no positive link by definition. Excluded classes and ignored regions are not handled like the official benchmark. The association labels are a proxy. Matching errors in that proxy can be present even on a true track.

Construct labels for the same individual only when the two endpoints both contain a matched detection. An identity can return. This deliberately challenges strict consistency with an absorbing no-match state. Keep all detections as model inputs, including unassigned ones. Inputs are centre coordinates normalized by frame size and scaled by five, log normalized width/height, log aspect ratio and detector confidence. Training IDs are never features. No image embeddings, interpolated appearance, velocity or optical flow.

## Design

Use leave-one-sequence-out with a separate validation sequence immediately following the held-out sequence in cyclic numeric order, the other five sequences for training. Use 3 paired repeats at seeds 11, 23 and 47. Hold the randomly selected 10% of labelled edges per training corpus fixed across methods and seeds. Up to rounding, 10% refers to frame pairs, not persons or frames. Use all validation labels for the rejection penalty. Compare true positives, predicted links and true links pooled across held-out scenes per seed. Also report unweighted scene-level results, avoiding an independence assumption for adjacent clips. These seven folds share training data.

Each run uses 250 updates of the same 24-wide network with batch 4, AdamW, LR 0.003 and a unit penalty weight for each regularized model, fixed without fitting any real test result. Train from scratch for each fold. The comparison is on the same FRCNN boxes. Include nearest-centre and bounding-box IoU baselines using identical assignment and calibration. The hard compatibility diagnostic also uses ground-truth bounding boxes, separately from this training experiment.

- CE uses labelled pairs only.
- MC and DFS use squared differences and matched comparison counts.
- Exact-MC and All compute squared loss via moments, respectively weighted like MC or by the number of pairs.
- Categorical conflict counts mismatches between independent draws from two distinct paths, including no-match vs match.
- Partial conflict counts only two different non-empty outcomes. Both categorical objectives use the same endpoint weights as DFS. They include a sharpness incentive. They are not squared distances. An all-null system has no conflicts. Monitor rejection, link precision and recall.

For hard predictions we also measure how many incompatible clips the masked-reference rule misses, using the exact merged-union test as reference. Lower conflict rates alone do not imply better tracking. No test result determines the architecture, label mask, training length or threshold grid in the above comparison.
