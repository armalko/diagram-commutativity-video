# Can path voting preserve a track after an occlusion?

We tested [Lu et al., CVPR 2024](https://github.com/amazon-science/path-consistency) on all seven MOT17 training videos. **The original 16-frame voting rule changed IDF1 by −0.019 points.** An exploratory six-frame rule that lets a path vote for “no match” gained **0.389 points** and reduced identity switches from **498 to 479**. We selected that rule after seeing earlier results on these videos. An independent test is still needed.

[Experiment sequence](PROTOCOL.md) · [All 20 result rows](comparison.csv) · [Per-scene scores](scores/) · [Reproduction instructions](REPRODUCE.md)

## What changed

We kept the released checkpoint `net-37500.pth`, Tracktor++ detections, motion model, assignment thresholds, filtering and interpolation fixed. The only intervention was to revise the association probabilities **after the network and before assignment**. We ran the tracker on every frame. Ground-truth identities were used only for evaluation.

[TrackEval](https://github.com/JonathonLuiten/TrackEval) pooled counts across FRCNN, SDP and DPM detections for 5,316 distinct frames. The 21 scene–detector combinations represent seven videos. IDF1 measures identity agreement across trajectories. Higher scores are better for IDF1, HOTA and MOTA. Fewer ID switches are better.

| Condition | IDF1 | HOTA | MOTA | ID switches |
| --- | ---: | ---: | ---: | ---: |
| Authors’ archived tracks | 69.041 | 62.122 | 64.760 | 544 |
| Unmodified tracker, our run (`base`) | 69.242 | 62.317 | 64.826 | 498 |
| Prespecified 16-frame rule (`split235`) | 69.224 | 62.300 | 64.818 | 499 |
| Two local alternatives (`revlocal`) | 69.476 | 62.407 | 64.837 | 498 |
| Eight alternatives (`revbridge`) | **69.632** | **62.504** | 64.830 | **479** |

All changes use the unrounded scores from **our paired run** as the baseline. We could not fully reproduce the archived tracks. The difference persisted on a checked example using the original dense forward pass. Comparing our correction directly with the archive would overstate the gain.

## One decision in MOT17-11-DPM

![The original tracker assigns ID 41 after an occlusion. Eight paths keep ID 34.](Occlusion_Example.png)

*Frames 675, 704 and 730, cropped and annotated from [MOT17-11](https://motchallenge.net/data/MOT17/), originally introduced in MOT16. [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). [Data credits](../DATA.md).*

Pedestrian 39 last appears in a detection at frame 687 and returns at frame 722. There are 34 intervening frames without a detection of this pedestrian. The annotations report zero visibility on 32 of them. Both tracking runs use identical bounding boxes at the endpoints, with IoU of 0.867 and 0.862 against ground truth.

| Method | Score for continuing track 34 | Decision at the 0.300 cutoff |
| --- | ---: | --- |
| Original tracker | 0.009 | Start track 41 |
| Two alternatives | 0.128 | Start track 41 |
| Eight alternatives | 0.452 | Continue track 34 |

These are **tracker scores** that combine both temporal directions and up to four past observations. Motion contributes zero in this example. We chose this case to illustrate the decision. Both versions still recorded 14 switches over the complete sequence.

[Frame-level evidence](example.csv) · [Decision trace](trace.json) · [Verify the boxes](example.py) · [Replay the decision](trace.py)

## Why 80 path pairs become 15 checks and eight votes

For a candidate link $s\to t$, build two chains at frames $(s-4,s-2,s)$ and $(t,t+2,t+4)$. Add all nine forward edges between the chains. In the example the two triples are $(683,685,687)$ and $(722,724,726)$. The resulting graph has six vertices and 13 edges.

| Starting frame | Paths to 722, 724, 726 | All pairs with common endpoints | DFS checks | Checks that split immediately |
| --- | --- | ---: | ---: | ---: |
| 683 | 3, 6, 9 | 54 | 8 | 3 |
| 685 | 2, 4, 6 | 22 | 5 | 3 |
| 687 | 1, 2, 3 | 4 | 2 | 2 |
| **Total** | | **80** | **15** | **8** |

For each destination with $k$ paths, exhaustive comparison takes $\binom{k}{2}$ pairs. Starting from each frame in turn, [Algorithm 6 of the commutativity paper](https://arxiv.org/abs/2509.11331) uses depth-first search (DFS) to store the first path to each vertex and compare each later incoming edge with that reference. From frame 683, five of 13 edges discover new vertices, leaving eight checks. The other two starts give $9-4=5$ and $5-3=2$. Later starts have no competing paths.

Seven checks repeat a comparison after a shared prefix. If $P=Q$, then $CP=CQ$ for any compatible prefix $C$. The converse can fail when a person is missing from earlier frames. We keep the comparison where the paths first diverge. With chronological traversal, each of the eight remaining comparisons pairs one direct edge across the gap with a route through $687\to722$.

On this small graph, **the same eight alternatives can be listed by hand**. DFS provides a reusable way to select comparisons on other graphs. The exact commutativity argument does not establish a tracking gain or show that DFS is uniquely necessary here.

## How a comparison becomes a probability

One check compares $685\to724$ with $685\to687\to722\to724$. To estimate the central link without using it, the vote follows $687\to685\to724\to722$. The two backward steps use the model’s learned reverse probabilities. No matrix inversion is required.

Let $A_{ij}$ contain the probabilities of matching real boxes from frame $i$ to frame $j$, excluding the null column. For this vote,

$$
W=A_{687,685}\,A_{685,724}\,A_{724,722}.
$$

Each row sums to at most one. Assign the remaining mass $1-\sum_j W_{ij}$ to “no match.” Average the eight complete distributions to obtain $Q$ and update the original distribution $P$ by

$$
P'=\frac{P+2Q}{3}.
$$

We apply the rule separately in each direction for $5\le t-s\le39$ with sufficient context on both sides. A completely empty vote block leaves the original scores unchanged. The longest model transition spans 47 frames. The correction needs up to four future frames, about 133 ms of buffering at 30 fps.

[Graph construction and path products](bridge.py) · [Probability update](transfer.py) · [Tracker replay](replay.py)

## How robust is the gain?

IDF1 rose on six of seven videos. MOT17-05 lost 0.416 points. Gains by detector were +0.722 for FRCNN, +0.114 for SDP and +0.343 for DPM. Leaving out one entire video at a time gave pooled gains between +0.321 and +0.527.

Two diagnostic controls help explain the result. Updating only the probability that **any match exists** gained 0.333 points. Updating only the conditional distribution over candidate identities gained 0.041 points. These effects need not add up because the tracker makes discrete assignments.

Eight alternatives beat two by 0.156 points. The central 95% of paired scene-bootstrap differences ranged from −0.099 to +0.644 for that comparison. The corresponding range against the original tracker was +0.194 to +0.787. [The calculation](summarize.py) resamples complete videos with all three detectors together. These descriptive ranges do not account for model selection on the same seven videos. The experiment supports testing the correction on new scenes. It establishes neither a general advantage over two paths nor a state-of-the-art result on the hidden MOT17 test set.
