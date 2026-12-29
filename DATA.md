# Data sources and credits

## Video benchmarks

The experiments use the public training splits of [MOT15](https://motchallenge.net/data/MOT15/), [MOT17](https://motchallenge.net/data/MOT17/) and [MOT20](https://motchallenge.net/data/MOT20/). Credit belongs to the MOTChallenge teams, the original video contributors, the annotators and the detector authors. The benchmark pages identify the original sources and any additional terms for individual sequences.

MOTChallenge publishes its data under [Creative Commons Attribution–NonCommercial–ShareAlike 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The adapted MOTChallenge material in this repository is shared under those same terms. This notice concerns the benchmark material. It does not grant rights to third-party code or pretrained models.

The GNN study subsamples public training sequences, filters detections, assigns proxy labels from overlap and evaluates correspondences. The [study guide](study/README.md#data-and-provenance) lists source archives and checksums. The tables and compressed arrays are derived research results. The repository does not contain the full benchmark archives.

## Illustrated case

[The figure](lu_transfer/Occlusion_Example.png) and its reproduction on page 13 of the course report use cropped views of frames 675, 704 and 730 from **MOT17-11**, a sequence introduced in MOT16. We added tracking boxes, ID labels and the scores from three runs. The source is the [MOT17 benchmark](https://motchallenge.net/data/MOT17/) and the adaptation follows [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The [example data](lu_transfer/example.csv) concern the decision at frame 722. The project uses these observations only to evaluate continuity of anonymous tracking IDs.

## External models and evaluation

[Lu et al.](https://github.com/amazon-science/path-consistency) supply the tracker, the public checkpoint and links to the Tracktor++ detections. The project uses [TrackEval](https://github.com/JonathonLuiten/TrackEval) for the full tracking comparison. Both projects retain their own terms. The [reproduction guide](lu_transfer/REPRODUCE.md) records the exact revisions and inputs. No upstream source tree or Lu checkpoint is bundled.
