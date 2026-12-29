# Reproduce the frozen-model comparison

Run the commands from the repository root. A fresh checkout includes the scores and evaluation counts. The full replay also needs the external model, detections, labels and frames described below. Shared graph and vote code lives in [study/](../study/).

## Offline verification

With Python 3.10 or newer, run `python3 verify.py` to validate all 20 tracker comparisons against the stored counts. To regenerate the full comparison CSV, including scene-level bootstrap ranges, use Python 3.12 with NumPy installed and run `python -m lu_transfer.summarize`. Neither command needs the upstream tracker or datasets.

## Inputs for a fresh checkout

Use Python 3.12. The following POSIX shell commands create a virtual environment and pin the two external repositories to the revisions used in the experiment. If the environment is already set up, activate it and skip its creation. The recorded macOS package versions are in [the study lock file](../study/requirements-lock-mac.txt).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r lu_transfer/extra-requirements.txt
mkdir -p .work/lu
git clone https://github.com/amazon-science/path-consistency.git .work/lu/path-consistency
git -C .work/lu/path-consistency checkout f4b7d26d91bf06dab119e0b57373f54049913f86
git clone https://github.com/JonathonLuiten/TrackEval.git .work/lu/TrackEval
git -C .work/lu/TrackEval checkout 12c8791b303e0a0b50f753af204249e622d0281a
PYTHONPATH=study python -c 'import mot17; mot17.fetch()'
python lu_transfer/fetch_frames.py
```

The frame downloader uses curl with byte ranges and checks each selected JPEG against the official ZIP directory. If the server does not accept byte ranges, extract the training frames from the [official MOT17 archive](https://motchallenge.net/data/MOT17.zip) into `.work/lu/frames/MOT17-XX/000001.jpg` and so on, using the FRCNN copy for each scene. No images are needed for offline verification.

- [Lu et al. code](https://github.com/amazon-science/path-consistency/tree/f4b7d26d91bf06dab119e0b57373f54049913f86) at `.work/lu/path-consistency`, commit `f4b7d26d91bf06dab119e0b57373f54049913f86`.
- [TrackEval](https://github.com/JonathonLuiten/TrackEval/tree/12c8791b303e0a0b50f753af204249e622d0281a) at `.work/lu/TrackEval`, commit `12c8791b303e0a0b50f753af204249e622d0281a`.
- [MOT17 labels](https://motchallenge.net/data/MOT17Labels.zip) at `.work/MOT17Labels.zip`. The study module's `mot17.fetch()` downloads and validates this file. Run `python lu_transfer/fetch_frames.py` for the seven training sequences. The three detector versions share images. All 5,316 sets of three JPEG entries have identical CRC32 values and sizes in the official ZIP directory.
- Download [Tracktor++](https://drive.google.com/file/d/179RgC8vidky7naAQc8Zuj2fIfeF17CsZ/view) and [mot_public_det.zip](https://drive.google.com/drive/folders/1zJyaDN0uTaDBYLVhnaA6JZyD7rNL4QWz) to `.work/lu`. They supply `tracktor_det/` and `release/`, respectively. The release contains both scores and weights. Check the hashes in `inputs.sha256`. Our copy of the detection ZIP is called `tracktor.zip`.

After saving the authors’ two archives as `.work/lu/tracktor.zip` and `.work/lu/mot_public_det.zip`, unpack both and check the inputs.

```sh
unzip -q .work/lu/tracktor.zip -d .work/lu
unzip -q .work/lu/mot_public_det.zip -d .work/lu
shasum -a 256 -c lu_transfer/inputs.sha256
```

## Commands

Encoding and tracking reuse existing caches and predictions. The evaluation commands overwrite derived score files. Use a separate clone for a fresh comparison. For a fresh run, use a clean working directory or move existing cache and prediction folders aside. Use `--redo` on transfer to repeat tracking with the current embeddings. The cache belongs only to this checkpoint and these inputs.

```sh
export PYTHONPATH=.:study:.work/lu/path-consistency:.work/lu/TrackEval
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
source .venv/bin/activate
python -m lu_transfer.check
python -m lu_transfer.encode
methods="base split235 split235_fixed split1235 split1235_fixed triangle235 triangle235_fixed slowsplit235 slowsplit235_fixed slowtriangle235 slowtriangle235_fixed bridge bridge_fixed local local_fixed revbridge revlocal revbridge_mass revbridge_identity"
printf '%s\n' "$methods" | xargs python -m lu_transfer.transfer --methods
printf '%s\n' "$methods" | xargs python -m lu_transfer.score release
python -m lu_transfer.summarize
python -m lu_transfer.verify_forward
python -m lu_transfer.trace
python -m lu_transfer.example > lu_transfer/example.csv
python -m lu_transfer.demo
```

For only the paired result use `python -m lu_transfer.transfer --methods base revlocal revbridge --redo` followed by `python -m lu_transfer.score base revlocal revbridge`. Each method writes a JSON file under `lu_transfer/scores`. The comparison CSV requires all methods. To parallelize either encoding or tracking, run separate processes with `--parts 6 --part i` for i from 0 to 5. Wait for encoding to finish first.

## Reading the files

- `base` is the local run of the original model and tracker. `release` is the set of files published by Lu et al. The two are evaluated separately.
- `split235` is the original 16-frame, 40-comparison configuration. The `1235` suffix adds adjacent links. `slow` repeats those checks at the original project's time stride. `triangle` selects only triangles. The `_fixed` suffix preserves the original null probability.
- `bridge` and `local` use the 6-node graph for long gaps with eight or two paths. `revbridge` and `revlocal` substitute learned reverse transitions and include probability lost to null. `revbridge_mass` and `revbridge_identity` isolate parts of the latter update.
- `scores/*.json` contains combined TrackEval scores, per-detector and per-scene summaries, and IDTP, IDFP, IDFN counts. `comparison.csv` uses points for all scores except the absolute count IDSW. Deltas are relative to the local baseline.
- `Occlusion_Demo.html` is standalone. Clicking a row or using the left and right arrow keys changes the displayed ID after reappearance. The HTML file is generated locally from the original frames. The included slide-sized PNG uses the same page with the fragment `#figure` at 1920×1080. Images are original MOT17 frames with HTML overlays. Frames 675 and 730 were picked for visibility. The decision occurs at frame 722.
