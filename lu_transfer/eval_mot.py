"""Evaluate complete MOT17 train scenes with the official TrackEval implementation.

Install https://github.com/JonathonLuiten/TrackEval at commit
12c8791b303e0a0b50f753af204249e622d0281a in .work/lu/TrackEval and put
MOT17Labels.zip in .work/. Supply MOT-format files named MOT17-XX.txt,
or MOT17-XX-DETECTOR.txt when using --detectors.

Example from the project root:
    PYTHONPATH=.work/lu/deps .venv/bin/python lu_transfer/eval_mot.py \
        original=path/to/original modified=path/to/modified --scenes 02 05
    PYTHONPATH=.work/lu/deps .venv/bin/python lu_transfer/eval_mot.py \
        original=.work/lu/release/output/MOT17 --detectors FRCNN SDP DPM
"""

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np


WORK = Path(__file__).resolve().parents[1] / ".work"
SCENES = ("02", "04", "05", "09", "10", "11", "13")
DETECTORS = ("FRCNN", "SDP", "DPM")


class _NumpyCompat:
    """Expose removed dtype aliases only in the TrackEval modules using them."""

    int = int
    float = float

    def __getattr__(self, attr):
        return getattr(np, attr)


def _load_trackeval():
    checkout = WORK / "lu" / "TrackEval"
    sys.path.insert(0, str(checkout))
    try:
        # Upstream prints a warning about optional BURST segmentation imports.
        with contextlib.redirect_stdout(io.StringIO()):
            import trackeval
    finally:
        sys.path.pop(0)
    if not Path(trackeval.__file__).resolve().is_relative_to(checkout.resolve()):
        raise ImportError(f"Expected the TrackEval checkout in {checkout}")
    for module in (trackeval.datasets.mot_challenge_2d_box,
                   trackeval.metrics.hota, trackeval.metrics.identity):
        module.np = _NumpyCompat()
    return trackeval


def _summary(metrics):
    return {
        "HOTA": 100 * float(np.mean(metrics["HOTA"]["HOTA"])),
        "IDF1": 100 * float(metrics["Identity"]["IDF1"]),
        "MOTA": 100 * float(metrics["CLEAR"]["MOTA"]),
        "IDSW": int(metrics["CLEAR"]["IDSW"]),
    }


def _metrics(te):
    return [te.metrics.HOTA(), te.metrics.Identity({"PRINT_CONFIG": False}),
            te.metrics.CLEAR({"PRINT_CONFIG": False})]


def evaluate(prediction_dirs, scenes, *, details=None):
    """Return method -> scene code or 'combined' -> score, in points and counts.

    Each scene is counted once. The three MOT17 detector variants share GT.
    TrackEval reads the full sequence length and handles distractors, zero marks
    and cross-sequence combination. Negative MOTA values are left intact.
    """
    return _evaluate(prediction_dirs, scenes, None, details)


def evaluate_pooled(prediction_dirs, scenes, detectors, *, details=None):
    """Evaluate each scene-detector pair and use TrackEval's joint aggregation.

    Keys like '02-FRCNN' correspond to MOT17-02-FRCNN.txt. Pass an empty dict
    as details to retain per-method, per-sequence TrackEval statistics for
    recombine(). The four scalar summaries alone cannot reconstruct pooled HOTA.
    """
    detectors = list(detectors)
    if not detectors or len(detectors) != len(set(detectors)) or not set(detectors).issubset(DETECTORS):
        raise ValueError(f"Expected distinct detector names from {DETECTORS}")
    return _evaluate(prediction_dirs, scenes, detectors, details)


def recombine(method_details, codes=None):
    """Pool any selection from details[method] using TrackEval's original counts.

    Duplicate codes are allowed, e.g. to bootstrap entire scenes with replacement.
    """
    selected = list(method_details if codes is None else codes)
    if not selected:
        raise ValueError("Specify at least one sequence to combine")
    pooled = {}
    for metric in _metrics(_load_trackeval()):
        key = metric.get_name()
        by_sequence = {i: method_details[code][key] for i, code in enumerate(selected)}
        pooled[key] = metric.combine_sequences(by_sequence)
    return _summary(pooled)


def _evaluate(prediction_dirs, scenes, detectors, details):
    scenes = list(scenes)
    if not prediction_dirs or not scenes or len(scenes) != len(set(scenes)):
        raise ValueError("Specify at least one method and distinct scenes")
    if not set(scenes).issubset(SCENES):
        raise ValueError(f"Expected MOT17 train scene codes from {SCENES}")
    te = _load_trackeval()
    codes = scenes if detectors is None else [f"{s}-{d}" for s in scenes for d in detectors]
    sequences = {code: f"MOT17-{code}" for code in codes}
    methods = {name: f"tracker_{i}" for i, name in enumerate(prediction_dirs)}
    with TemporaryDirectory(prefix="eval_", dir=WORK / "lu") as tmp:
        staging = Path(tmp)
        with ZipFile(WORK / "MOT17Labels.zip") as archive:
            for seq in sequences.values():
                target = staging / "gt" / seq
                source = f"{seq}-FRCNN" if detectors is None else seq
                (target / "gt").mkdir(parents=True)
                for filename in ("gt/gt.txt", "seqinfo.ini"):
                    (target / filename).write_bytes(archive.read(f"train/{source}/{filename}"))
        for name, tracker in methods.items():
            (staging / tracker).symlink_to(Path(prediction_dirs[name]).resolve(strict=True),
                                           target_is_directory=True)
        dataset = te.datasets.MotChallenge2DBox({
            "BENCHMARK": "MOT17",
            "SPLIT_TO_EVAL": "train",
            "GT_FOLDER": str(staging / "gt"),
            "TRACKERS_FOLDER": str(staging),
            "TRACKERS_TO_EVAL": list(methods.values()),
            "TRACKER_SUB_FOLDER": "",
            "SKIP_SPLIT_FOL": True,
            "SEQ_INFO": dict.fromkeys(sequences.values()),  # read seqLength from seqinfo.ini
            "DO_PREPROC": True,
            "PRINT_CONFIG": False,
        })
        evaluator = te.Evaluator({
            "PRINT_CONFIG": False,
            "PRINT_RESULTS": False,
            "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False,
            "OUTPUT_DETAILED": False,
            "PLOT_CURVES": False,
            "LOG_ON_ERROR": None,
        })
        with contextlib.redirect_stdout(io.StringIO()):
            raw, _ = evaluator.evaluate([dataset], _metrics(te))
    results = raw[dataset.get_name()]
    if details is not None:
        for name, tracker in methods.items():
            details[name] = {code: results[tracker][seq]["pedestrian"] for code, seq in sequences.items()}
    sequences["combined"] = "COMBINED_SEQ"
    return {name: {code: _summary(results[tracker][seq]["pedestrian"])
                   for code, seq in sequences.items()} for name, tracker in methods.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", metavar="METHOD=DIR", nargs="+")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS)
    args = parser.parse_args()
    dirs = {}
    for item in args.predictions:
        method, _, path = item.partition("=")
        if not method or not path or method in dirs:
            parser.error("Use distinct METHOD=DIR arguments")
        dirs[method] = Path(path)
    scores = (evaluate_pooled(dirs, args.scenes, args.detectors) if args.detectors
              else evaluate(dirs, args.scenes))
    print(json.dumps(scores, indent=2, allow_nan=False))
