"""Verify one post-hoc MOT17-11-DPM recovery, printing a CSV to stdout.

Run .venv/bin/python lu_transfer/example.py after replaying base and revbridge.
All frame numbers and identities are the original one-based MOT file values.
"""
import csv
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

WORK = Path(__file__).resolve().parents[1] / ".work"
SEQ = "MOT17-11-DPM"
PERSON = 39


def iou(box, boxes):
    overlap = np.minimum(box[:2] + box[2:], boxes[:, :2] + boxes[:, 2:])
    area = np.maximum(0, overlap - np.maximum(box[:2], boxes[:, :2])).prod(1)
    return area / (box[2:].prod() + boxes[:, 2:].prod(1) - area)


def main():
    with ZipFile(WORK / "MOT17Labels.zip") as z, z.open(f"train/{SEQ}/gt/gt.txt") as file:
        gt = np.loadtxt(file, delimiter=",")
    gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]
    paths = [WORK / "lu" / "pred" / method for method in ("base", "revbridge")]
    paths.append(WORK / "lu" / "tracktor_det")
    files = [np.loadtxt(p / f"{SEQ}.txt", delimiter=",") for p in paths]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["sequence", "frame", "GT", "visibility", "base_ID", "revbridge_ID", "IoU"])
    for t in range(683, 727):
        people = gt[gt[:, 0] == t]
        person, = people[people[:, 1] == PERSON]
        box = person[2:6]
        if 690 <= t <= 721:
            assert person[8] == 0
        matches = []
        for index, data in enumerate(files):
            rows = data[data[:, 0] == t]
            overlaps = iou(box, rows[:, 2:6])
            if 688 <= t <= 721:
                # The occluding pedestrian (GT 42) briefly overlaps GT 39.
                for nearby in rows[overlaps >= .5]:
                    best = iou(nearby[2:6], people[:, 2:6]).argmax()
                    assert people[best, 1] == 42
                if index < 2:
                    assert not np.any(rows[:, 1] == 34)
                if index == 0:
                    assert not np.any(rows[:, 1] == 41)
                continue
            row, = rows[overlaps >= .5]
            assert overlaps.max() > .7 and (iou(row[2:6], people[:, 2:6]) >= .5).sum() == 1
            matches.append(row)
        if matches:
            base, corrected, detection = matches
            assert np.array_equal(base[2:6], corrected[2:6])
            assert np.array_equal(base[2:6], detection[2:6])
            assert base[1] == (34 if t <= 687 else 41) and corrected[1] == 34
            out.writerow([SEQ, t, PERSON, person[8], int(base[1]), int(corrected[1]),
                          f"{overlaps.max():.6f}"])


if __name__ == "__main__":
    main()
