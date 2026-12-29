"""Replay Lu et al.'s MOT17 inference from saved or lazy model probabilities.

Put the authors' path-consistency checkout on PYTHONPATH. Tracker parameters
and the order of postprocessing follow its src/inference_mot.py.
"""

from pathlib import Path

from src.utils import track_tools


def make_tracker(video, detector="FRCNN"):
    """Build a fresh instance for each video and experimental condition."""
    if detector not in {"FRCNN", "DPM", "SDP"}:
        raise ValueError(f"Unknown MOT17 detector: {detector!r}")
    return track_tools.Tracker(
        video,
        0.5 if detector == "FRCNN" else 0.3,
        activate_thresh=0.0,
        direction_fuse="geomean",
        mask_invalid_first=False,
        input_filter_func=None if detector == "SDP" else track_tools.create_ifilter(0.6),
        weight_func=1,
        track_filter_func=track_tools.create_tfilter(47, len2=4),
        motion_track_filter_func=track_tools.create_motion_tfilter(30),
        motion_iou_thresh=0.8,
        motion_weight=1,
        confi_motion_weight=10,
    )


def replay(video, alignments, out_path, detector="FRCNN"):
    """Run the unmodified tracker and write its ten-column MOTChallenge file.

    video is the authors' Video with zero-based bbox_id values. For t from 2
    through video.T, alignments[t] has the format of _simplify_model_outputs:
    (frame_indices, forward, backward, n), or None for an empty frame. The
    window of T indices ends at t. NumPy arrays have shapes (T, M, n+1)
    and (n, T, M+1), respectively, with null in column zero, M padded boxes
    and n current detections before filtering. A lazy mapping is supported.
    """
    tracked = make_tracker(video, detector).track_video(alignments)
    tracked = track_tools.filter_track_result(tracked, filter_short=10)
    tracked = track_tools.interpolate_video(tracked, max_len=20)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tracked.to_mot(path)
    return tracked
