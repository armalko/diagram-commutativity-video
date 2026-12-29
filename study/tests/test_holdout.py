from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from holdout import swap_mass, screen, load15, INCLUDED, ARCHIVE, MOT17
from holdout_stats import distribution, micro, verify, outputs, sensitivity


def test_zero_support_and_vote_direction():
    x = np.array([[0., 0., 0.], [.2, .6, 0.], [0., 1., 0.], [0., 0., 0.]], np.float32)
    y = np.array([[.7, .3, 0.], [1., 1., 0.], [0., 0., 0.], [0., 0., 0.]], np.float32)
    z = swap_mass(x, y)
    np.testing.assert_allclose(z, [[.7, .3, 0.], [.5, 1.5, 0.], [0., 0., 0.], [0., 0., 0.]])
    np.testing.assert_allclose(swap_mass(x, x), x)
    np.testing.assert_allclose(swap_mass(y, x).sum(-1), x.sum(-1))


def test_exact_bootstrap_by_ordered_resampling():
    rng = np.random.default_rng(738)
    c = rng.integers(1, 6, (3, 2, 2, 3))
    c[..., 1:] += c[..., :1]
    draws = []
    for v in product(range(3), repeat=3):
        for s in product(range(2), repeat=2):
            z = micro(c[list(v)].sum(0)[list(s)])
            draws.append(100*(z[:, 0]-z[:, 1]).mean())
    expected = np.quantile(draws, [.025, .5, .975], method="inverted_cdf")
    exact = distribution(c)
    assert exact["resamples"] == len(draws)
    np.testing.assert_allclose(exact["crossed_pp"], expected, atol=1e-12)


def test_release_rebuild_and_permutation_of_aggregation():
    root = Path("results")
    clips, meta = verify(root/"holdout", root)
    frames, main = outputs(clips.sample(frac=1., random_state=53), meta)
    assert main["positive_scenes"] == 5
    assert main["data"]["clips"] == 125
    assert abs(main["delta_pp"]-.40135547073949507) < 1e-10
    comp = frames["components"].xs("all", level="group")
    assert (comp.at_split_mass_pp > 0).all() and (comp.at_two_mass_pp > 0).all()
    changes, other = sensitivity(clips)
    assert int(changes["net_correct_3seeds"].sum()) == 420
    assert other["videos"]["resamples"] == 7**7 * 3**3


@pytest.mark.skipif(not (ARCHIVE.exists() and MOT17.exists()), reason="Optional raw data check")
def test_sequence_exclusions_and_lossless_detection_ingest():
    info = screen(False)
    assert len(info["exclude_matching_metadata"]) == 4
    with pytest.raises(ValueError):
        load15("Venice-2")
    rows = [load15(n) for n in INCLUDED]
    assert sum(r["clips"] for r in rows) == 125
    assert sum(int((r["identity"] >= 0).sum()) for r in rows) == 11331
    assert sum(r["unassigned"] for r in rows) == 3873
    for r in rows:
        valid = r["identity"] >= 0
        assert (r["features"][valid, -1] == 1.).all()
