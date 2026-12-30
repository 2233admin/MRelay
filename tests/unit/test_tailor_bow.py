# SPDX-License-Identifier: GPL-3.0-only
"""A bow is a closed loop, folded in the middle, with a band that fits round it."""

import numpy as np
import pytest

from mrelay.tailor import bow, pattern


def grid(long, high, n, m):
    u, v = np.meshgrid(np.linspace(-long / 2, long / 2, n), np.linspace(0, high, m), indexing="ij")
    return np.c_[u.ravel(), v.ravel()]


@pytest.mark.parametrize("side", ["front", "back"])
@pytest.mark.parametrize(("wide", "high"), [(0.34, 0.136), (0.14, 0.07)])
def test_folding_the_middle_takes_height_but_stretches_nothing(side, wide, high):
    n, m = 241, 97
    uv = grid(2 * wide, high, n, m)
    p, _ = bow.folded(uv, 2 * wide, side, 0.0, 0.0, 1.0, 0.1 * wide, 0.35, 4)
    p = p.reshape(n, m, 3)
    along = np.linalg.norm(np.diff(p, axis=0), axis=2).sum(0) / (2 * wide)
    across = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1) / high
    assert along.min() > 0.93
    assert along.max() < 1.03
    assert across.min() > 0.9
    assert across.max() < 1.08
    tall = np.ptp(p[:, :, 2], axis=1)
    assert tall[n // 2] == pytest.approx(0.35 * high, rel=0.05)
    assert tall[int(n * 0.28)] == pytest.approx(high, rel=0.12)


def test_the_band_goes_round_the_middle_without_touching_it():
    wide, high, tight, folds = 0.3, 0.12, 0.35, 4
    ring, deep = bow.around(high, tight, folds)
    b, _ = bow.band(grid(ring, 0.04, 200, 9), ring, "back", 0.0, 0.2, 1.0, deep)
    loop, _ = bow.folded(grid(2 * wide, high, 401, 97), 2 * wide, "back", 0, 0.2, 1.0, 0.03, tight, folds)
    inside = loop[np.abs(loop[:, 0]) < 0.004]
    near = np.linalg.norm(inside[:, None, 1:] - b[None, :, 1:], axis=2).min(1)
    assert near.min() > 0.0015
    assert np.ptp(b[:, 2]) < 0.6 * high


def test_a_bow_is_written_out_as_loop_knot_and_tails():
    belt = {"shape": {"kind": "strip", "long": 0.6, "high": 0.03}, "place": {}}
    data = {"pieces": {"Belt": belt}, "bows": {"Bow": {"wide": 0.3, "z": 1.0, "on": "Belt"}}}
    p = pattern.Pattern(data)
    assert set(p.outline) == {"Belt", "Bow", "Bow knot", "Bow tail L", "Bow tail R"}
    assert p.stages[-1] == ["Bow knot"]
    assert len(p.tacks) == 2
    plain = pattern.Pattern({**data, "bows": {"Bow": {"wide": 0.3, "z": 1.0, "tails": False}}})
    assert set(plain.outline) == {"Belt", "Bow", "Bow knot"}
    with pytest.raises(ValueError, match="不认识"):
        pattern.Pattern({**data, "bows": {"Bow": {"wide": 0.3, "z": 1.0, "color": 1}}})


def test_a_bow_without_its_height_says_so():
    with pytest.raises(ValueError, match="z 是结的离地高度"):
        bow.written({"pieces": {}, "bows": {"Tie": {"wide": 0.1}}})
