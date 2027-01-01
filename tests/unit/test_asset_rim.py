# SPDX-License-Identifier: GPL-3.0-only
"""A figure of blocks is drawn a little other than it is built; `rim` has to say where, how much, by what."""

import numpy as np
import pytest

from mrelay.asset import place, rim
from test_asset_place import block


def figure(wide=0.5, deep=0.5):
    return {
        "foot": block((0, 0, 0.1), np.array((0.2, 0.3, 0.2))),
        "skirt": block((0, 0, 0.4), np.array((wide, deep, 0.4))),
        "head": block((0, 0, 0.85), np.array((0.3, 0.3, 0.5))),
    }


def pictures(parts, turns=(0, 90), larger=2):
    return {t: np.kron(place.looked(parts, t)[1] >= 0, np.ones((larger, larger), bool)) for t in turns}


def test_a_figure_like_its_drawing_has_no_gaps():
    _, mean = rim.gaps(pictures(figure()), figure())
    assert max(mean.values()) < 0.002


def test_a_skirt_drawn_wider_is_told_by_height_side_and_part():
    found, mean = rim.gaps(pictures(figure(wide=0.6)), figure())
    for height, left, right, *by in found[0]["sides"]:
        if 0.22 < height < 0.58:
            assert (left, right) == pytest.approx((0.05, 0.05), abs=0.004) and by == ["skirt", "skirt"]
        elif height > 0.62:
            assert (left, right) == pytest.approx((0, 0), abs=0.004) and by == ["head", "head"]
    assert mean[90] < 0.003 < mean[0]  # from the side nothing changed


def test_narrower_than_built_is_less_than_nothing():
    found, _ = rim.gaps(pictures(figure(deep=0.44), (90,)), figure())
    told = [q[1:3] for q in found[90]["sides"] if 0.22 < q[0] < 0.58]
    assert told and np.allclose(told, -0.03, atol=0.004)


def test_a_loose_strand_is_no_outline():
    drawn = pictures(figure(), (0,))[0]
    drawn = np.pad(drawn, ((0, 0), (60, 0)))
    drawn[300:900, 4:8] = True
    _, mean = rim.gaps({0: drawn}, figure())
    assert mean[0] < 0.003


def test_an_empty_view_is_refused():
    with pytest.raises(ValueError, match="空的"):
        rim.gaps({0: np.zeros((50, 50), bool)}, figure())
