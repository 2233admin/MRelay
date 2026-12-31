# SPDX-License-Identifier: GPL-3.0-only
"""Locks told apart by a colour map, a depth map and drawn lines, each of which is wrong somewhere."""

import numpy as np
import pytest

from mrelay.vision import tufts

TALL, WIDE = 160, 200
Y, X = np.mgrid[:TALL, :WIDE].astype(float)
TRUE = np.digitize(X + 12 * np.sin(Y / 40), [70, 130])  # three locks side by side; the middle one on top
HEIGHT = np.array([0.4, 0.8, 0.55])
RED, GREEN, BLUE = [0.9, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.9]


def drawing(own, extra=None):
    """Blue hair with a dark line wherever the lock changes, and one more line that is only decoration."""
    line = np.zeros(own.shape, bool)
    line[:, 1:] |= own[:, 1:] != own[:, :-1]
    line[:, 2:] |= line[:, 1:-1]
    if extra is not None:
        line |= extra
    return np.where(line[..., None], 0.1, np.array([0.3, 0.4, 0.8]))


def aside(m, by=3):
    """A map whose borders lie beside the lines of the drawing."""
    return np.roll(m, by, 1)


def depth(own):
    return aside(HEIGHT[own]) + 0.05 * np.sin(Y / 30)


def tell(rgb, colours, near):
    there = np.zeros((TALL, WIDE), bool)
    there[5:-5, 5:-5] = True
    own, borders = tufts.fused(rgb, np.array(colours), near, there)
    assert ((own > 0) == there).all()
    return own, borders, there


def same(own, true, there):
    """The share of the pixels that lie in the right lock, and how many locks there are."""
    right = sum(np.bincount(true[own == k]).max() for k in np.unique(own[there]))
    return right / there.sum(), own.max()


def test_borders_lie_on_the_drawn_lines_though_both_maps_stand_beside_them():
    own, borders, there = tell(drawing(TRUE), np.array([RED, GREEN, BLUE])[aside(TRUE)], depth(TRUE))
    share, many = same(own, TRUE, there)
    assert many == 3 and share > 0.985  # the drawn line itself, two pixels wide, may go to either
    assert (
        same(np.where(there, aside(TRUE) + 1, 0), TRUE, there)[0] < 0.975
    )  # what the maps alone would have said
    middle = own[80, 100]
    assert len(borders) == 2 and all(b["over"] == middle and b["sure"] == 1 for b in borders)


@pytest.mark.parametrize("wrong", ["colour", "decoration", "depth"])
def test_one_witness_that_is_wrong_is_outvoted(wrong):
    colours, near, extra = aside(TRUE).copy(), depth(TRUE), None
    if wrong == "colour":  # two locks painted as one, and one cut in two where nothing is
        colours[colours == 2] = 1
        colours[(colours == 0) & (Y > 90)] = 2
    elif wrong == "decoration":
        extra = abs(X + 12 * np.sin(Y / 40) - 100) < 1
    else:
        near = np.where(aside(TRUE) == 2, HEIGHT[1], near)
    own, _, there = tell(drawing(TRUE, extra), np.array([RED, GREEN, BLUE])[colours], near)
    share, many = same(own, TRUE, there)
    assert many == 3 and share > 0.98


def test_who_lies_over_whom_is_unsure_where_the_depth_says_both():
    near = depth(TRUE)
    near = np.where((aside(TRUE) == 2) & (Y > 80), 0.95, near)
    own, borders, _ = tell(drawing(TRUE), np.array([RED, GREEN, BLUE])[aside(TRUE)], near)
    a, b = own[80, 30], own[80, 100]
    sure = {frozenset(q["locks"]): q["sure"] for q in borders}
    assert sure[frozenset((a, b))] == 1
    assert min(sure.values()) < 0.3


def test_a_slope_is_no_step():
    slope = X / WIDE
    assert tufts.steps(slope)[10:-10, 10:-10].max() < tufts.STEP
    assert tufts.steps(np.where(X > 100, 0.6, 0.4))[80, 98:103].max() > 5 * tufts.STEP
