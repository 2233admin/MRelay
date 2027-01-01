# SPDX-License-Identifier: GPL-3.0-only
"""The covers of a figure and the way through it."""

import numpy as np
import pytest

from mrelay.asset import cover, steps

ACROSS, DOWN = np.linspace(-0.5, 0.5, 200), np.linspace(1, 0, 200)


def seen(test):
    x, z = np.meshgrid(ACROSS, DOWN)
    return test(x, z), ACROSS, DOWN


def closed(quads):
    edges = np.concatenate([quads[:, [i, (i + 1) % 4]] for i in range(4)])
    _, count = np.unique(np.sort(edges, 1), axis=0, return_counts=True)
    return (count == 2).all()


def volume(v, q):
    a, b, c, d = (v[q[:, i]] for i in range(4))
    return float((a * (np.cross(b, c) + np.cross(c, d))).sum() / 6)


def test_a_cover_has_the_outline_of_both_sides():
    front = seen(lambda x, z: (abs(x) < 0.05 + 0.2 * (0.8 - z)) & (abs(z - 0.6) < 0.2))
    side = seen(lambda y, z: (abs(y - 0.1) < 0.08) & (abs(z - 0.62) < 0.2))  # drawn a little higher
    v, q = cover.body(front, side)
    assert closed(q) and volume(v, q) > 0
    assert np.ptp(v[:, 0]) == pytest.approx(0.26, abs=0.02)
    assert np.ptp(v[:, 1]) == pytest.approx(0.16, abs=0.02)
    assert (v[:, 2].min(), v[:, 2].max()) == pytest.approx((0.4, 0.8), abs=0.02)
    assert v[:, 1].mean() == pytest.approx(0.1, abs=0.01)


def test_an_arch_stays_open_and_a_sleeve_is_round_along_its_length():
    arch = seen(lambda x, z: (abs(np.hypot(x, z - 0.5) - 0.2) < 0.03) & (z > 0.5))
    strip = seen(lambda y, z: (abs(y) < 0.05) & (z > 0.5) & (z < 0.73))
    v, _ = cover.body(arch, strip)
    assert not ((abs(v[:, 0]) < 0.1) & (v[:, 2] < 0.6)).any()
    sleeve = seen(lambda x, z: (x > 0.1) & (x < 0.4) & (abs(z - 0.7) < 0.04))
    end = seen(lambda y, z: np.hypot(y, z - 0.7) < 0.04)
    v, q = cover.body(sleeve, end)
    ring = v[abs(v[:, 0] - 0.25) < 0.01]
    assert np.hypot(ring[:, 1], ring[:, 2] - 0.7).min() > 0.03 and closed(q)


def test_a_part_that_only_one_view_knows_is_an_error():
    nothing = seen(lambda x, z: (x > 0.4) & (z > 0.99) & (x < 0.4))
    with pytest.raises(ValueError):
        cover.body(seen(lambda x, z: abs(x) < 0.1), nothing)


def test_the_way_asks_for_the_whole_figure_but_locks_nothing():
    covers = ["head", "hair_back", "skirt", "shoe_L", "tail"]
    assert steps.left("cover", covers) == []
    assert steps.left("hair", covers) == ["head", "hair_back"]
    assert steps.left("last", covers) == covers
    state = steps.new()
    with pytest.raises(ValueError, match="看新图"):
        steps.on(state, "比例和原画一致", "b", "a")
    with pytest.raises(ValueError, match="看到了什么"):
        steps.on(state, "可以", "a", "a")
    state = steps.on(state, "比例和原画一致", "a", "a")
    assert state["step"] == "head" and "整块" in steps.told(state)
    state = steps.on(state, "外轮廓对上了", "a", "a")
    assert state["step"] == "head" and "分层" in steps.told(state)
    state = steps.on(steps.on(state, "眼皮压着眼睛", "a", "a"), "鼻尖和嘴角对了", "a", "a")
    assert state["step"] == "hair" and state["round"] == 0


def test_only_what_is_grossly_off_is_named():
    drawn = np.zeros((200, 200), int)
    drawn[50:150, 50:150] = 7
    drawn[150:, 50:150] = -1  # drawn, but no part of it was cut out
    near, thin, long = np.zeros((3, 200, 200), int)
    near[51:151, 51:151] = 7
    thin[50:150, 50:90] = 7
    long[50:200, 50:150] = 7
    ids = {"skirt": 7}
    assert steps.off(ids, {"left": drawn}, {"left": near}, 180) == []
    assert steps.off(ids, {"left": drawn}, {"left": long}, 180) == []
    ((part, side, lack, much),) = steps.off(ids, {"left": drawn}, {"left": thin}, 180)
    assert (part, side, much) == ("skirt", "侧面", 0) and lack == pytest.approx(0.59, abs=0.02)


def test_the_close_look_goes_where_the_step_is():
    wanted = ["head", "hair_back", "skirt", "hand_L", "shoe_L"]
    assert steps.near("head", wanted) == ["head"]
    assert steps.near("clothes", wanted) == ["skirt"]
    assert steps.near("last", wanted, [("shoe_L", "侧面", 0.5, 0)]) == ["shoe_L"]
