# SPDX-License-Identifier: GPL-3.0-only
"""A hollow or a swelling on both cheeks goes where somebody points at it, and a good cheek is let be."""

import numpy as np
import pytest

from mrelay.asset import around, fill

BOX = (20, 60, 0.25, 0.65)


def cheeks(k=4):
    """The chart of a standard head, and the other seven: nothing is known of the one that is mended."""
    every = fill.samples()
    return every[k], np.delete(every, k, 0)


def press(own, deep, turn=40, high=0.45):
    at = fill.places(own)
    far = np.hypot((fill.turned(at) - turn) / 14, (at[..., 2] - high) / 0.14)
    return own + deep * np.exp(-(far**2))


def edge(own, good):
    """What the drawing says of `own` along the cheek's edge at 45 degrees, where it was made from `good`."""
    out = [np.where(fill.CHEEK, fill.places(c) @ [1, -1, 0] / np.sqrt(2), -9) for c in (own, good)]
    high = fill.places(own)[..., 2], fill.places(good)[..., 2]
    read = [[o[np.abs(h - z) < 0.03].max() for z in fill.HIGH] for o, h in zip(out, high, strict=True)]
    return fill.line(own, *read)


def off(a, b):
    return np.nanmean(np.abs(a - b)[fill.CHEEK])


@pytest.mark.parametrize("k", range(8))
@pytest.mark.parametrize("deep", [-0.08, 0.08])
def test_a_hurt_pointed_at_is_found_with_its_way_and_most_of_its_depth(k, deep):
    good, others = cheeks(k)
    bad = press(good, deep)
    much = fill.hurt(bad, BOX, edge(bad, good), others)
    assert np.sign(much.flat[np.abs(much).argmax()]) == np.sign(deep)
    assert off(bad - much, good) < 0.75 * off(bad, good)


@pytest.mark.parametrize("k", range(8))
def test_a_good_cheek_pointed_at_gives_next_to_nothing(k):
    good, others = cheeks(k)
    assert np.abs(fill.hurt(good, BOX, edge(good, good), others)).max() < fill.LEAST


def test_nothing_is_taken_off_far_from_the_box():
    good, others = cheeks()
    bad = press(good, -0.08)
    much = fill.hurt(bad, BOX, family=others)
    at = fill.places(bad)
    away = (at[..., 2] > 1.0) | (fill.turned(at) > 85)
    assert np.abs(much[away]).max() < 0.003


def test_the_edge_of_the_drawing_tells_how_deep():
    good, _ = cheeks()
    bad = press(good, -0.08)
    seen = edge(bad, good)
    much, high = fill.bent(bad, seen)
    assert much < -0.02 and 0.3 < high < 0.6
    assert fill.bent(good, [(i, j, 0.02) for i, j, _ in seen])[0] == pytest.approx(0, abs=1e-6)


def test_the_drawing_helps_over_all_the_heads():
    with_it, without = [], []
    for k in range(8):
        good, others = cheeks(k)
        bad = press(good, -0.08)
        with_it.append(off(bad - fill.hurt(bad, BOX, edge(bad, good), others), good))
        without.append(off(bad - fill.hurt(bad, BOX, (), others), good))
    assert np.mean(with_it) < np.mean(without)


def sheet(own):
    """A mesh of the chart's directions, both sides."""
    at = fill.places(own)
    n, m = own.shape
    i = np.arange(n * m).reshape(n, m)
    quads = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    good = np.isfinite(own.ravel()[quads]).all(1)
    tris = np.r_[quads[good][:, [0, 1, 2]], quads[good][:, [0, 2, 3]]]
    points = at.reshape(-1, 3)
    return np.r_[points, points * [-1, 1, 1]], np.r_[tris, tris + n * m]


def test_the_points_of_a_mesh_go_where_the_chart_says_on_both_sides():
    good, others = cheeks()
    bad = press(good, -0.08)
    points, tris = sheet(bad)
    much = fill.hurt(bad, BOX, family=others)
    new = points
    for side in (1, -1):
        new = fill.filled(new, bad, much, side)
    half = len(points) // 2
    assert new[half:] == pytest.approx(new[:half] * [-1, 1, 1])
    assert new[:, 2] == pytest.approx(points[:, 2])  # level
    assert off(fill.chart(new[tris]), good) < 0.8 * off(fill.chart(points[tris]), good)
    still = np.abs(new - points).max(1) < 1e-4
    assert still.mean() > 0.3


def test_a_face_that_is_not_there_is_refused():
    with pytest.raises(ValueError, match="量不到"):
        fill.hurt(np.full(fill.CHEEK.shape, np.nan), BOX)


def test_the_cheek_is_shown_with_numbers_on_it():
    points, tris = sheet(cheeks()[0])
    page = around.cheek(points[tris], 0.0, 1.0, 0.0, high=260)
    plain, ruled = page[:260], page[260:]
    assert np.abs(plain[..., 0] - plain[..., 2]).max() < 1e-9  # grey
    assert (ruled[..., 2] - ruled[..., 0] > 0.5).sum() > 200  # blue numbers
    assert (ruled[..., 0] - ruled[..., 2] > 0.5).sum() > 200  # orange ones
