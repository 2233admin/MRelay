# SPDX-License-Identifier: GPL-3.0-only
"""What goes through what, on bodies whose answer can be worked out."""

import numpy as np
import pytest

pytest.importorskip("mathutils.bvhtree")
pytest.importorskip("bpy")

from mrelay.vision import touch


def ball(radius=1.0, middle=(0, 0, 0), tall=24, round_=48, squash=(1, 1, 1)):
    a = np.linspace(0, np.pi, tall + 1)[1:-1]
    b = np.linspace(0, 2 * np.pi, round_, endpoint=False)
    ring = np.stack(
        [np.sin(a)[:, None] * np.cos(b), np.sin(a)[:, None] * np.sin(b), np.cos(a)[:, None] + 0 * b], 2
    )
    p = np.concatenate([[[0, 0, 1]], ring.reshape(-1, 3), [[0, 0, -1]]]) * radius * squash + middle
    n = np.arange((tall - 1) * round_).reshape(tall - 1, round_) + 1
    m = np.roll(n, -1, 1)
    t = [
        np.stack([np.zeros(round_, int), n[0], m[0]], 1),
        np.stack([m[-1], n[-1], 0 * n[-1] + len(p) - 1], 1),
    ]
    t += [
        np.stack([n[:-1], n[1:], m[1:]], 2).reshape(-1, 3),
        np.stack([n[:-1], m[1:], m[:-1]], 2).reshape(-1, 3),
    ]
    return p, np.concatenate(t)


def box(low, high):
    p = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    q = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
    t = [f for a, b, c, d in q for f in ((a, b, c), (a, c, d))]
    return p * (np.array(high) - low) + low, np.array(t)


def tube(radius, low, high, rows=24, round_=40):
    """A sleeve without a bottom or a lid."""
    b = np.linspace(0, 2 * np.pi, round_, endpoint=False)
    z = np.linspace(low, high, rows)
    p = np.stack(
        [np.tile(np.cos(b), rows) * radius, np.tile(np.sin(b), rows) * radius, np.repeat(z, round_)], 1
    )
    n = np.arange(rows * round_).reshape(rows, round_)
    m = np.roll(n, -1, 1)
    quads = np.stack([n[:-1], m[:-1], m[1:], n[1:]], 2).reshape(-1, 4)
    return p, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def test_inside_is_inside_beside_edges_and_corners_too():
    solid = touch.Solid(*box((-1, -2, 0), (1, 2, 1)))
    assert not solid.open
    p = np.random.default_rng(4).uniform(-3, 3, (3000, 3))
    far, near, way = solid.away(p)
    out = np.maximum(np.maximum([-1, -2, 0] - p, p - [1, 2, 1]), 0)
    outside = np.linalg.norm(out, axis=1)
    inside = np.minimum(p - [-1, -2, 0], [1, 2, 1] - p).min(1)
    assert far == pytest.approx(np.where(outside > 0, outside, -inside), abs=1e-5)
    assert near + way * far[:, None] == pytest.approx(p, abs=1e-5)
    assert np.isinf(solid.away([[0, 0, 5]], 1.0)[0][0])


def test_a_sheet_has_a_back_but_nothing_beyond_its_rim():
    sheet = touch.Solid([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    far, *_ = sheet.away([[0.2, 0.1, 0.3], [0.2, 0.1, -0.3], [3, 0, -0.1]])
    assert far[:2] == pytest.approx([0.3, -0.3]) and far[2] > 0 and sheet.open


def test_two_bodies_are_told_apart():
    a = touch.Solid(*ball())
    deep = touch.between(a, touch.Solid(*ball(middle=(1.7, 0, 0))))
    assert deep["deep"] == pytest.approx(0.3, abs=0.01) and deep["at"][0] == pytest.approx(1, abs=0.31)
    assert deep["faces"] > 0 and min(deep["inside"]) > 0 and deep["whole"] == 0
    assert touch.between(a, touch.Solid(*ball(middle=(2.05, 0, 0)))) is None
    small = touch.between(a, touch.Solid(*ball(0.2, (0.1, 0, 0))))  # nothing crosses, and yet
    assert small["whole"] == 2 and small["faces"] == 0 and 0.85 < small["deep"] < 1
    # a needle through a plate: no point of either lies in the other
    plate, needle = (
        touch.Solid(*box((-2, -2, 0), (2, 2, 0.02))),
        touch.Solid(*box((-0.01, -0.01, -1), (0.01, 0.01, 1))),
    )
    cut = touch.between(plate, needle)
    assert cut["inside"] == [0, 0] and cut["faces"] > 0 and cut["at"][2] == pytest.approx(0, abs=0.1)
    resting = touch.Solid(*box((-1, -1, 0.02), (1, 1, 1)))
    assert touch.between(plate, resting, 1e-4) is None  # standing on it is no fault


@pytest.mark.parametrize(
    "body",
    [ball(1.0, squash=(1.25, 0.95, 1.6)), box((-1.02, -0.9, -0.7), (1.02, 0.9, 0.7))],
    ids=["torso", "crate"],
)
def test_a_sleeve_is_pushed_out_and_stays_smooth(body):
    p, t = tube(1.1, -1.2, 1.2)
    other = touch.Solid(*body)
    assert touch.between(touch.Solid(p, t), other)
    new, far, left = touch.pushed(p, t, [other], gap=0.02)
    assert left == 0 and touch.between(touch.Solid(new, t), other) is None
    assert other.away(new)[0].min() > 0.02 - 1e-3
    # Straight outward to where the body is widest is enough.
    need = max(np.linalg.norm(other.points[:, :2], axis=1).max() - 1.1, 0) + 0.02
    assert far.max() < 1.5 * need
    edges = touch.Solid(p, t).edges
    longer = np.linalg.norm(new[edges[:, 0]] - new[edges[:, 1]], axis=1) / np.linalg.norm(
        p[edges[:, 0]] - p[edges[:, 1]], axis=1
    )
    assert longer.max() < 3.2 and longer.min() > 0.45  # over the sharp corners of the crate it is 3
    _, far, left = touch.pushed(p, t, [other], gap=0.02, most=0.5 * need)
    assert far.max() < 0.5 * need + 1e-9 and left > 0  # what it may not do it says


def test_what_is_free_does_not_move():
    p, t = tube(1.3, -1, 1)
    new, far, left = touch.pushed(p, t, [touch.Solid(*ball())])
    assert far.max() == 0 and left == 0 and np.array_equal(new, p)
