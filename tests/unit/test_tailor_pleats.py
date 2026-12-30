# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pytest

from mrelay.tailor import lay

PERIOD, WAIST, HIP, COUNT = 0.126, 0.031, 0.05, 10


def body():
    round_ = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    slices = []
    for z in np.arange(0.6, 1.2, 0.01):
        d = np.sin(np.clip((1.05 - z) / 0.218, 0, 1) * np.pi / 2)
        a, b = 0.105 + 0.065 * d, 0.085 + 0.035 * d
        slices.append(np.c_[a * np.cos(round_), b * np.sin(round_), np.full(120, z)])
    return np.vstack(slices)


def folded(side, u, y):
    wide = PERIOD * COUNT
    ring = np.array([[0, -0.4], [wide, -0.4], [wide, 0], [0, 0]])
    uv = np.c_[u, np.full(len(u), -y)]
    more = {"count": COUNT, "period": PERIOD, "waist": WAIST, "hip": HIP, "deep": 0.218, "body": body()}
    return lay.lay({"kind": "pleats", "side": side, "at": 1.05}, uv, ring, {}, **more)


def crossings(line):
    """How often a line in the plane runs through itself."""
    a, b = line[:-1], line[1:]

    def side(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )

    one, two, other, last = a[:, None], b[:, None], a[None], b[None]
    hit = (side(one, two, other) * side(one, two, last) < 0) & (
        side(other, last, one) * side(other, last, two) < 0
    )
    near = np.abs(np.subtract.outer(np.arange(len(a)), np.arange(len(a)))) < 2
    return int((hit & ~near).sum()) // 2


@pytest.mark.parametrize("y", [0.0, 0.1, 0.35])
def test_the_folded_cloth_never_runs_through_itself(y):
    points, _ = folded("front", np.arange(0, PERIOD * COUNT, 0.002), y)
    assert np.ptp(points[:, 2]) < 1e-9
    assert crossings(points[:, :2]) == 0
    assert crossings(np.array([[0, 0], [1, 1], [1, 0], [0, 1.0]])) == 1  # and the count does count


def test_front_and_back_meet_at_the_side_seams():
    ends = np.array([0.0, PERIOD * COUNT])
    front, back = folded("front", ends, 0.2)[0], folded("back", ends, 0.2)[0]
    gap = np.linalg.norm(front - back, axis=1)
    assert (gap > 0.0015).all() and (gap < 0.006).all()  # a little open, to be sewn


def test_the_cloth_starts_about_as_long_as_it_is():
    points, _ = folded("front", np.arange(0, 1.26, 0.002), 0.3)
    step = np.linalg.norm(np.diff(points, axis=0), axis=1) / 0.002
    assert np.median(step) == pytest.approx(1.05, abs=0.1)
    assert step.max() < 1.5
