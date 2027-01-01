# SPDX-License-Identifier: GPL-3.0-only
"""Eyes made from layers of a drawing, on a small curved face with an opening for each eye."""

import numpy as np
import pytest

from mrelay.asset import checks, eyes, wires

MARKS = {
    "chin": -1.0,
    "eye": [0.5, 0.0, 0.0],
    "mouth": [0, 0, -0.7],
    "nose": [0, 0, -0.4],
    "ear": [1.2, 0.5, -0.3],
}
HIGH, WIDE = 300, 600
Y, X = np.mgrid[:HIGH, :WIDE] + 0.5


def face(around=24, out=9):
    """Two halves of a bent skin, each of rings round the opening of an eye."""
    a = np.arange(around) / around * 2 * np.pi
    points, quads = [], []
    for side in (1, -1):
        k = len(points) * len(a)
        for t in np.linspace(0, 1, out):
            x, z = (0.2 + 0.28 * t) * np.cos(a) + 0.5, (0.1 + 0.7 * t) * np.sin(a)
            points.append(np.c_[x * side, 0.35 * x**2 + 0.05 * z**2, z])
        for r in range(out - 1):
            for i in range(around):
                n = (i + 1) % around
                q = [
                    k + r * around + i,
                    k + r * around + n,
                    k + (r + 1) * around + n,
                    k + (r + 1) * around + i,
                ]
                quads.append(q if side == 1 else q[::-1])
    return np.concatenate(points), quads


def layer(there, colour=(0.3, 0.3, 0.6)):
    return np.dstack([np.broadcast_to(colour, (*there.shape, 3)), there.astype(float)])


def drawing(spikes=(), lights=((-12, -18, 6),)):
    """Both eyes on one page, mirrored, one unit of the face being 250 pixels."""
    out = {n: np.zeros((HIGH, WIDE), bool) for n in eyes.LAYERS}
    for side in (1, -1):
        u, v = (X - 300) * side - 125, Y - 150
        edge = 30 * (1 - (u / 52) ** 2)
        out["eyewhite"] |= (abs(u) < 50) & (abs(v) < edge)
        out["iris"] |= np.hypot(u / 24, v / 28) < 1
        out["lashup"] |= (abs(u) < 56) & (v + edge < 2) & (v + edge > -12)
        for at, long in spikes:
            there = (abs(u - at) < 3 * (1 - (-34 - v) / long)) & (v < -34) & (v > -34 - long)
            out["lashup"] |= there
        out["lashlow"] |= (abs(u) < 40) & (abs(v - edge) < 1.5)
        for a, b, r in lights:
            out["highlight"] |= np.hypot(u - a, v - b) < r
    return {n: layer(m) for n, m in out.items()}


@pytest.fixture(scope="module")
def made():
    points, quads = face()
    return points, quads, *eyes.both(points, quads, MARKS, drawing())


def test_every_layer_becomes_a_light_sheet_of_quads(made):
    _, _, _, right, left = made
    assert set(right) == set(left) == {*eyes.LAYERS, "shade"}
    for p, quads, places in right.values():
        assert len(p) == len(places) and all(len(q) == 4 for q in quads) and np.isfinite(p).all()
    assert checks.judged([checks.found(c, v) for c, v in eyes.measures(right).items()]) == []


def test_the_sheets_lie_one_behind_the_other(made):
    _, _, _, right, _ = made
    depth = {n: np.median(right[n][0][:, 1]) for n in right}
    assert depth["lashup"] < depth["shade"]
    assert depth["highlight"] < depth["iris"] < depth["eyewhite"]


def test_an_iris_stands_where_it_is_drawn(made):
    _, _, head, right, left = made
    rim = head[wires.openings(head, made[1], MARKS)["eye_L"][0][1]]
    unit = np.ptp(rim[:, 0]) / 100  # the white is 100 pixels wide
    for sheets, side in ((right, 1), (left, -1)):
        p = sheets["iris"][0]
        assert np.ptp(p[:, 2]) == pytest.approx(56 * unit, rel=0.05)
        assert p[:, 0].mean() == pytest.approx(side * (rim[:, 0].min() + rim[:, 0].max()) / 2, abs=2 * unit)


def test_the_lids_go_to_the_drawing_and_stay_symmetric(made):
    points, quads, head, _, _ = made
    before, now = (q[wires.openings(q, quads, MARKS)["eye_L"][0][1]] for q in (points, head))
    assert np.ptp(now[:, 2]) > 1.1 * np.ptp(before[:, 2])  # drawn wider open than the face had it
    assert not wires.flaws(head, quads)
    far = abs(points[:, 2]) > 0.5
    assert np.allclose(points[far], head[far])
    mirrored = head * [-1, 1, 1]
    assert max(((head - p) ** 2).sum(1).min() for p in mirrored) < 1e-6


def test_each_eye_has_its_own_half_of_the_picture(made):
    _, _, _, right, left = made
    assert (right["iris"][2][:, 0] > WIDE / 2).all() and (left["iris"][2][:, 0] < WIDE / 2).all()


def test_the_white_shows_no_hole_where_the_opening_is_taller():
    points, quads = face()
    some = drawing()
    places = eyes.both(points, quads, MARKS, some)[1]["eyewhite"][2].astype(int)
    assert (some["eyewhite"][places[:, 1], places[:, 0], 3] == 1).all()


def test_spikes_and_lights_are_single_pieces():
    points, quads = face()
    bare = eyes.both(points, quads, MARKS, drawing())[1]
    full = eyes.both(points, quads, MARKS, drawing(((-20, 24), (20, 24)), ((-12, -18, 6), (8, 10, 4))))[1]
    assert len(full["lashup"][1]) == len(bare["lashup"][1]) + 2 * 3
    assert len(full["highlight"][1]) == 2 * len(bare["highlight"][1])


def test_what_is_missing_is_said():
    points, quads = face()
    some = drawing()
    with pytest.raises(ValueError, match="iris"):
        eyes.both(points, quads, MARKS, {n: a for n, a in some.items() if n != "iris"})
    with pytest.raises(ValueError, match="one size"):
        eyes.both(points, quads, MARKS, some | {"iris": some["iris"][:-10]})


def test_a_carved_eyeball_is_turned_down():
    u, v = np.mgrid[-1:1:20j, -1:1:20j]
    ball = np.c_[u.ravel(), -np.sqrt(np.maximum(0, 2.2 - u**2 - v**2)).ravel(), v.ravel()]
    assert checks.BY_CODE["IRIS_CARVED"].fails(eyes.carved(ball))
    assert not checks.BY_CODE["IRIS_CARVED"].fails(eyes.carved(ball * [1, 0.1, 1]))
