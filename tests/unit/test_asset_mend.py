# SPDX-License-Identifier: GPL-3.0-only
"""A head hurt on one side is made again from the other, and one hurt on both is left to whoever looks."""

import numpy as np
import pytest

from mrelay.asset import around, mend
from test_asset_around import CHIN, FAR, drawing, head


def skull(n=24, shuffled=True):
    """An ellipsoid of quads, its middle line on x = 0, numbered at random: nothing may hang on the order."""
    a, b = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.linspace(-1.35, 1.35, n // 2), indexing="ij")
    p = np.stack([np.cos(b) * np.sin(a), -1.1 * np.cos(b) * np.cos(a), 1.2 * np.sin(b) + 1.2], -1).reshape(
        -1, 3
    )
    m = n // 2
    f = [
        (i * m + j, (i + 1) % n * m + j, (i + 1) % n * m + j + 1, i * m + j + 1)
        for i in range(n)
        for j in range(m - 1)
    ]
    if shuffled:
        new = np.random.default_rng(3).permutation(len(p))
        q = np.empty_like(p)
        q[new] = p
        p, f = q, [tuple(int(new[k]) for k in face) for face in f]
    return p, f


def dent(p, sides=(1,), deep=0.12):
    out = p.copy()
    for s in sides:
        out[:, 0] -= (
            s
            * deep
            * np.exp(-(((p[:, 0] - 0.7 * s) / 0.3) ** 2) - ((p[:, 2] - 0.8) / 0.3) ** 2)
            * (p[:, 1] < -1e-6)
        )
    return out


def test_every_point_finds_its_like_though_one_side_is_dented():
    good, faces = skull()
    like, _ = mend.pairs(dent(good), faces, 1.0)
    assert (like >= 0).all()
    assert good[like] == pytest.approx(good * [-1, 1, 1])


@pytest.mark.parametrize(("side", "bad"), [(1, "左"), (-1, "右")])
@pytest.mark.parametrize("deep", [0.12, -0.12])  # in and out
def test_the_hurt_side_is_found_and_made_good(side, bad, deep):
    good, faces = skull()
    hurt = dent(good, (side,), deep)
    like, where = mend.uneven(hurt, faces, 1.0)
    assert mend.worse(hurt, faces, 1.0, like, where) == bad
    new = mend.mended(hurt, faces, like, where, bad)
    left = np.linalg.norm(new - good, axis=1)
    assert left.mean() < 0.1 * np.linalg.norm(hurt - good, axis=1).mean()
    assert (new[hurt[:, 0] * side < -1e-6] == hurt[hurt[:, 0] * side < -1e-6]).all()  # the good side stays


def test_the_drawing_decides_before_the_surface_does():
    good, faces = skull()
    hurt = dent(good)
    like, where = mend.uneven(hurt, faces, 1.0)
    wanted = mend.mended(hurt, faces, like, where, "右")
    assert mend.worse(hurt, faces, 1.0, like, where, lambda p: np.abs(p - wanted).mean() * 10) == "右"


def test_a_hurt_on_both_sides_is_refused_and_the_way_on_is_told():
    good, faces = skull()
    for p in (good, dent(good, (1, -1))):
        with pytest.raises(ValueError, match=r"asset\.push"):
            mend.uneven(p, faces, 1.0)


def test_a_head_wired_otherwise_on_one_side_is_refused():
    good, faces = skull()
    bent = good.copy()
    left = good[:, 0] > 0.05
    bent[left] += np.random.default_rng(1).normal(0, 0.08, (left.sum(), 3))
    with pytest.raises(ValueError, match=r"布线|半个头"):
        mend.uneven(bent, [f for f in faces if good[list(f), 0].mean() < 0.3], 1.0)


def test_two_like_cheeks_look_alike_and_a_dent_does_not():
    own = head()
    one, two = (around.clay(own, CHIN, FAR, t, high=160) for t in (45, -45))
    both = (one < 1).all(-1) & (two[:, ::-1] < 1).all(-1)
    assert np.abs(one - two[:, ::-1])[both].mean() < 0.03
    assert 0.08 <= one[both].min() < one[both].max() <= 0.95
    views = around.measures(own, CHIN, FAR, drawing(own))[1]
    page = around.look(own, CHIN, FAR, views, high=160)
    assert page.shape == (320, 4 * int(4.2 * 160 / 3.9), 3)
    blue = (page == (0.1, 0.45, 1.0)).all(-1)
    assert blue[:160].any() and blue[160:].any()
