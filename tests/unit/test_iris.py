# SPDX-License-Identifier: GPL-3.0-only
"""Eyes painted here, so everything about them is known; no colour may make a difference."""

import numpy as np
import pytest

from mrelay.vision import iris

SKIN, WHITE, INK = (0.99, 0.88, 0.82), (0.98, 0.98, 0.99), (0.16, 0.08, 0.1)
COLOURS = {
    "blue": (0.25, 0.4, 0.85),
    "gold": (0.85, 0.6, 0.15),
    "pink": (0.85, 0.25, 0.5),
    "green": (0.2, 0.6, 0.35),
}


def face(colour, turn=0.0, apart=90.0, pupil=True):
    """Two eyes at a distance, the head leaning; every pixel is the mean of nine. (picture, both pupils)"""
    middle, c, s = np.array([110.0, 80.0]), np.cos(turn), np.sin(turn)
    y, x = np.indices((160 * 3, 220 * 3)) / 3 + 1 / 6
    u, v = (x - middle[0]) * c + (y - middle[1]) * s, -(x - middle[0]) * s + (y - middle[1]) * c
    p = np.ones((*x.shape, 3)) * SKIN
    for side in (-1, 1):
        a, b = (u - side * apart / 2) / apart, v / apart
        lid = -0.1 + 0.5 * a**2
        p[(b > lid) & (b < 0.13 - 0.55 * a**2)] = WHITE
        ball = (a / 0.14) ** 2 + (b / 0.17) ** 2 < 1
        ball &= (b > lid) & (b < 0.125)
        p[ball] = np.array(colour) * 1.1
        p[ball & (b < -0.01)] = np.array(colour) * 0.65  # the shade of the lid
        if pupil:
            p[(a / 0.025) ** 2 + ((b - 0.02) / 0.045) ** 2 < 1] = np.array(colour) * 0.25
        p[(b <= lid) & (b > lid - 0.06 + 0.1 * a**2) & (np.abs(a) < 0.26)] = INK
        p[((a - 0.03) ** 2 + (b + 0.05) ** 2) < 0.018**2] = 1
    p = np.clip(p, 0, 1).reshape(160, 3, 220, 3, 3).mean((1, 3))
    over = np.array([c, s]) * apart / 2
    return p, np.array([middle - over, middle + over]) - 0.5  # whole numbers are the middles of pixels


@pytest.mark.parametrize("turn", [0.0, -0.35])
@pytest.mark.parametrize("name", list(COLOURS))
def test_an_eye_is_measured_whatever_its_colour(name, turn):
    rgb, at = face(COLOURS[name], turn)
    down = np.array([-np.sin(turn), np.cos(turn)])
    for spot in at:
        got, _, _, masks = iris.read(rgb, spot + np.array([2, -1.5]), turn, 90.0)
        assert abs(got["iris"]["wide"] - 0.28 * 90) < 2
        assert abs((np.array(got["iris"]["centre"]) - spot) @ [np.cos(turn), np.sin(turn)]) < 1
        assert np.hypot(*(got["pupil"]["centre"] - (spot + 0.02 * 90 * down))) < 1.5
        assert len(got["lights"]) == 1 and got["lash"] and masks["white"].any()


def test_the_place_pointed_at_may_be_off():
    rgb, at = face(COLOURS["blue"])
    ones = [iris.read(rgb, at[0] + d, 0.0, 90.0)[0]["iris"] for d in ([0, 0], [4, 0], [-3, 3], [0, -4])]
    assert np.ptp([one["wide"] for one in ones]) < 1.5
    assert np.ptp([one["centre"] for one in ones], axis=0).max() < 1


def test_an_eye_without_a_pupil_says_so():
    for colour in COLOURS.values():
        rgb, at = face(colour, pupil=False)
        assert iris.read(rgb, at[0], 0.0, 90.0)[0]["pupil"] is None


# In shares of the distance between the eyes, from the middle of an eye: a brow, a crease, two points of the
# lash that stand off its outer end.
def brow(a):
    return -0.44 + 0.45 * a**2


def crease(a):
    return -0.215 + 0.5 * a**2


TUFTS = (((0.17, -0.12), (0.22, -0.21)), ((0.215, -0.1), (0.3, -0.155)))


def over(colour, turn=0.0, apart=90.0, strand=False):
    """The same eyes with everything over them. (picture, both pupils, its axes)"""
    size = 230, 220
    down = 60  # more room above
    small, at = face(colour, turn, apart)
    p = np.ones((*size, 3)) * SKIN
    p[down : down + 160] = small
    at = at + np.array([0, down])
    axes = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    y, x = np.indices((size[0] * 3, size[1] * 3)) / 3 + 1 / 6 - 0.5
    q = np.stack([x, y], 2)
    big = np.repeat(np.repeat(p, 3, 0), 3, 1)
    for side, spot in zip((-1, 1), at, strict=True):
        a, b = np.moveaxis((q - spot) @ axes.T / apart, 2, 0)
        a = a * side
        big[(np.abs(b - crease(a)) < 0.008) & (np.abs(a) < 0.17)] = np.array(SKIN) * 0.72
        big[(np.abs(b - brow(a)) < 0.022) & (np.abs(a) < 0.21)] = np.array(colour) * 0.6
        for root, tip in np.array(TUFTS):
            along = tip - root
            t = ((a - root[0]) * along[0] + (b - root[1]) * along[1]) / (along @ along)
            aside = np.abs((a - root[0]) * along[1] - (b - root[1]) * along[0]) / np.hypot(*along)
            big[(t > -0.3) & (t < 1) & (aside < 0.014 * (1 - t))] = INK
        if strand:  # hair falls over a part of the brow
            big[(np.abs(a - 0.02 - 0.1 * b) < 0.03) & (b < -0.3)] = np.array(colour) * 0.8
    return big.reshape(size[0], 3, size[1], 3, 3).mean((1, 3)), at, axes


@pytest.mark.parametrize(
    ("name", "turn", "strand"),
    [("blue", 0.0, False), ("gold", -0.3, True), ("pink", 0.0, True), ("green", 0.3, False)],
)
def test_what_is_over_the_eye_can_be_built_from_its_numbers(name, turn, strand):
    rgb, at, axes = over(COLOURS[name], turn, 90.0, strand)
    for side, spot in zip((-1, 1), at, strict=True):
        got = iris.read(rgb, spot, turn, 90.0, outer=side)[0]

        def there(p, spot=spot, side=side):
            return (np.asarray(p) - spot) @ axes.T / 90.0 * [side, 1]

        for part, true, half, reach in (("brow", brow, 0.022, 0.21), ("crease", crease, 0.008, 0.17)):
            a, b = there(got[part]["line"]).T
            assert np.abs(b - true(a))[1:-1].max() * 90 < 0.8, part
            assert a[0] < 0.05 - reach and a[-1] > reach - 0.05 and (np.diff(a) > 0).all(), part
            assert abs(np.median(got[part]["thick"]) - 2 * half * 90) < 1.0, part
        lash = got["lash"]
        assert there(lash["line"][0])[0] < there(lash["line"][-1])[0]
        # the outermost one may as well be the end of the band
        tips = there([one["tip"] for one in lash["tufts"]] + lash["line"][-1:])
        for _, tip in TUFTS:
            assert np.hypot(*(tips - tip).T).min() * 90 < 2.5


def test_a_face_without_brow_or_crease_says_so():
    rgb, at = face(COLOURS["blue"])
    got = iris.read(rgb, at[0], 0.0, 90.0)[0]
    assert got["brow"] is None and got["crease"] is None and got["lash"]["tufts"] == []
