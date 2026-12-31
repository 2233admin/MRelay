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
        got, _, masks = iris.read(rgb, spot + np.array([2, -1.5]), turn, 90.0)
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
