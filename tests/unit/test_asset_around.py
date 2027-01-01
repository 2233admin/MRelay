# SPDX-License-Identifier: GPL-3.0-only
"""A head is measured from all round by its polygons."""

import numpy as np
import pytest

from mrelay.asset import around, checks

CHIN, FAR = 1.4, 0.08


def ball(centre, radii, n=40, push=None):
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n + 1), np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1))
    p = np.stack([np.cos(b) * np.sin(a), -np.cos(b) * np.cos(a), np.sin(b)], -1) * radii + centre
    if push:
        p = push(p)
    q = [p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]]
    return np.concatenate(
        [np.stack([q[0], q[1], q[2]], 2).reshape(-1, 3, 3), np.stack([q[0], q[2], q[3]], 2).reshape(-1, 3, 3)]
    )


def head(push=None, neck=0.0, wide=0.95):
    """In units of eye to chin: a skull of an ellipsoid and a neck."""
    made = [
        ball((0, 0, 1.2), (wide, 1.1, 1.2), push=push),
        ball((0, 0.25 + neck, -0.3), (0.35, 0.35, 1.2), 24),
    ]
    return np.concatenate(made) * FAR + np.array([0, 0, CHIN])


def drawing(shapes, size=300):
    """Its cleaned views: cut out of its own outline, the unit 0.2 and the chin at 0.64 of the picture."""
    masks = {}
    for name, turn in around.DRAWN.items():
        up = (0.64 * size - np.arange(size) - 0.5) / (0.2 * size)
        low, high = around.edges(shapes, CHIN, FAR, turn, up=up)
        x = (np.arange(size) + 0.5 - size / 2) / (0.2 * size)
        masks[name] = (x[None] >= np.nan_to_num(low, nan=9)[:, None]) & (
            x[None] <= np.nan_to_num(high, nan=-9)[:, None]
        )
    return masks


def worst(shapes, masks, code, family=None):
    return max(v for c, v, _ in around.measures(shapes, CHIN, FAR, masks, family)[0] if c == code)


def test_a_head_fits_the_views_drawn_from_it():
    own = head()
    made, views = around.measures(own, CHIN, FAR, drawing(own))
    assert checks.judged([checks.found(*q) for q in made if q[0] != "LOWER_FACE"]) == []
    assert worst(own, drawing(own), "AROUND_FACE") < 0.03
    assert views["turn"]["turn"] in (40, 45, 50)
    assert around.picture(views).shape[2] == 3


def test_a_neck_set_back_is_told_and_the_face_is_not_blamed():
    masks = drawing(head())
    assert worst(head(neck=0.25), masks, "AROUND_NECK") > 0.14
    assert worst(head(neck=0.25), masks, "AROUND_FACE") < 0.08


def test_a_lower_face_that_falls_back_is_found_from_the_side():
    def back(p):
        p = p.copy()
        p[..., 1] += 0.3 * np.clip(1.2 - p[..., 2], 0, 1) * (p[..., 1] < 0)
        return p

    masks = drawing(head())
    assert checks.BY_CODE["AROUND_FACE"].fails(worst(head(back), masks, "AROUND_FACE"))
    assert around.lower(head(back), CHIN, FAR) > around.lower(head(), CHIN, FAR) + 0.1


def test_one_cheek_pushed_out_is_uneven():
    def bulge(p):
        p = p.copy()
        p[..., 0] += 0.15 * np.exp(-(((p[..., 0] - 0.8) / 0.3) ** 2) - ((p[..., 2] - 1) / 0.3) ** 2)
        return p

    assert around.uneven(head(), CHIN, FAR)[0] < 0.005
    assert checks.BY_CODE["AROUND_EVEN"].fails(around.uneven(head(bulge), CHIN, FAR)[0])


def test_a_hollow_no_outline_shows_is_found_on_the_surface():
    def hollow(p):
        p = p.copy()
        p[..., 1] += (
            0.25
            * np.exp(-(((np.abs(p[..., 0]) - 0.35) / 0.2) ** 2) - ((p[..., 2] - 0.8) / 0.2) ** 2)
            * (p[..., 1] < 0)
        )
        return p

    rng = np.random.default_rng(3)
    family = []
    for _ in range(14):
        a, b = rng.normal(0, 0.04, 2)

        def vary(p, a=a, b=b):
            return p * np.array([1 + a, 1 + b, 1]) + np.array([0, b * 0.5, 0]) * p[..., 2:]

        family.append(around.relief(head(vary), CHIN, FAR))
    family = np.array(family)
    gate = checks.BY_CODE["AROUND_ODD"]
    assert not gate.fails(around.odd(around.relief(head(), CHIN, FAR), family)[0])
    assert gate.fails(around.odd(around.relief(head(hollow), CHIN, FAR), family)[0])


@pytest.mark.parametrize("tilt", around.TILTS)
def test_places_are_seen_the_right_way_round(tilt):
    nose = np.array([[[0, -1.0, 0], [0.01, -1, 0], [0, -1, 0.01]]])
    assert around.seen(nose, 90, tilt)[0, 0, 0] == pytest.approx(-1)  # a side view looks to the left
    below = around.seen(nose, 0, tilt)[0, 0, 2]
    assert np.sign(round(below, 6)) == -np.sign(tilt)  # from above, what is in front lies lower


def test_a_crease_in_a_cheek_is_found_without_other_heads():
    def creased(p):
        p = p.copy()
        up = np.exp(-(((p[..., 2] - 0.4) / 0.12) ** 2) - ((np.abs(p[..., 0]) - 0.55) / 0.2) ** 2)
        p[..., 1] += 0.2 * up * (p[..., 1] < 0)
        return p

    gate = checks.BY_CODE["CHEEK_DENT"]
    assert not gate.fails(around.dented(head(), CHIN, FAR)[0])
    bend, height, across = around.dented(head(creased), CHIN, FAR)
    assert gate.fails(bend)
    assert height == pytest.approx(0.4, abs=0.2) and abs(across) == pytest.approx(0.55, abs=0.25)
