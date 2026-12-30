# SPDX-License-Identifier: GPL-3.0-only
"""Taking pictures apart, on pictures that are painted here and so are known to the pixel."""

import numpy as np
import pytest

from mrelay.vision import see

INK = (0.1, 0.08, 0.1)


def _at(size):
    y, x = np.mgrid[: size[0], : size[1]] + 0.5
    return y, x


def mug(paper=(1, 1, 1), ink=True):
    """A red mug with a yellow band and a handle one can see through."""
    y, x = _at((300, 400))
    out = np.ones((300, 400, 3)) * paper
    body = (x > 80) & (x < 260) & (y > 60) & (y < 260)
    ring = np.hypot(x - 260, y - 150)
    handle = (ring < 70) & (ring > 42) & (x >= 260)
    band = body & (y > 130) & (y < 170)
    out[body | handle] = (0.8, 0.15, 0.12)
    out[body & (x > 200)] = (0.62, 0.1, 0.1)  # its shadow side
    out[band] = (0.95, 0.8, 0.2)
    there = body | handle
    if ink:
        for edge in (np.abs(y - 130), np.abs(y - 170)):
            out[body & (edge < 1.5)] = INK
        out[(np.abs(x - 260) < 1.5) & (y > 60) & (y < 260)] = INK
    return out, there, (ring < 42) & (x >= 261.5)


def robot():
    """Grey body, blue head with two white eyes, orange arms, on a paper that gets darker downwards."""
    y, x = _at((420, 300))
    out = np.repeat((0.97 - 0.05 * y / 420)[..., None], 3, 2)
    parts = [
        ((x > 90) & (x < 210) & (y > 160) & (y < 380), (0.55, 0.57, 0.6)),
        ((x > 105) & (x < 195) & (y > 60) & (y < 160), (0.2, 0.4, 0.8)),
        ((x > 50) & (x < 90) & (y > 170) & (y < 320), (0.95, 0.5, 0.1)),
        ((x > 210) & (x < 250) & (y > 170) & (y < 320), (0.95, 0.5, 0.1)),
    ]
    there = np.zeros(x.shape, bool)
    for on, colour in parts:
        out[on] = colour
        there |= on
    for cx in (130, 170):
        out[np.hypot(x - cx, y - 105) < 12] = (0.96, 0.96, 0.96)
    return out, there


def test_the_thing_is_told_from_the_paper():
    rgb, there, hole = mug()
    mask, inside = see.thing(rgb)
    assert (mask & ~hole == there).mean() > 0.998
    assert len(inside) == 1 and (inside[0] & hole).sum() > 0.98 * hole.sum()
    rgb, there = (
        robot()
    )  # paper of more than one shade; the eyes have its colour and are no holes in the thing
    mask, inside = see.thing(rgb)
    assert (mask == there).mean() > 0.999 and len(inside) == 2
    rgb, there, _ = mug(paper=(0.3, 0.5, 0.35))
    assert (see.thing(rgb)[0] == there).mean() > 0.99 - 0.05
    alpha = there.astype(float)
    assert np.array_equal(see.thing(rgb * 0, alpha)[0] & ~see.thing(rgb * 0, alpha)[1][0], there)


def test_a_thing_that_reaches_the_border_is_still_the_thing():
    y, x = _at((200, 200))
    rgb = np.ones((200, 200, 3))
    there = (np.abs(x - 100) < 40) & (y > 60)  # cut off by the lower border
    rgb[there] = (0.2, 0.6, 0.3)
    assert np.array_equal(see.thing(rgb)[0], there)


@pytest.mark.parametrize("ink", [True, False])
def test_a_mug_is_cut_where_colours_or_lines_are(ink):
    rgb, _, hole = mug(ink=ink)
    mask = see.thing(rgb)[0] & ~hole
    number = see.pieces(rgb, mask)
    assert ((number > 0) == mask).all()
    rows = see.told(rgb, number)
    # above and below the band; the shadow side is no piece; the handle hangs on the body unless a line parts
    # them
    assert len(rows) == (4 if ink else 2), rows
    band = next(r for r in rows if r["colour"] == "#f2cc33")
    assert band["box"] == pytest.approx([80, 130, 260, 170], abs=2)
    x, y = band["at"]
    assert 90 < x < 250 and 140 < y < 160 and len(band["beside"]) == (2 if ink else 1)
    assert sum(r["share"] for r in rows) == pytest.approx(1, abs=0.002)


def test_a_robot_has_its_parts_and_finer_means_more():
    rgb, there = robot()
    number = see.pieces(rgb, there)
    rows = see.told(rgb, number)
    assert len(rows) == 6  # body, head, two arms, two eyes
    assert rows[0]["box"] == [90, 160, 210, 380]
    arms = [r for r in rows if r["colour"] == "#f2801a"]
    assert len(arms) == 2 and all(r["beside"] == [1] for r in arms)
    rgb[200:240, 100:200] += 0.05
    assert len(see.told(rgb, see.pieces(rgb, there))) == 6
    assert len(see.told(rgb, see.pieces(rgb, there, apart=0.02))) == 7


def test_callipers_and_the_middle_line():
    _, there = robot()
    rows = see.widths(there, 32)
    assert rows[1]["spans"] == [[105, 195]]
    arms = next(r for r in rows if 200 < r["y"] < 300)
    assert arms["spans"] == [[50, 250]]
    share, middle = see.even(there)
    assert share == 1 and middle == 150
    _, cup, _ = mug()
    assert see.even(cup)[0] < 0.9
    legs = np.zeros((50, 60), bool)
    legs[:, 10:20] = legs[:, 40:50] = True
    assert see.widths(legs, 3)[2]["spans"] == [[10, 20], [40, 50]]


def test_the_soft_edge_loses_the_colour_of_what_is_behind():
    y, x = _at((80, 90))
    share = np.clip(30.5 - np.hypot(x - 45, y - 40), 0, 4) / 4  # four pixels soft
    red, green = np.array([0.8, 0.1, 0.1]), np.array([0.0, 0.9, 0.2])
    mixed = red * share[..., None] + green * (1 - share[..., None])
    out = see.own_colour(mixed, share)
    assert np.abs(out[share > 0] - red).max() < 0.05 < np.abs(mixed[share > 0] - red).max()
    assert (out[share == 0] == mixed[share == 0]).all()
    assert (see.own_colour(mixed, share * 0) == mixed).all()
