# SPDX-License-Identifier: GPL-3.0-only
"""A sheet of views is measured before a head is built on it."""

import numpy as np
import pytest

from mrelay.asset import checks, views

SKIN, PAPER = (1.0, 0.87, 0.82), (1.0, 1.0, 1.0)


def sheet(front=(0, 0), levels=(0, 0, 0), arms="T", turned_back=1.0):
    """Four bare heads of ellipses. front = (roll in degrees, features aside in pixels)."""
    page = np.ones((420, 1400, 3)) * PAPER
    y, x = np.mgrid[:420, :1400] + 0.5
    for k, name in enumerate(("front", "turn", "side", "back")):
        cx, cy = 175 + 350 * k, 130
        a = np.radians(front[0] if name == "front" else 0)
        u, v = (x - cx) * np.cos(a) + (y - cy) * np.sin(a), (y - cy) * np.cos(a) - (x - cx) * np.sin(a)
        wide = 70 * (turned_back if name == "back" else 1)
        skin = (np.hypot(u / wide, v / 90) < 1) | ((abs(u) < 22) & (v > 0) & (v < 130))
        body = (abs(x - cx) < 50) & (y > 255)
        if arms == "T" and name != "side":
            body |= (abs(x - cx) < 172) & (y > 262) & (y < 290)
        page[skin], page[body] = SKIN, (0.6, 0.6, 0.65)
        if name != "back":
            down = levels[("front", "turn", "side").index(name)]
            aside = front[1] if name == "front" else {"turn": -20, "side": -45}[name]
            for e in (-28, 28) if name == "front" else (0,):
                page[np.hypot((u - e - aside) / 12, (v - 15 - down) / 9) < 1] = (0.2, 0.2, 0.5)
    return page


def said(page):
    return {c: v for c, (v, _) in views.measures(views.read(page)).items()}


def test_straight_views_pass_and_come_out_at_one_height():
    page = sheet()
    found = views.read(page)
    assert [n for n, *_ in found] == ["front", "turn", "side", "back"]
    made = [checks.found(c, *v) for c, v in views.measures(found).items()]
    assert len(made) == 4 and checks.judged(made) == []
    assert views.pose(found[0][1], found[0][3]["neck"]) == "T"
    out = views.straight(page, found, 300)
    tops = [np.flatnonzero((p[..., 3] > 0.5).any(1))[0] for p in out.values()]
    assert max(tops) - min(tops) <= 2


@pytest.mark.parametrize("roll", [-12, 4, 12])
def test_a_tipped_head_is_measured(roll):
    got = said(sheet((roll, 0)))["VIEW_ROLL"]
    assert got == pytest.approx(abs(roll), abs=1)
    assert checks.BY_CODE["VIEW_ROLL"].fails(got) == (abs(roll) > 8)


def test_a_small_tip_is_put_right():
    page = sheet((5, 0))
    front = views.straight(page, views.read(page), 400)["front"]
    shape = front[:240, :, 3]
    assert np.abs(shape - shape[:, ::-1]).mean() < 0.03


def test_a_face_that_looks_aside_is_refused():
    assert checks.BY_CODE["VIEW_TURN"].fails(said(sheet((0, 12)))["VIEW_TURN"])


def test_views_that_disagree_are_refused():
    assert checks.BY_CODE["VIEW_LEVEL"].fails(said(sheet(levels=(0, 0, 14)))["VIEW_LEVEL"])
    assert checks.BY_CODE["VIEW_BACK"].fails(said(sheet(turned_back=1.2))["VIEW_BACK"])


def test_a_picture_without_plain_ground_is_no_sheet():
    page = np.random.default_rng(0).random((200, 300, 3))
    with pytest.raises(ValueError, match="背景"):
        views.read(page)


def test_hands_held_before_the_body_are_neither_pose():
    found = views.read(sheet(arms=""))
    assert views.pose(found[0][1], found[0][3]["neck"]) == ""
