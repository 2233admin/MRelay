# SPDX-License-Identifier: GPL-3.0-only
"""One stretch of a head moved by one number, and the number found by trying."""

import numpy as np
import pytest

from mrelay.asset import around, checks, push
from test_asset_around import CHIN, FAR, drawing, head

AT = {"chin": CHIN, "eye": [0.035, -0.08, CHIN + FAR], "ear": [0.08, 0.0, CHIN + FAR]}
GATES = {c: q.gate for c, q in checks.BY_CODE.items()}


def units(points):
    return (np.asarray(points, float) - [0, 0, CHIN]) / FAR


def test_the_stretch_goes_by_the_amount_and_the_rest_stays():
    spots = np.array([[0, -1.1, 0.3], [0, -1.1, 1.3], [0, 0.9, 0.3], [0, 0.2, -0.3]]) * FAR + [0, 0, CHIN]
    gone = units(push.pushed(spots, AT, "下半张脸", "前后", 0.1)) - units(spots)
    assert gone[0] == pytest.approx([0, -0.1, 0])
    assert gone[1:] == pytest.approx(np.zeros((3, 3)))  # forehead, back of the head, neck


def test_wider_is_wider_on_both_sides_and_the_middle_stays():
    spots = np.array([[-0.6, -0.5, 0.1], [0, -0.9, 0.1], [0.6, -0.5, 0.1]]) * FAR + [0, 0, CHIN]
    gone = units(push.pushed(spots, AT, "下巴", "宽窄", 0.05)) - units(spots)
    assert gone[:, 0] == pytest.approx([-0.05, 0, 0.05])


def test_the_foot_of_the_neck_stays_on_the_body():
    low = -1.0
    spots = np.array([[0, 0.2, low], [0, 0.2, -0.4]]) * FAR + [0, 0, CHIN]
    gone = units(push.pushed(spots, AT, "脖子", "前后", 0.1, foot=CHIN + low * FAR)) - units(spots)
    assert gone[:, 1] == pytest.approx([0, -0.1])


def test_an_unknown_stretch_is_told_which_there_are():
    with pytest.raises(ValueError, match="下半张脸"):
        push.pushed(np.zeros((1, 3)), AT, "nose", "前后", 0.1)


def test_advice_finds_the_stretch_and_mends_it():
    good = head()
    masks = drawing(good)
    hurt = push.pushed(good.reshape(-1, 3), AT, "脖子", "前后", -0.25).reshape(good.shape)
    ways, after = around.advice(hurt, AT, masks, GATES)
    assert ways and ways[0][:2] == ("脖子", "前后") and 0.1 < ways[0][2] <= 0.3
    neck = max(v for c, v, _ in after if c == "AROUND_NECK")
    assert neck < GATES["AROUND_NECK"]


def test_nothing_is_advised_for_a_head_that_passes():
    good = head()
    ways, _ = around.advice(good, AT, drawing(good), GATES | {"LOWER_FACE": 9.0})
    assert ways == []


@pytest.mark.parametrize("stretch", list(push.STRETCHES))
def test_no_push_bends_the_eyes(stretch):
    sheet = np.array([[x, -0.9, z] for x in (0.3, 0.7) for z in (0.8, 1.0, 1.2)]) * FAR + [0, 0, CHIN]
    for way in push.WAYS:
        assert push.pushed(sheet, AT, stretch, way, 0.2) == pytest.approx(sheet)
