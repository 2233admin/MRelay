# SPDX-License-Identifier: GPL-3.0-only
"""What a modeller is told of every part."""

import numpy as np
import pytest

from mrelay.vision import cards, parcel


def row(name, box):
    return {"label": parcel.label(name), "group": parcel.group(name), "box_in_figure": box}


def test_a_part_seen_from_two_sides_has_a_size_and_a_place_in_blenders_axes():
    views = {
        "front": {
            "shoe_L": row("shoe_L", [0.02, 0, 0.08, 0.1]),
            "shoe_R": row("shoe_R", [-0.08, 0, -0.02, 0.1]),
        },
        "left": {"shoe_L": row("shoe_L", [-0.12, 0, 0.04, 0.11])},
        "back": {"shoe_L": row("shoe_L", [-0.08, 0, -0.02, 0.1]), "tail": row("tail", [-0.1, 0.3, 0.2, 0.6])},
    }
    got = cards.gathered(views)
    shoe = got["shoe_L"]
    assert shoe["size"] == pytest.approx({"x": 0.06, "y": 0.16, "z": 0.1})
    assert shoe["at"] == pytest.approx({"x": 0.05, "y": -0.04, "z": 0.05})  # her left, and toes to the front
    assert shoe["mirror"] == "shoe_R" and "lacks" not in shoe
    assert got["shoe_R"]["size"]["y"] == 0.16 and got["shoe_R"]["depth_from"] == "shoe_L"
    assert "厚度" in got["tail"]["lacks"]
    assert got["tail"]["at"]["x"] == pytest.approx(-0.05)  # seen from behind, left and right change places
    text = cards.written(got)
    assert "| 左鞋 | shoe_L | 正面、左侧、背面 | 0.060 | 0.160 | 0.100 |" in text


def test_faces_go_by_the_head_and_small_things_have_no_place():
    got = cards.gathered(
        {
            "face": {"iris_L": row("iris_L", [0.1, 0.3, 0.2, 0.42])},
            "detail": {"brooch": row("brooch", [0, 0, 1, 1])},
        }
    )
    assert got["iris_L"]["unit"] == "头高" and got["brooch"]["size"] is None
    assert "贴图" in got["iris_L"]["make"] and "| 胸针 | brooch | 道具 | — | — | — |" in cards.written(got)


def test_every_part_is_told_what_to_make_of_it():
    assert all(cards.make(n) for n in parcel.PARTS)
    assert "groom.fall" in cards.using("hair_back") and "groom.edges" in cards.using("hair_front")
    assert cards.using("shoe_L") == "" and cards.using("emblem") == "character.bake"


def test_views_of_a_part_stand_level_and_at_one_scale():
    def shot(wide, high):
        layer = np.zeros((400, 400, 4))
        layer[200 - high // 2 : 200 + high // 2, 200 - wide // 2 : 200 + wide // 2] = 1
        picture, _, larger = parcel.close(layer)
        return picture, larger

    one, two = shot(100, 200), shot(40, 100)  # the second shows only the lower half
    boxes = [-0.25, 0, 0.25, 1], [-0.1, 0, 0.1, 0.5]
    out = cards.drawn([(one[0], boxes[0], one[1] * 200), (two[0], boxes[1], two[1] * 200)], high=300, gap=20)
    there = out.mean(2) > 0.9
    half = there.shape[1] // 2
    first, second = np.nonzero(there[:, :half]), np.nonzero(there[:, half:])
    assert np.ptp(first[0]) == pytest.approx(300, abs=4) and np.ptp(second[0]) == pytest.approx(150, abs=4)
    assert first[0].max() == pytest.approx(second[0].max(), abs=3)  # both stand on the ground
    assert np.ptp(first[1]) == pytest.approx(150, abs=4) and np.ptp(second[1]) == pytest.approx(60, abs=4)
