# SPDX-License-Identifier: GPL-3.0-only
"""The common frame, the names, and the way back into the picture."""

import numpy as np
import pytest

from mrelay.vision import parcel


def layer(shape, *boxes, colour=(0.8, 0.3, 0.2)):
    out = np.zeros((*shape, 4))
    for left, top, right, low in boxes:
        out[top:low, left:right] = [*colour, 1]
    return out


def test_the_same_figure_is_the_same_in_pictures_of_other_sizes():
    found = []
    for k, (dx, dy) in ((1, (0, 0)), (2, (30, 14))):
        whole = [q * k + d for q, d in zip((20, 10, 120, 210), (dx, dy) * 2, strict=True)]
        hat = [q * k + d for q, d in zip((50, 10, 90, 40), (dx, dy) * 2, strict=True)]
        shape = (260 * k, 200 * k)
        at = parcel.frame(layer(shape, whole)[..., 3] > 0, "front")
        picture, where, place = parcel.normal(layer(shape, hat), at)
        assert where == hat
        found.append((picture.shape, place))
    assert found[0][0] == found[1][0]
    assert found[0][1] == pytest.approx(found[1][1], abs=0.011)  # a pixel of the smaller one
    assert found[0][1] == pytest.approx([-0.1, 0.85, 0.1, 1.0], abs=0.011)


@pytest.mark.parametrize(("seen", "first"), [("front", "R"), ("back", "L")])
def test_left_and_right_are_the_characters_own(seen, first):
    two = layer((60, 100), (10, 10, 30, 50), (70, 10, 90, 50))
    got = parcel.sides("shoe", two, seen, 50)
    assert set(got) == {"shoe_L", "shoe_R"}
    assert parcel.box(got[f"shoe_{first}"][..., 3] > 0) == [10, 10, 30, 50]
    assert parcel.label(f"shoe_{first}") == {"R": "右鞋", "L": "左鞋"}[first]


def test_a_pair_that_hangs_together_or_has_one_side_is_not_torn():
    joined = layer((60, 100), (10, 10, 90, 50))
    assert set(parcel.sides("sleeve", joined, "front", 50)) == {"sleeve"}
    assert set(parcel.sides("earring", layer((60, 100), (70, 10, 90, 50)), "front", 50)) == {"earring_L"}
    assert set(parcel.sides("hand", joined, "left", 50)) == {"hand_L"}
    assert set(parcel.sides("skirt", layer((60, 100), (10, 10, 30, 50), (70, 10, 90, 50)), "front", 50)) == {
        "skirt"
    }


def test_everything_goes_back_to_where_it_was():
    y, x = np.mgrid[:300, :200]
    shade = np.dstack([0.5 + 0.4 * np.sin(x / 9), 0.5 + 0.4 * np.sin(y / 11), 0 * x + 0.4])
    back = np.dstack([shade, (np.hypot(x - 100, y - 160) < 80).astype(float)])
    front = np.dstack([1 - shade, (np.hypot(x - 90, y - 100) < 40).astype(float)])
    whole = parcel.put_back([(front, [0, 0, 200, 300]), (back, [0, 0, 200, 300])], (300, 200))
    at = parcel.frame(whole[..., 3] > 0.5, "front")
    parts = [parcel.normal(q, at)[:2] for q in (front, back)]
    again = parcel.put_back(parts, (300, 200))
    assert abs(again[..., 3] - whole[..., 3]).mean() < 0.01
    both = (again[..., 3] > 0.99) & (whole[..., 3] > 0.99)
    assert abs(again[both] - whole[both]).mean() < 0.01


def test_names_are_one_set_and_views_that_disagree_are_named():
    assert parcel.part("前发") == parcel.part("hair_front") == "hair_front"
    assert parcel.part("ornament_star") == "ornament_star" and parcel.view("背面") == "back"
    assert parcel.part("hand_L") == "hand_L" and parcel.label("hand_L") == "左手"
    for wrong in ("skirt_L", "刘海儿", "Shoe", "../x", "foo_bar"):
        with pytest.raises(ValueError, match="没有叫"):
            parcel.part(wrong)
    places = {
        "front": {"shoe_L": [0, 0, 0.1, 0.1], "skirt": [0, 0.4, 1, 0.6]},
        "back": {"skirt": [0, 0.3, 1, 0.6]},
    }
    assert parcel.unlevel(places) == [("skirt", "front", "back", 0.1)]


def test_every_part_fills_its_close_up_and_finds_its_way_back():
    y, x = np.mgrid[:300, :200]
    sizes = []
    for there in ((abs(x - 30) < 4) & (abs(y - 250) < 9), (abs(x - 100) < 90) & (abs(y - 80) < 12)):
        layer = np.dstack([np.full((300, 200, 3), 0.4), there.astype(float)])
        near, (left, top, right, _), larger = parcel.close(layer)
        assert near.shape == (parcel.CLOSE, parcel.CLOSE, 4)
        row, column = np.nonzero(near[..., 3] > 0.5)
        sizes.append(max(np.ptp(row), np.ptp(column)) / parcel.CLOSE)
        centre = left + (column.mean() + 0.5) / larger, top + (row.mean() + 0.5) / larger
        assert centre == pytest.approx((x[there].mean() + 0.5, y[there].mean() + 0.5), abs=0.1)
        assert (right - left) * larger == pytest.approx(parcel.CLOSE, rel=1e-3)
    assert sizes == pytest.approx([0.94, 0.94], abs=0.01)
    board, corners = parcel.board([near] * 7, cell=64, across=3)
    assert board.shape == (192, 192, 3) and corners[4] == (64, 64)


def test_a_side_keeps_no_trace_of_the_other_one():
    y, x = np.mgrid[:800, :800]
    alpha = ((abs(x - 200) < 40) | (abs(x - 600) < 40)).astype(float) * (abs(y - 400) < 90)
    alpha[380:420, 246:250] = 0.1  # a veil a little way off
    layer = np.dstack([np.full((800, 800, 3), 0.5), alpha])
    for q in parcel.sides("shoe", layer, "front", 400).values():
        left, _, right, _ = parcel.box(q[..., 3] > 0.02)
        assert right - left < 100


def test_a_face_from_close_by_is_measured_from_crown_to_chin():
    y, x = np.mgrid[:200, :200]
    skull, neck = np.hypot(x - 100, y - 80) < 50, (abs(x - 100) < 15) & (y > 100)
    at = parcel.frame(skull | neck, "face", skull)
    assert (at["top"], at["ground"], at["middle"]) == (31, 130, 100.5)
    lashes = np.zeros((200, 200, 4))
    lashes[80:84, 70:90] = lashes[80:84, 110:130] = 1
    parts = parcel.sides("lashup", lashes, "face", at["middle"])
    assert list(parts) == ["lashup_L", "lashup_R"] and parcel.label("lashup_L") == "左上睫毛"
    assert parcel.box(parts["lashup_R"][..., 3] > 0)[0] == 70  # her right eye is on the left of the picture
    assert list(parcel.sides("iris", lashes, "faceleft", 100)) == ["iris_L"]
    assert parcel.view("脸正面") == "face" and parcel.part("虹膜") == "iris"


def test_small_things_out_of_a_drawing_go_by_the_drawing_and_stay_whole():
    pair = np.zeros((100, 300, 4))
    pair[40:50, 20:40] = pair[40:50, 260:280] = 1
    at = parcel.frame(pair[..., 3] > 0, "detail")
    assert (at["ground"], at["middle"], at["high"]) == (100, 150, 100)
    assert list(parcel.sides("buckle", pair, "detail", 150)) == ["buckle"]
    assert parcel.label("bow_hair") == "蝴蝶结" and parcel.view("道具") == "detail"


def test_every_part_has_its_compartment_in_the_box():
    assert {parcel.group(n) for n in parcel.PARTS} == set(parcel.GROUPS)
    shot = np.ones((64, 64, 4))
    things = [(n, v, shot) for v in ("front", "back") for n in ("shoe_L", "hair_back", "bow_hair", "iris_R")]
    many, picture, texts = parcel.bento(things, cell=32, across=4)
    assert list(many) == ["五官", "头发", "鞋袜", "道具"] and set(many.values()) == {2}
    assert picture.shape == (4 * (32 + 14), 128, 3)
    assert [q[0] for q in texts[:4]] == ["iris_R-front", "iris_R-back", "hair_back-front", "hair_back-back"]


def test_two_legs_that_only_touch_are_still_two():
    y, x = np.mgrid[:200, :200]
    legs = ((abs(x - 70) < 25) | (abs(x - 130) < 25) | ((abs(x - 100) < 9) & (y < 40))) & (y > 20)
    layer = np.dstack([np.full((200, 200, 3), 0.9), legs.astype(float)])
    assert list(parcel.sides("sock", layer, "front", 100)) == ["sock_L", "sock_R"]
    one = np.dstack([np.full((200, 200, 3), 0.9), ((abs(x - 100) < 60) & (y > 20)).astype(float)])
    assert list(parcel.sides("sock", one, "front", 100)) == ["sock"]


def test_an_iris_that_lies_down_was_not_drawn_whole():
    rows = {"iris_L": [0, 0, 0.12, 0.08], "iris_R": [0, 0, 0.1, 0.1], "pupil_L": [0, 0, 0.02, 0.04]}
    rows |= {"mouth": [0, 0, 0.1, 0.01]}
    assert parcel.squashed({n: {"box_in_figure": q} for n, q in rows.items()}) == ["iris_L"]
