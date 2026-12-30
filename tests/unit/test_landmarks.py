import numpy as np
import pytest

from mrelay.character import landmarks


def ball(count=400, size=1.0):
    k = np.arange(count) + 0.5
    a, b = np.arccos(1 - 2 * k / count), np.pi * (1 + 5**0.5) * k
    return size * np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], 1)


def test_the_turn_of_a_side_view_is_read_off_the_face():
    spots = {"eye": [0.75, 0.3, 5], "mouth": [0.95, 0.0, 4.6], "nose": [1.05, 0.0, 4.9]}
    by = np.radians(16)
    drawn = {n: 700 + (y * np.cos(by) + x * np.sin(by)) / 0.01 for n, (x, y, _) in spots.items()}
    turn, middle = landmarks.turn_of(drawn, spots, 0.01, 700)
    assert turn == pytest.approx(16, abs=1) and middle == pytest.approx(700, abs=2)
    assert landmarks.turn_of({"mouth": 1}, spots, 0.01, 700) is None


def test_front_and_side_agree_on_one_move():
    rows = [
        {"name": "ear.L", "view": "front", "off": {"u": -5.0}, "weight": {"u": 1}},
        {"name": "ear.R", "view": "front", "off": {"u": 5.0}, "weight": {"u": 1}},
        {"name": "ear", "view": "right", "off": {"u": -20.0, "z": 10.0}, "weight": {"u": 1, "z": 1}},
    ]
    move = landmarks.solve(rows, {}, 0.01)["ear"]
    assert move == pytest.approx([0.05, 0.2, 0.1], abs=0.01)


def test_a_warp_moves_both_halves_alike_and_leaves_the_rest():
    warp = landmarks.Warp(np.array([[0.5, 0, 0]]), np.array([[0.1, 0, 0.05]]), np.array([[0.0, 0, 1]]), 0.6)
    p = np.array([[0.5, 0, 0], [-0.5, 0, 0], [0.0, 0, 1], [3, 3, 3]])
    assert warp(p) - p == pytest.approx(
        np.array([[0.1, 0, 0.05], [-0.1, 0, 0.05], [0, 0, 0], [0, 0, 0]]), abs=1e-3
    )


def test_an_ear_slides_as_it_is_and_the_cheeks_keep_their_form():
    skin, ear = ball(), np.array([[1.0, 0, 0], [1.1, 0.05, 0.05], [1.1, -0.05, -0.05]])
    slide = landmarks.Slide(ear, [0.0, 0.2, 0.1], 0.5, [0, 0, 0], np.ones((30, 60)))
    there = slide(ear)
    apart = lambda p: np.linalg.norm(p[:, None] - p[None], axis=2)  # noqa: E731
    assert apart(there) == pytest.approx(apart(ear), abs=1e-6)  # nothing of it is stretched
    assert there - ear == pytest.approx(np.tile([0, 0.2, 0.1], (3, 1)), abs=1e-6)
    moved = slide(skin)
    near = np.linalg.norm(skin * [np.sign(skin[:, 0]).mean() or 1, 1, 1] - ear[0], axis=1) < 0.05
    assert np.abs(np.linalg.norm(moved[~near], axis=1) - 1).max() < 0.03  # still the same ball
    assert np.linalg.norm(moved - skin, axis=1).max() > 0.1
    mirrored = slide(skin * [-1, 1, 1]) * [-1, 1, 1]
    assert mirrored == pytest.approx(moved, abs=1e-9)


def test_the_edge_of_a_face_is_read_where_it_stands_against_paper():
    y, x = np.mgrid[:200, :200]
    whole = (x - 110) ** 2 + (y - 90) ** 2 < 70**2
    grey = np.where(whole, 0.8, 1.0)
    part = np.repeat(grey[..., None], 3, 2)
    part[60:80, :60] = grey[60:80, :60] = 0.4  # something else is in front of it here
    line = np.reshape(landmarks._profile(part, grey, whole, -1, 50)["profile"]["line"], (-1, 2))
    assert line[:, 1].min() >= 78  # not beside the other thing
    assert np.hypot(line[:, 0] - 110, line[:, 1] - 90) == pytest.approx(70, abs=1.5)
    assert line[:, 1].max() < 90 + 70 * 0.85  # it ends before the chin turns under


def test_a_neck_without_a_line_is_no_chin():
    drawn = {
        "front": {"chin": {"at": [100, 400]}},
        "right": {"chin": {"at": [300, 410]}, "eye": {"box": [280, 300, 300, 320]}},
        "left": {"chin": {"at": [500, 500]}, "eye": {"box": [480, 300, 500, 320]}},
    }
    landmarks.agree(drawn, 28)
    assert "chin" in drawn["right"] and "chin" not in drawn["left"] and "eye" in drawn["left"]
    alone = {"right": {"chin": {"at": [300, 410]}}}
    landmarks.agree(alone, 28)  # nothing to hold it against
    assert "chin" in alone["right"]


def test_the_chin_is_the_first_line_under_the_mouth():
    rgb = np.ones((200, 200, 3))
    skin, hair = np.array([1.0, 0.85, 0.78]), np.array([0.25, 0.4, 0.9])
    rgb[20:195, 50:150] = skin
    for x in (60, 110):
        rgb[70:76, x : x + 30] = 0.05  # lashes
    rgb[110:112, 95:105] = 0.05  # the mouth
    rgb[140:142, 60:140] = 0.05  # the jaw, open at both ends: the skin runs on into the neck
    found = landmarks.read(rgb, (skin, hair), "front")
    assert found["chin"]["at"][1] == pytest.approx(140, abs=2)


def test_the_face_is_the_skin_under_the_eyes_and_not_the_body():
    rgb = np.ones((300, 200, 3))
    skin, hair = np.array([1.0, 0.85, 0.78]), np.array([0.25, 0.4, 0.9])
    rgb[20:140, 50:150] = rgb[142:290, 40:160] = (
        skin  # a jaw drawn all across, and more body than face below it
    )
    for x in (60, 110):
        rgb[70:76, x : x + 30] = 0.05
    rgb[140:142, 40:160] = rgb[110:112, 95:105] = 0.05
    found = landmarks.read(rgb, (skin, hair), "front")
    assert found["chin"]["at"][1] == pytest.approx(140, abs=2)
    assert found["mouth"]["box"] == [95, 110, 105, 112]


@pytest.mark.parametrize("times", [1, 2, 4, 8])
def test_the_turn_is_the_same_in_a_larger_drawing(times):
    spots = {"eye": [0.75, 0.3, 5], "mouth": [0.95, 0.0, 4.6], "nose": [1.05, 0.0, 4.9]}
    by, unit = np.radians(24), 0.01 / times
    drawn = {
        n: (700 + 6) * times + (y * np.cos(by) + x * np.sin(by)) / unit for n, (x, y, _) in spots.items()
    }
    turn, middle = landmarks.turn_of(drawn, spots, unit, 700 * times, size=240 * times)
    assert turn == pytest.approx(24, abs=1.5) and middle == pytest.approx(706 * times, abs=2 * times)


@pytest.mark.parametrize("skin", [(1.0, 0.85, 0.78), (0.42, 0.27, 0.20)])
@pytest.mark.parametrize("hair", [(0.25, 0.4, 0.9), (0.2, 0.13, 0.1)])
def test_dark_skin_and_dark_hair_are_no_ink(skin, hair):
    rgb = np.ones((200, 200, 3))
    rgb[20:140, 50:150] = skin
    rgb[10:60, 40:160] = hair
    for x in (60, 110):
        rgb[70:76, x : x + 30] = 0.03
    rgb[110:112, 95:105] = rgb[140:142, 50:150] = 0.03
    found = landmarks.read(rgb, (np.array(skin), np.array(hair)), "front")
    assert found["eye.R"]["box"][:2] == pytest.approx([60, 70], abs=2)
    assert found["eye.L"]["box"][2] == pytest.approx(140, abs=2)
    assert found["mouth"]["box"] == [95, 110, 105, 112]
