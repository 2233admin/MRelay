# SPDX-License-Identifier: GPL-3.0-only
"""Layers of a made-up drawing, spoilt the way picture models spoil them, come back to where they were."""

import numpy as np
import pytest

from mrelay.vision import stack

TALL, WIDE = 240, 200


def disc(x, y, a, b):
    v, u = np.mgrid[:TALL, :WIDE].astype(float)
    return np.clip((1 - np.hypot((u - x) / a, (v - y) / b)) * min(a, b) + 0.5, 0, 1)


def paint(mask, colour, stripes):
    v, u = np.mgrid[:TALL, :WIDE].astype(float)
    dark = 1 - 0.45 * (np.abs(np.sin(u / stripes + v / 37)) < 0.18)
    return np.dstack([np.array(colour)[None, None] * dark[..., None], mask])


FRONT = paint(disc(100, 80, 55, 50), (0.2, 0.35, 0.8), 6)
BACK = paint(disc(100, 120, 80, 95), (0.85, 0.45, 0.2), 9)


def drawing(*layers):
    out = np.ones((TALL, WIDE, 3))
    for q in reversed(layers):
        out = out * (1 - q[..., 3:]) + q[..., :3] * q[..., 3:]
    return out


def spoilt(q, k, down, right):
    """Larger, shifted and with a veil over what should be empty."""
    q = stack.moved(q, k, down, right, (TALL, WIDE))
    return np.dstack([q[..., :3], 0.09 + 0.9 * q[..., 3]])


def test_a_layer_comes_back_to_its_place_and_its_veil_goes():
    q, larger, down, right, meets = stack.laid(stack.clear(spoilt(FRONT, 1.04, 5, -7)), drawing(FRONT, BACK))
    assert abs(larger * 1.04 - 1) * 55 < 0.6  # pixels at the rim
    assert abs(down + 5) <= 1 and abs(right - 7) <= 1
    assert meets > 0.7
    assert np.abs(q[..., 3] - FRONT[..., 3]).mean() < 0.01
    assert q[:20, :20, 3].max() == 0


def test_what_is_seen_is_the_drawing_again_and_what_was_hidden_stays():
    sheet = drawing(FRONT, BACK)
    pale = BACK.copy()
    pale[..., :3] = pale[..., :3] * 0.95 + 0.03  # drawn anew, a little off
    out, told, whole, left = stack.stacked({"front": FRONT, "back": pale}, sheet)
    open_ = (BACK[..., 3] > 0.99) & (disc(100, 80, 62, 57) < 0.01) & (disc(100, 120, 72, 87) > 0.99)
    assert np.abs(out["back"][open_][:, :3] - sheet[open_]).max() < 1e-6
    hidden = disc(100, 80, 45, 40) > 0.99
    assert np.allclose(out["back"][hidden], pale[hidden])
    assert told["front"]["wrong"] == told["back"]["wrong"] == 0
    assert left.mean() < 0.002
    assert np.abs(whole - sheet).mean() < 0.005


def test_a_part_nobody_cut_out_and_a_part_that_was_invented_are_both_told():
    hat = paint(disc(100, 13, 20, 9), (0.1, 0.6, 0.2), 5)
    far = paint(disc(100, 215, 25, 18), (0.2, 0.35, 0.8), 6)
    grown = np.where(far[..., 3:] > 0.5, far, FRONT)
    _, told, _, left = stack.stacked({"front": grown, "back": BACK}, drawing(hat, FRONT, BACK))
    assert left[12, 100] and not left[120, 30]
    assert told["front"]["where"][205, 100] and not told["front"]["where"][80, 100]


@pytest.mark.parametrize(
    "bad", [np.ones((40, 40, 3)), np.ones((40, 40, 4)), np.zeros((40, 40, 4))], ids=["none", "full", "empty"]
)
def test_a_picture_that_is_no_layer_is_refused(bad):
    with pytest.raises(ValueError):
        stack.clear(bad)


def test_another_shape_is_refused():
    with pytest.raises(ValueError):
        stack.laid(np.dstack([np.ones((100, 180, 3)), np.eye(100, 180)]), drawing(FRONT))


def test_a_part_taken_out_of_a_window_lands_where_the_window_was():
    y, x = np.mgrid[:300, :200]
    sheet = np.ones((300, 200, 3))
    ball = np.hypot(x - 150, y - 60) < 22
    sheet[ball] = np.dstack([0.2 + x / 400, 0.3 + y / 400, 0.8 + 0 * x])[ball]
    box = [110, -10, 210, 140]  # over the border on two sides
    near = stack.window(sheet, box, 600)
    assert near.shape == (600, 400, 3)
    layer = np.dstack([near, (abs(near - 1).max(2) > 0.1).astype(float)])
    back = stack.out_of(layer, box, (300, 200))
    assert back.shape == (300, 200, 4)
    assert ((back[..., 3] > 0.5) == ball).mean() > 0.998
    inner = np.hypot(x - 150, y - 60) < 19
    assert abs(back[..., :3] - sheet)[inner].max() < 0.02
    with pytest.raises(ValueError, match="外面"):
        stack.window(sheet, [300, 0, 400, 100], 600)


def test_a_small_part_goes_to_its_own_colours_and_not_to_lines_elsewhere():
    """A plain red patch: the strongest lines of the drawing are somewhere else altogether."""
    y, x = np.mgrid[:400, :300]
    sheet = np.ones((400, 300, 3))
    sheet[200:380, 40:260] = np.where((x // 9 % 2 == 0)[200:380, 40:260, None], 0.1, 0.9)
    red = (abs(x - 150) < 16) & (abs(y - 60) < 9)
    sheet[red] = [0.8, 0.2, 0.2]
    large = (abs(x - 156) < 19) & (abs(y - 84) < 11)  # drawn a fifth too large and too low
    layer = np.dstack([np.full((400, 300, 3), [0.8, 0.2, 0.2]), large.astype(float)])
    got = stack.laid(layer, sheet)[0][..., 3] > 0.5
    assert (got & red).sum() / (got | red).sum() > 0.8


def test_a_thin_line_left_in_its_place_is_not_sent_to_a_broader_one_of_its_colour():
    """A lower lash: drawn again a pixel off, with a brow of the same paint further up."""
    y, x = np.mgrid[:400, :400]
    sheet = np.ones((400, 400, 3)) * [1.0, 0.9, 0.85]
    sheet[(abs(x - 200) < 50) & (abs(y - 90 - (x - 200) ** 2 / 400) < 7)] = [0.5, 0.2, 0.1]
    lash = (abs(x - 200) < 40) & (abs(y - 190 + (x - 200) ** 2 / 300) < 2)
    sheet[lash] = [0.5, 0.2, 0.1]
    layer = np.dstack([np.full((400, 400, 3), [0.5, 0.2, 0.1]), np.roll(lash, 1, 0).astype(float)])
    _, _, down, right, _ = stack.laid(layer, sheet, np.zeros((400, 400)))
    assert abs(down) < 6 and abs(right) < 6


def test_white_things_are_not_laid_on_white_paper():
    y, x = np.mgrid[:400, :300]
    sheet = np.ones((400, 300, 3))
    leg, shoe = (abs(x - 150) < 20) & (abs(y - 200) < 100), (abs(x - 150) < 30) & (abs(y - 320) < 24)
    sheet[leg] = 0.95
    sheet[leg & (abs(abs(x - 150) - 19) < 1)] = 0.6
    sheet[shoe] = [0.1, 0.1, 0.3]
    long = (abs(x - 150) < 20) & (abs(y - 218) < 118)  # goes on inside the shoe
    line = np.where((abs(abs(x - 150) - 19) < 1)[..., None], 0.6, 0.95) * np.ones(3)
    sock = np.dstack([line, long.astype(float)])
    put = stack.laid(np.roll(sock, 40, 0), sheet)
    assert np.array_equal(stack.laid(np.roll(sock, 40, 0), sheet, known=put[1:])[0], put[0])
    put = put[0]
    assert ((put[..., 3] > 0.5) & (y > 345)).sum() == 0
    told = stack.stacked({"sock": np.roll(sock, 60, 0)}, sheet)[1]["sock"]
    assert told["where"][360:380, 140:160].all()


def test_the_outline_of_what_lies_in_front_does_not_get_into_the_layer_behind():
    y, x = np.mgrid[:1400, :200]
    bow = (abs(x - 100) < 30) & (abs(y - 700) < 30)
    sheet = np.full((1400, 200, 3), 0.5)
    sheet[(abs(x - 100) < 33) & (abs(y - 700) < 33)] = 0.36  # its line, drawn a little outside the cut
    sheet[bow] = [0.9, 0.2, 0.2]
    front = np.dstack([np.full((1400, 200, 3), [0.9, 0.2, 0.2]), bow.astype(float)])
    behind = np.dstack([np.full((1400, 200, 3), 0.5), np.ones((1400, 200))])
    got = stack.stacked({"bow": front, "hair": behind}, sheet, np.zeros((1400, 200), bool))[0]["hair"]
    assert got[..., :3].min() > 0.48


def test_what_is_painted_in_takes_on_the_shade_of_the_drawing_beside_it():
    y, x = np.mgrid[:1400, :200]
    bow = (abs(x - 100) < 12) & (abs(y - 700) < 12)
    sheet = np.full((1400, 200, 3), 0.5)
    sheet[bow] = [0.9, 0.2, 0.2]
    front = np.dstack([np.full((1400, 200, 3), [0.9, 0.2, 0.2]), bow.astype(float)])
    behind = np.dstack([np.full((1400, 200, 3), 0.42), np.ones((1400, 200))])
    got = stack.stacked({"bow": front, "hair": behind}, sheet, np.zeros((1400, 200), bool))[0]["hair"]
    assert abs(got[bow][:, :3] - 0.5).max() < 0.02


def test_an_iris_drawn_whole_shows_only_in_the_white_of_its_eye():
    y, x = np.mgrid[:120, :160]
    white, iris = (abs(x - 80) < 50) & (abs(y - 60) < 16), np.hypot(x - 80, y - 60) < 30
    sheet = np.full((120, 160, 3), [0.95, 0.8, 0.75])
    sheet[white] = 0.97
    sheet[white & iris] = [0.2, 0.4, 0.9]
    layers = {
        "iris": np.dstack([np.full((120, 160, 3), [0.2, 0.4, 0.9]), iris.astype(float)]),
        "white": np.dstack([np.full((120, 160, 3), 0.97), white.astype(float)]),
        "skin": np.dstack([np.full((120, 160, 3), [0.95, 0.8, 0.75]), np.ones((120, 160))]),
    }
    bare = np.zeros((120, 160), bool)
    assert stack.stacked(layers, sheet, bare)[1]["iris"]["wrong"] > 0.2
    out, told, whole, _ = stack.stacked(layers, sheet, bare, {"iris": "white"})
    assert told["iris"]["wrong"] == 0 and abs(whole - sheet).max() < 0.02
    assert (out["iris"][..., 3] > 0.5).sum() == iris.sum()  # and it is still whole


def test_a_tiny_dark_part_is_not_drawn_to_a_larger_dark_one_beside_it():
    y, x = np.mgrid[:400, :400]
    sheet = np.full((400, 400, 3), [0.98, 0.9, 0.9])
    sheet[(abs(x - 200) < 90) & (abs(y - 160) < 12)] = [0.12, 0.12, 0.3]  # the lashes
    sheet[np.hypot((x - 200) / 40, (y - 230) / 50) < 1] = [0.35, 0.5, 0.9]
    pupil = np.hypot((x - 195) / 7, (y - 225) / 16) < 1
    sheet[pupil] = [0.15, 0.15, 0.42]
    layer = np.dstack([np.full((400, 400, 3), [0.12, 0.12, 0.33]), pupil.astype(float)])
    assert ((stack.laid(layer, sheet)[0][..., 3] > 0.5) & pupil).sum() > 0.85 * pupil.sum()
