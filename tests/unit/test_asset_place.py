# SPDX-License-Identifier: GPL-3.0-only
"""A figure of blocks is drawn with some blocks elsewhere; the moves have to come back in metres."""

import numpy as np
import pytest

from mrelay.asset import place

SCALE, TURNS = 640.0, (0, 90, 180, 270)
MOVED = {"bow": (0.03, -0.02, 0.01), "heel": (0.0, 0.025, 0.0)}


def block(at, size):
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2 * size + at
    faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return c, np.array([t for a, b, c_, d in faces for t in ((a, b, c_), (a, c_, d))])


def figure(moved=None, wide=1.0):
    at = {
        "trunk": ((0, 0, 0.5), (0.2, 0.2, 0.6)),
        "head": ((0, 0, 0.95), (0.3, 0.3, 0.3)),
        "foot": ((0, 0, 0.1), (0.1, 0.3, 0.2)),
        "bow": ((0.25, 0, 0.9), (0.1 * wide, 0.06, 0.06)),
        "hand": ((-0.3, 0, 0.5), (0.1, 0.08, 0.08)),
        "heel": ((0, 0.25, 0.05), (0.05, 0.1, 0.1)),
    }
    return {n: block(np.add(p, (moved or {}).get(n, (0, 0, 0))), np.array(s)) for n, (p, s) in at.items()}


def drawn(parts, scale=SCALE):
    out = {}
    for i, turn in enumerate(TURNS):
        x, y = 300 + 500 * i, 760 - 7 * i  # the views of a drawing do not stand at the same height
        out[turn] = {
            n: (x + left * scale, y - high * scale, x + right * scale, y - low * scale)
            for n, (left, low, right, high) in place.shown(parts, turn).items()
        }
    return out


@pytest.mark.parametrize("scale", [640.0, 1100.0])
def test_moves_come_back_in_metres_whatever_the_size_of_the_drawing(scale):
    found, note = place.moves(drawn(figure(MOVED), scale), figure())
    assert note["scale"] == pytest.approx(scale, rel=0.01)
    for name, q in found.items():
        for got, want in zip(q["move"], MOVED.get(name, (0, 0, 0)), strict=True):
            assert got is None or got == pytest.approx(want, abs=0.004)
    assert None not in found["bow"]["move"]
    assert next(iter(found)) == "bow"


def test_a_part_of_another_size_gets_its_size_and_no_move_along_it():
    found, _ = place.moves(drawn(figure(wide=1.6)), figure())
    assert found["bow"]["move"][0] is None
    assert found["bow"]["larger"][0][0] == pytest.approx(1.6, abs=0.05)
    assert found["bow"]["move"][2] == pytest.approx(0, abs=0.004)


def test_what_only_one_side_shows_is_named():
    boxes = drawn(figure())
    del boxes[0]["hand"]
    model = figure()
    del model["heel"]
    _, note = place.moves(boxes, model)
    assert [0, "hand"] in note["extra"]
    assert [180, "heel"] in note["missing"]


def test_boxes_that_cannot_be_this_model_are_refused():
    upside = {t: {n: (b[0], -b[3], b[2], -b[1]) for n, b in q.items()} for t, q in drawn(figure()).items()}
    with pytest.raises(ValueError, match="对不上"):
        place.moves(upside, figure())
    with pytest.raises(ValueError, match="至少要"):
        place.moves({0: dict(list(drawn(figure())[0].items())[:2])}, figure())
