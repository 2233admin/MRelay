import copy

import numpy as np
import pytest

from mrelay.asset import aims
from test_asset_layers import FACES, POINTS

FRONT, SIDE = aims.View(0, 300, 700, 640), aims.View(90, 800, 700, 640, tilt=-3)
PART = {"lock": (POINTS, FACES), "bead": (POINTS * 0.05 + [0.1, 0, -0.42], FACES)}


def tip(side=1):
    return int(np.argmax(-POINTS[:, 2] + side * POINTS[:, 0]))


def pull(point, by, view=FRONT, **more):
    at = view.see(POINTS[[point]])[0][0]
    return {"turn": view.turn, "from": at.tolist(), "to": (at + by).tolist(), **more}


def run(*edits, **more):
    return aims.play(PART, copy.deepcopy(list(edits)), [FRONT, SIDE], **more)


def test_the_point_is_seen_where_the_drawing_has_it_and_its_depth_stays():
    ticks, notes, kept = run({"part": "lock", "layer": 0, "pull": [pull(tip(), [20, 5])]})
    was, now = POINTS[tip()], ticks[-1]["lock"][tip()]
    assert FRONT.see(now[None])[0][0] - FRONT.see(was[None])[0][0] == pytest.approx([20, 5], abs=1e-6)
    assert now[1] == pytest.approx(was[1], abs=1e-9)
    assert notes[0]["missed"] < 1e-6
    assert not kept[0]["lost"]


def test_two_views_together_also_say_the_depth():
    other = SIDE.see(POINTS[[tip()]])[0][0]
    also = [{"turn": 90, "to": np.add(other, (12, 0)).tolist()}]
    ticks, _, _ = run({"part": "lock", "layer": 0, "pull": [pull(tip(), [20, 0], also=also)]})
    assert ticks[-1]["lock"][tip()] - POINTS[tip()] == pytest.approx([20 / 640, 12 / 640, 0], abs=1e-3)


def test_an_edit_still_finds_its_point_and_place_when_an_earlier_one_changes():
    first = {"part": "lock", "layer": 0, "pull": [pull(tip(), [40, 0])]}
    ticks, _, _ = run(first)
    at = FRONT.see(ticks[-1]["lock"][[tip()]])[0][0]
    second = {
        "part": "lock",
        "layer": 1,
        "pull": [{"turn": 0, "from": at.tolist(), "to": np.add(at, (0, 9)).tolist()}],
    }
    edits = [first, second]
    aims.play(PART, edits, [FRONT, SIDE])  # writes down what is held
    edits[0]["off"] = True
    ticks, _, kept = aims.play(PART, edits, [FRONT, SIDE])
    assert FRONT.see(ticks[-1]["lock"][[tip()]])[0][0] == pytest.approx(np.add(at, (0, 9)), abs=1e-6)
    assert not any(p["lost"] for p in kept)


def test_what_was_right_and_got_lost_is_named_with_the_edit_that_did_it():
    right = {"part": "lock", "layer": 0, "pull": [pull(tip(), [10, 0])], "why": "right"}
    rough = {"part": "lock", "layer": -1, "pull": [pull(tip(-1), [0, 30])], "why": "rough"}
    _, notes, kept = run(right, rough)
    assert [(p["edit"], p["lost"], p["by"]) for p in kept] == [(1, True, 2), (2, False, None)]
    assert "被第 2 条带偏 30." in aims.told([right, rough], notes, kept)[-1]


def test_a_later_edit_bends_round_what_was_right_unless_told_to_let_go():
    right = {"part": "lock", "layer": 0, "pull": [pull(tip(), [10, 0])]}
    other = {"part": "lock", "layer": 0, "reach": 1, "pull": [pull(tip(-1), [0, 30])]}
    _, _, kept = run(right, other)
    assert not any(p["lost"] for p in kept)
    _, _, kept = run(right, dict(other, loose=True))
    assert [p["lost"] for p in kept] == [True, False]


def test_an_edit_is_tried_in_thought_and_nothing_is_done():
    right = {"part": "lock", "layer": 0, "pull": [pull(tip(), [10, 0])]}
    tries = [{"part": "lock", "layer": n, "pull": [pull(tip(-1), [0, 30])]} for n in (-1, 0)]
    told = aims.ahead(PART, [right], tries, [FRONT, SIDE])
    assert told[0]["lost"] > 25
    assert told[1]["lost"] == 0
    assert "held" not in tries[0]["pull"][0]


def test_taking_the_same_point_further_is_no_loss():
    once = {"part": "lock", "layer": 0, "pull": [pull(tip(), [10, 0])]}
    at = FRONT.see(POINTS[[tip()]])[0][0] + [10, 0]
    more = {
        "part": "lock",
        "layer": 0,
        "pull": [{"turn": 0, "from": at.tolist(), "to": np.add(at, (15, 0)).tolist()}],
    }
    _, _, kept = run(once, more)
    assert [p["edit"] for p in kept] == [2]


def test_what_hangs_on_it_goes_along_unbent():
    ticks, _, _ = run({"part": "lock", "layer": 0, "with": ["bead"], "pull": [pull(tip(), [20, 0])]})
    went = ticks[-1]["bead"] - PART["bead"][0]
    assert np.ptp(went, axis=0) == pytest.approx([0, 0, 0], abs=1e-12)
    assert went[0, 0] == pytest.approx(20 / 640, rel=0.1)


def test_on_a_round_head_a_lock_slides_round_and_does_not_sink_in():
    def high(points):  # a cylinder of 0.1 m standing behind the sheet
        return np.linalg.norm(points[:, :2] - [0, 0.1], axis=1) - 0.1

    middle = int(np.argmin(np.linalg.norm(POINTS - [0, 0, -0.2], axis=1)))
    edit = {"part": "lock", "layer": 0, "on": "head", "pull": [pull(middle, [30, 0])]}
    ticks, _, _ = run(edit, surfaces={"head": high})
    assert high(ticks[-1]["lock"][[middle]]) == pytest.approx(high(POINTS[[middle]]), abs=1e-3)


def test_wrong_names_say_which_edit():
    with pytest.raises(ValueError, match="第 1 条：画里没有 30"):
        run({"part": "lock", "pull": [{"turn": 30, "from": [0, 0], "to": [1, 1]}]})
    with pytest.raises(ValueError, match="没有叫“hat”"):
        run({"part": "lock", "with": ["hat"], "pull": []})
