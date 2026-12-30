import json
import math

import pytest

from mrelay.character import refine

PART = {
    "top": [
        {"seams": [[0, 0], [30, 0], [60, 0]], "off": 0.1},
        {"seams": [[0, 40], [30, 40], [60, 40]], "off": [0.1, 0.1, 0.1]},
    ],
    "locks": [{"name": "左.1", "to": [15, 80], "off": 0.1}, {"name": "左.2", "to": [45, 80], "off": 0.1}],
}
PIECES = {"Hair": {"cage": {"parts": [PART, {"mirror": 1, "rename": ["左", "右"]}]}}}


def judge(want, builds):
    """A stand-in for building: the score falls the further the first point is from `want`."""

    def measure(pieces):
        builds.append(pieces)
        x, y = pieces["Hair"]["cage"]["parts"][0]["locks"][0]["to"]
        miss = math.dist((x, y), want)
        return {
            "score": 1 - miss / 100,
            "faults": 0,
            "blame": {"右.1": {"over": miss * 10}} if miss > 1 else {},
        }

    return measure


def test_it_finds_the_place_by_itself_and_remembers_what_paid():
    memory, builds = {}, []
    read = json.loads(json.dumps(PIECES))
    done = refine.run(PIECES, read, judge((26, 80), builds), memory, 60)
    assert done["state"] == "stuck" and done["builds"] == len(builds)
    lock = done["pieces"]["Hair"]["cage"]["parts"][0]["locks"][0]
    assert lock["to"][0] == pytest.approx(26, abs=3) and lock["to"][1] == pytest.approx(80, abs=3)
    assert read == PIECES  # what came in is left alone
    assert memory["over: to.x +"]["gain"] > 0
    # The next time the change that paid comes first.
    assert refine.moves(PIECES, {"左.1": {"over": 100}}, memory)[0][0::2] == ("to.x", 1)


def test_points_stay_where_the_drawing_was_read():
    read = json.loads(json.dumps(PIECES))
    done = refine.run(PIECES, read, judge((95, 80), []), {}, 60)
    x, y = done["pieces"]["Hair"]["cage"]["parts"][0]["locks"][0]["to"]
    assert 5 < math.dist((x, y), (15, 80)) <= refine.OFF_READ["to"]


def test_a_better_score_never_pays_for_a_worse_form_and_time_is_kept():
    def measure(pieces):
        x = pieces["Hair"]["cage"]["parts"][0]["locks"][0]["to"][0]
        return {"score": x / 100, "faults": int(x != 15), "blame": {"左.1": {"bare": 50}}}

    done = refine.run(PIECES, PIECES, measure, {}, 60)
    assert done["kept"] == [] and done["pieces"] == PIECES
    clock = iter(range(1000))
    done = refine.run(PIECES, PIECES, judge((26, 80), []), {}, 5, clock=lambda: next(clock))
    assert done["state"] == "more" and done["builds"] <= 6
    # The next run goes on with the size of change this one had come to, and says when that is no use.
    done = refine.run(PIECES, PIECES, judge((15, 80), []), {}, 60, scale=refine.SMALLEST)
    assert done["state"] == "stuck" and done["scale"] == refine.SMALLEST


def test_seams_move_most_at_the_cut_never_cross_and_limits_hold():
    at = ("Hair", 0, 1)
    rows = refine.moved(PIECES, "seam.x", at, 10)["Hair"]["cage"]["parts"][0]["top"]
    assert 30 < rows[0]["seams"][1][0] < rows[1]["seams"][1][0] == 40
    assert refine.moved(PIECES, "seam.x", at, 30) is None
    assert refine.moved(PIECES, "seam.off", at, 5) is None and refine.moved(PIECES, "off", at, -1) is None


def test_recipes_with_other_locks_are_told_apart():
    other = json.loads(json.dumps(PIECES))
    other["Hair"]["cage"]["parts"][0]["locks"].pop()
    assert refine.shape(other) != refine.shape(PIECES) == refine.shape(json.loads(json.dumps(PIECES)))


def test_a_seam_that_wriggles_costs_and_a_plain_curve_does_not():
    bent = json.loads(json.dumps(PIECES))
    part = bent["Hair"]["cage"]["parts"][0]
    curve = ((0, 0, 0.1), (3, 20, 0.15), (9, 40, 0.18), (18, 60, 0.19))
    part["top"] = [{"seams": [[x + d, y] for x in (0, 30, 60)], "off": o} for d, y, o in curve]
    for lock, x in zip(part["locks"], (45, 75), strict=True):
        lock["to"], lock["off"] = [x, 80], 0.19
    calm = refine.waves(bent)
    assert calm["Hair", 0, 0, 0] == pytest.approx(0, abs=1e-6)
    part["top"][2]["seams"][1][0] -= 12
    once = refine.waves(bent)
    worse = {k[3] for k in once if once[k] > calm[k] + 10}
    assert worse == {1}
    part["top"][2]["off"] = 0.05
    assert all(refine.waves(bent)[k] > once[k] for k in once)


def test_a_better_mean_never_hides_a_part_that_got_worse():
    def measure(pieces):
        x = pieces["Hair"]["cage"]["parts"][0]["locks"][0]["to"][0]
        return {
            "score": x / 100,
            "faults": 0,
            "blame": {"左.1": {"bare": 50}, "左.2": {"over": 20 * abs(x - 15)}},
        }

    done = refine.run(PIECES, PIECES, measure, {}, 60)
    assert abs(done["pieces"]["Hair"]["cage"]["parts"][0]["locks"][0]["to"][0] - 15) * 20 <= refine.ROOM


def test_a_side_mirrored_from_another_piece_is_mended_where_it_is_written():
    pieces = {
        "L": {"cage": {"parts": [PART]}},
        "R": {"cage": {"parts": [{"mirror": ["L", 1], "rename": ["左", "右"]}]}},
    }
    where = refine.locks_of(pieces)
    assert where["右.2"] == where["左.2"] == ("L", 0, 1)

    def measure(tried):
        x = tried["L"]["cage"]["parts"][0]["locks"][0]["to"][0]
        return {"score": 1 - abs(x - 20) / 100, "faults": 0, "blame": {"右.1": {"over": 10 * abs(x - 20)}}}

    done = refine.run(pieces, pieces, measure, {}, 60)
    assert done["kept"] and done["pieces"]["R"] == pieces["R"]


@pytest.mark.parametrize(
    "own, tip, start", [({}, {}, 0), ({}, {"hook": 9}, 9), ({"hook": 21}, {"hook": 9}, 21)]
)
def test_a_hook_is_changed_from_what_the_lock_has(own, tip, start):
    pieces = json.loads(json.dumps(PIECES))
    part = pieces["Hair"]["cage"]["parts"][0]
    part["tip"] = tip
    part["locks"][0] |= own
    more = refine.moved(pieces, "hook", ("Hair", 0, 0), 6)
    assert more["Hair"]["cage"]["parts"][0]["locks"][0]["hook"] == start + 6
    less = refine.moved(pieces, "hook", ("Hair", 0, 0), -6)
    assert (less is None) == (start < 6)
