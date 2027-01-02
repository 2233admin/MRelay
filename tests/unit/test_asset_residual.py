# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""对不上的地方要分得清是谁的错：造一张已知答案的画，分别弄坏画、弄坏模型、不画，看它说得对不对。"""

import numpy as np

from mrelay.asset import residual

PLAN = {
    "scale": 640,
    "back": 44,
    "floor": 731,
    "level": 389,
    "tilt": -3.35,
    "views": [{"turn": t, "x": x} for t, x in ((0, 271), (71, 731), (180, 1291), (286, 1774))],
}
TRUE = {
    "肩": np.array([0.066, -0.062, 0.604]),
    "肘": np.array([0.13, -0.045, 0.508]),
    "腕": np.array([0.19, -0.05, 0.428]),
}


def drawn(name, turns=(0, 71, 180), shift=None):
    out = []
    for t in turns:
        a, b = residual.camera(PLAN, t)
        out.append((t, a @ TRUE[name] + b + (shift or {}).get(t, 0), False))
    return out


def one(rows, name):
    return next(v for v in rows if v.name == name)


def test_turns_and_mirror_read_the_same_point():
    seen = drawn("腕", (0, 71))
    a, b = residual.camera(PLAN, 286)
    seen.append((286, a @ (TRUE["腕"] * residual.MIRROR) + b, True))  # her other hand
    p, off = residual.alone(PLAN, seen)
    assert np.allclose(p, TRUE["腕"], atol=1e-6) and off.max() < 1e-6


def test_one_view_cannot_say_how_deep():
    assert residual.alone(PLAN, drawn("腕", (0,))) is None


def test_our_fault_comes_with_the_way_back():
    model = {**TRUE, "腕": TRUE["腕"] + [-0.02, 0.06, 0]}
    v = one(residual.judge(PLAN, {"腕": drawn("腕")}, model), "腕")
    assert v.kind == residual.OURS
    assert np.allclose(v.move, [0.02, -0.06, 0], atol=0.002)
    assert "往左 20 毫米" in residual.told(v, 640) and "往前 60 毫米" in residual.told(v, 640)


def test_a_drawing_at_odds_with_itself_is_not_chased():
    seen = drawn("腕", shift={71: np.array([0, 14.0]), 0: np.array([0, -14.0])})
    v = one(residual.judge(PLAN, {"腕": seen}, TRUE), "腕")
    assert v.kind == residual.DRAWING and v.drawing > 8 and v.ours < 3


def test_what_is_not_drawn_comes_from_the_body_and_the_clothes():
    far = np.linalg.norm(TRUE["腕"] - TRUE["肘"]) / np.linalg.norm(TRUE["肘"] - TRUE["肩"])
    model = {**TRUE, "肘": TRUE["肘"] + [0, 0.03, 0.01]}
    rows = residual.judge(
        PLAN,
        {"腕": drawn("腕")},
        model,
        hints=[("肩", TRUE["肩"], 0.005), ("肘", TRUE["肘"], 0.008)],
        ratios=[("肘", "腕", far, "肩", "肘")],
    )
    v = one(rows, "肘")
    assert v.kind == residual.ABSENT and np.linalg.norm(v.target - TRUE["肘"]) < 0.004


def test_nothing_known_leaves_it_where_it_is():
    v = one(residual.judge(PLAN, {}, {"肘": TRUE["肘"]}), "肘")
    assert v.kind == residual.ABSENT and np.linalg.norm(v.move) < 1e-4


def test_a_point_that_is_hard_to_read_is_allowed_to_be_further_off():
    seen = {"腕": drawn("腕")}
    model = {"腕": TRUE["腕"] + [0.01, 0, 0]}
    assert one(residual.judge(PLAN, seen, model), "腕").kind == residual.OURS
    assert one(residual.judge(PLAN, seen, model, read={"腕": 4}), "腕").kind == residual.FINE


def test_an_arm_goes_through_the_middle_of_its_sleeve():
    wrong = {**TRUE, "肩": TRUE["肩"] + [-0.02, 0, 0]}
    half = (TRUE["肩"] + TRUE["肘"]) / 2
    rows = residual.judge(
        PLAN,
        {"腕": drawn("腕")},
        wrong,
        hints=[("肩", wrong["肩"], 0.03), ("肘", TRUE["肘"], 0.003)],
        through=[(half, "肩", "肘", 0.002)],
    )
    spot = {v.name: v.target for v in rows}
    assert np.linalg.norm(residual.aside(half, spot["肩"], spot["肘"])) < 0.002
