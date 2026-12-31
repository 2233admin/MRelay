"""What the locks are for, written down first and held against the hair."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_block  # noqa: E402
from test_groom_author import call, ok  # noqa: E402
from test_groom_views import calibrated  # noqa: E402

empty, head, cap = test_groom_block.empty, test_groom_block.head, test_groom_block.cap
folder = test_groom_block.folder


def _one(role="过渡", over=(), **more):
    return {"role": role, "why": "画里最宽", "over": list(over), **more}


def _plan(told):
    return call("groom.plan", locks=json.dumps(told, ensure_ascii=False))


def test_the_hair_is_held_against_what_was_written(cap):
    def first():
        return next(s for s in ok("groom.steps").outputs["steps"] if s["n"] == 0)

    assert "groom.plan" in first()["next"]
    names = test_groom_block.net().names
    told = {n: _one("定势" if n == names[0] else "过渡") for n in names} | {"没做": _one("打散")}
    assert _plan(told).ok
    assert "没做" in first()["locks"]
    assert ok("groom.plan").outputs["plan"] == told


@pytest.mark.parametrize(
    ("told", "word"),
    [
        ({"甲": {"role": "定势"}}, "why"),
        ({"甲": _one("主角")}, "role"),
        ({"甲": _one("过渡")}, "定势"),
        ({"甲": _one("定势", ["乙"])}, "乙"),
        ({"甲": _one("定势", ["乙"]), "乙": _one("过渡", ["甲"])}, "互相"),
    ],
)
def test_a_thought_with_a_hole_in_it_is_sent_back(empty, told, word):
    said = _plan(told)
    assert not said.ok and word in said.message


def test_big_locks_come_first_and_guesses_are_named(empty):
    said = _plan({"丝": _one("打散"), "边": _one("轮廓", guess=True), "主": _one("定势")})
    assert [s["lock"] for s in said.outputs["order"]] == ["主", "边", "丝"]
    assert said.outputs["guess"] == ["边"]


def test_order_width_and_a_fence_are_told_apart():
    from mrelay.character.groom import plan

    told = {"主": _one("定势", ["旁"]), "旁": _one("过渡"), "丝": _one("打散")}
    good = [("主.1", 0.6, "片"), ("主.2", 0.1, "片"), ("旁", 0.4, "片"), ("旁镜", 0.4, "片")]
    assert plan.against(told, good, {("主.1", "旁"): 9}, ["丝"]) == ([], [])
    assert "压反" in plan.against(told, good, {("旁", "主.1"): 9}, ["丝"])[0][0]
    assert "写了还没做" in plan.against(told, good, {}, [])[0][0]
    thin = [("主", 0.2, "片"), ("旁", 0.5, "片"), ("旁镜", 0.4, "片")]
    assert "定势" in plan.against(told, thin, {}, ["丝"])[0][0]
    row = [("主", 0.9, "片")] + [(f"旁.{n}", 0.4, "片") for n in range(5)]
    wrong, who = plan.against(told, row, {}, ["丝"])
    assert "栅栏" in wrong[0] and len(who) == 5


def _strokes(lie="back", **more):
    line = [[400, 210, 60], [400, 320, 90], [410, 430, 60], [420, 520, 0]]
    return {"locks": {"长": {"stroke": line, "lie": lie, "rows": 9, **more}}}


def test_one_drawing_is_enough_and_the_hair_hangs_clear_of_the_head(head, folder):
    from mrelay.character.groom import block, panels, store

    calibrated(folder)
    place, _, seen = block._start(bpy.context)
    one = {k: v for k, v in seen.items() if k == "front"}
    deep = {}
    for lie in ("back", "front"):
        net = panels.outline(one, _strokes(lie), block._skin(place))
        middle = net.points[net.lines[0]].mean(0)
        deep[lie] = (middle - store.MIDDLE) @ one["front"].eye
        across = net.points[net.lines[0][-1]] - net.points[net.lines[0][0]]
        out = np.cross(np.gradient(middle, axis=0), across)[2:-1] @ one["front"].eye
        assert (out > 0).all() if lie == "front" else (out < 0).all()  # its outside looks away from the head
    assert deep["back"][0] > 0.4 * deep["back"].min()  # the root stands on the crown, not behind the head
    assert deep["back"].max() < 0 < deep["front"].min()
    assert (np.diff(deep["back"]) < 0.08).all()  # it does not swing in under the head
    with pytest.raises(ValueError, match="lie"):
        panels.outline(one, _strokes("side"))
