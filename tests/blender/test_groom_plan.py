"""What the locks are for, written down first and held against the hair."""

import json

import pytest

bpy = pytest.importorskip("bpy")

import test_groom_block  # noqa: E402
from test_groom_author import call, ok  # noqa: E402

empty, head, cap = test_groom_block.empty, test_groom_block.head, test_groom_block.cap
folder = test_groom_block.folder


def _one(role="过渡", over=(), **more):
    return {"role": role, "why": "画里最宽", "over": list(over), **more}


def _plan(told):
    return call("groom.plan", locks=json.dumps(told, ensure_ascii=False))


def test_the_hair_is_held_against_what_was_written(cap):
    def first():
        return ok("groom.steps").outputs["steps"][0]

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
