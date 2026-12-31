"""Locks that lie on one another without going through, and `groom.steps`."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_block  # noqa: E402
from test_groom_author import call, ok  # noqa: E402

empty, head, cap = test_groom_block.empty, test_groom_block.head, test_groom_block.cap
folder = test_groom_block.folder
net, across = test_groom_block.net, test_groom_block.across


def test_the_covered_lock_sinks_and_the_upper_one_stays():
    from mrelay.character.groom import apart, block, store

    x, z = np.meshgrid(np.linspace(-0.4, 0.4, 7), np.linspace(0.6, -0.6, 13), indexing="ij")

    def sheet(out, tilt=0.0, shift=0.0):
        p = np.stack([x + shift, -out - tilt * z, z], -1).reshape(-1, 3)
        return p + store.MIDDLE

    upper, lower = sheet(1.5), sheet(1.45, 0.12, 0.3)
    n = len(upper)
    lines = [np.arange(n).reshape(7, 13), np.arange(n, 2 * n).reshape(7, 13)]
    made = block.Net(["上", "下"], lines, np.concatenate([upper, lower]), thick=0.04, outlined=True)
    before, after, far = apart.apart(made)
    assert before > 0 and after < 0.2 * before
    assert np.allclose(made.points[:n], upper) or np.allclose(made.points[n:], lower)  # one of them only
    assert 0 < far < 0.35


def test_thickness_does_not_turn_a_narrow_lock_inside_out():
    from mrelay.character.groom import even

    a = np.linspace(0, np.pi, 9)
    x, t = np.meshgrid(a, np.linspace(0, 1, 9), indexing="ij")
    p = np.stack([0.04 * np.cos(x), -0.04 * np.sin(x), -t], -1).reshape(-1, 3)
    normal = np.stack([np.cos(x), -np.sin(x), 0 * x], -1).reshape(-1, 3)
    lines = [np.arange(81).reshape(9, 9)]
    deep = even.deep(p, normal, lines, np.full(81, 0.1))
    inner = p - normal * deep[:, None]
    edge, inside = np.diff(p[lines[0]], axis=0), np.diff(inner[lines[0]], axis=0)
    assert (np.einsum("ijk,ijk->ij", edge, inside) > 0).all()
    assert np.allclose(even.deep(p * 100, normal, lines, np.full(81, 0.1)), 0.1)


def test_apart_lowers_the_crossings_of_a_whole_head(cap):
    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.5}), look=False)
    ok("groom.finish", denser=1, look=False)
    ok("groom.bend", lines=across("后中右", 0.3, 2.0), look=False)
    ok("groom.finish", thick=0.06, apart=False, look=False)
    rows = ok("groom.apart").outputs["pieces"]
    assert all(r["after"] <= r["before"] for r in rows.values())


def test_the_steps_are_measured_on_the_hair(cap):
    def missing():
        return {s["n"] for s in ok("groom.steps").outputs["steps"] if not s["ok"]}

    assert {3, 9} <= missing()
    first = next(s for s in ok("groom.steps").outputs["steps"] if s["n"] == 9)
    assert "groom.open" in first["next"]
    ok("groom.finish", denser=2, look=False)
    assert 6 not in missing()


def test_steps_and_apart_say_what_to_begin_with(head):
    for name in ("groom.steps", "groom.apart"):
        said = call(name)
        assert not said.ok and said.message


@pytest.mark.parametrize("top", ["甲", "乙"])
def test_the_plan_says_which_of_two_crossing_locks_lies_on_top(top):
    from mrelay.character.groom import apart, block, plan, store

    x, z = np.meshgrid(np.linspace(-0.3, 0.3, 7), np.linspace(0.6, -0.6, 13), indexing="ij")

    def sheet(slant):
        return np.stack([x + slant * z, 0 * x - 1.5, z], -1).reshape(-1, 3) + store.MIDDLE

    n = x.size
    lines = [np.arange(n).reshape(7, 13), np.arange(n, 2 * n).reshape(7, 13)]
    made = block.Net(
        ["甲", "乙"], lines, np.concatenate([sheet(0.5), sheet(-0.5)]), thick=0.04, outlined=True
    )
    low = "乙" if top == "甲" else "甲"
    told = {top: {"role": "定势", "over": [low]}, low: {"role": "过渡"}}
    before, after, _ = apart.apart(made, over=plan.order(told))
    assert before > 0 and after < 0.3 * before
    middle = {k: made.points[made.lines[i][2:5, 5:8]][..., 1].mean() for i, k in enumerate(["甲", "乙"])}
    assert middle[top] < middle[low] - 0.02  # nearer to who looks from the front
