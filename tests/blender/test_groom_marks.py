"""Marks on the drawing become the numbers of the steps; braids, mirrored lines, sections, sewn gaps."""

import itertools
import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")


import test_groom_block  # noqa: E402
from test_groom_author import call, ok  # noqa: E402
from test_groom_block import hair, net, sound  # noqa: E402
from test_groom_views import SIZE, calibrated  # noqa: E402

empty, head, folder, cap = (getattr(test_groom_block, n) for n in ("empty", "head", "folder", "cap"))
COLOURS = json.dumps({"hair": [[400, 225]], "skin": [[400, 520]]})


def views_now():
    from mrelay.character.groom import author, views

    return views.load(bpy.context.scene[author.VIEWS])[0]


def outline(name, view):
    """A lock of the net as somebody would draw round it."""
    now = net()
    q = now.lines[now.at(name)]
    left, right = (views_now()[view].pixels(now.points[q[k]]) for k in (0, -1))
    return np.r_[left, right[::-1]].round(1).tolist()


def test_marks_become_the_numbers_of_the_steps(cap, folder):
    ok("groom.cut", cuts=json.dumps({"刘海右|刘海中": 0.4, "刘海中|刘海左": 0.4}), look=False)
    regions = [
        {"name": n, "view": v, "pts": outline(n, w)}
        for n, v, w in (
            ("刘海右", "front", "front"),
            ("刘海中", "front", "front"),
            ("刘海左", "front", "front"),
            ("后中右", "rear", "back"),
        )
    ]
    x, y = np.mean(regions[1]["pts"], 0)
    thin = [[x - 4, y], [x + 4, y], [x + 6, y + 1.5 * SIZE], [x, y + 2 * SIZE]]
    regions.append({"name": "细丝", "view": "front", "pts": np.array(thin).tolist()})
    calibrated(folder, colours=COLOURS)  # with the hair on it
    (folder / "marks.json").write_text(json.dumps({"regions": regions}, ensure_ascii=False), "utf-8")
    told = {
        "path": "marks.json",
        "views": json.dumps({"rear": "back"}),
        "names": json.dumps({"刘海中": "中"}),
    }
    out = ok("groom.read", **told).outputs
    names = list(out["locks"])
    assert {"刘海右", "中", "刘海左", "后中右"} <= set(names) and out["added"]
    at = {n: names.index(n) for n in ("刘海左", "中", "刘海右")}
    assert (at["中"] - at["刘海左"]) % len(names) == (at["刘海右"] - at["中"]) % len(names) == 1
    spans = [q[:2] for q in out["locks"].values()]
    ring = [*spans, [q + 360 for q in spans[0]]]
    assert all(abs(a[1] - b[0]) < 0.2 for a, b in itertools.pairwise(ring))
    assert list(out["open"]) == ["细丝"] and out["open"]["细丝"]["from"] == "中"
    assert set(out["added"]) <= set(out["lines"])  # what nobody marked follows the drawing
    ok("groom.cap", locks="marks", look=False)
    assert net().names == names
    ok("groom.cut", cuts="marks", look=False)
    ok("groom.bend", lines="marks", look=False)
    ok("groom.finish", thick=0.05, look=False)
    ok("groom.open", locks="marks", look=False)
    assert sound()[5]["name"][-1] == "细丝"


def test_a_view_that_does_not_fit_is_left_out_and_named(cap, folder):
    a, b = (np.array(outline("侧右", v)) for v in ("right", "front"))
    b[:, 1] += 1.5 * SIZE * (b[:, 1] - b[:, 1].min()) / np.ptp(b[:, 1])  # its tip is somewhere else there
    marks = {
        "regions": [{"name": "侧右", "view": v, "pts": p.tolist()} for v, p in (("right", a), ("front", b))]
    }
    result = ok("groom.read", marks=json.dumps(marks))
    assert "侧右 只用" in result.message and len(result.outputs["lines"]["侧右"]) == 1


def test_a_mirrored_line_moves_the_lock_across_the_head(cap):
    ok("groom.finish", denser=1, look=False)
    old = net()
    q = old.lines[old.at("刘海左")]
    line = views_now()["front"].pixels(old.points[q[len(q) // 2]])[2:]
    line[:, 0] += np.linspace(0, 0.7 * SIZE, len(line))
    told = {"lines": json.dumps({"刘海左": {"front": line.round(1).tolist()}}), "look": False}
    assert "刘海右 照 刘海左 镜像" in ok("groom.bend", mirror="true", **told).message
    new = net()
    tips = [new.points[new.lines[new.at(n)][:, -1]].mean(0) for n in ("刘海左", "刘海右")]
    assert abs(tips[0][0] + tips[1][0]) < 0.08 and abs(tips[0][2] - tips[1][2]) < 0.08
    result = call("groom.bend", mirror=json.dumps({"后左": "后右"}), **told)
    assert not result.ok and "没有线" in result.message
    ok("groom.finish", thick=0.05, look=False)
    sound()


def test_a_cut_can_be_sewn_shut(cap):
    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.6}), look=False)
    before = net()
    i = before.at("后中右")
    ok("groom.cut", zip=json.dumps({"后中右|后中左": 0.2}), look=False)
    now = net()
    rows = now.lines[i].shape[1] - 1
    assert before.joined(i)[1] < now.joined(i)[1] == round(0.8 * rows)
    ok("groom.finish", thick=0.05, look=False)
    sound()
    result = call("groom.cut", zip=json.dumps({"后中右|刘海中": 0.4}), look=False)
    assert not result.ok


def test_a_lock_can_have_a_ridge_or_be_flat(cap):
    def points():
        return np.array([v.co for v in hair().data.vertices])

    result = call("groom.finish", form="脊", look=False)
    assert not result.ok and "denser" in result.message  # two faces across have no section
    ok("groom.finish", thick=0.06, denser=1, look=False)
    round_, now = points(), net()
    ok("groom.finish", form=json.dumps({"后中右": "脊", "后中左": "平"}), look=False)
    moved = points() - round_
    middle = {
        n: now.lines[now.at(n)][len(now.lines[now.at(n)]) // 2, -4] for n in ("后中右", "后中左", "后左")
    }
    assert moved[middle["后中右"], 1] > 0.001 and moved[middle["后中左"], 1] < -0.001  # out at the back is +y
    assert np.abs(moved[middle["后左"]]).max() < 1e-4
    sound()
    result = call("groom.finish", form="圆的", look=False)
    assert not result.ok and "脊" in result.message


@pytest.mark.parametrize(("weave", "many"), [("三股", 3), ("反三股", 3), ("鱼骨", 6), ("麻花", 2)])
def test_a_braid_hangs_on_the_same_net(cap, weave, many):
    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.3}), look=False)
    ok("groom.finish", denser=1, thick=0.05, look=False)
    now = net()
    q = now.lines[now.at("后中右")]
    line = views_now()["back"].pixels(now.points[q[len(q) // 2]])[5:]
    line = np.c_[line, np.full(len(line), 0.5 * SIZE)].round(1).tolist()
    ok("groom.open", locks=json.dumps({"辫": {"from": "后中右", "back": line, "weave": weave}}), look=False)
    x = sound()  # one body still
    assert [n for n in x[5]["name"] if n.startswith("辫.")] == [f"辫.{k + 1}" for k in range(many)]
    ok("groom.finish", bends=0.5, look=False)  # an earlier step again
    assert sum(n.startswith("辫.") for n in sound()[5]["name"]) == many
    ok("groom.open", remove="辫", look=False)
    assert not [n for n in sound()[5]["name"] if n.startswith("辫")]


def test_sliding_round_the_head_keeps_the_distance_from_it(cap):
    from mrelay.character.groom import live, operators, store

    def points():
        return live.frame(bpy.context.scene, []).into(hair(), store.read(hair())[0])

    ok("groom.finish", denser=1, thick=0.05, look=False)
    before = points()
    ok("groom.add", tool="SLIDE", values=json.dumps({"root": 0, "mid": 12, "tip": 12}))
    after = points()
    a, b = (np.linalg.norm((p - operators.AXIS)[:, :2], axis=1) for p in (before, after))
    assert np.abs(a - b).max() < 1e-3 and np.abs(before[:, 2] - after[:, 2]).max() < 1e-3
    assert np.linalg.norm(before - after, axis=1).max() > 0.1
    sound()


def test_what_cannot_be_read_is_said(cap):
    for values, said in (
        ({}, "给一个"),
        ({"marks": "{}"}, "一束都没有"),
        (
            {
                "marks": json.dumps(
                    {"regions": [{"name": "一", "view": "上", "pts": [[0, 0], [9, 0], [9, 9]]}]}
                )
            },
            "上",
        ),
    ):
        result = call("groom.read", **values)
        assert not result.ok and said in result.message, result.message
    bpy.context.scene.pop("mrelay_groom_marks", None)
    result = call("groom.bend", lines="marks", look=False)
    assert not result.ok and "groom.read" in result.message
