# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pytest

from mrelay.asset import moments, record, tries
from mrelay.core.ops import Operation, Param, Registry, Result


@pytest.mark.parametrize(
    ("said", "kept"),
    [
        (r"D:\work\My Things\a b\pack", "pack"),
        (r"看 C:\Users\Jo Smith\x.png，再改", "看 x.png，再改"),
        ('{"p": "D:\\\\\\\\x\\\\\\\\y.png"}', '{"p": "y.png"}'),
        ("/home/jo/pic/a.png", "a.png"),
        (r"\\nas\share\f.png", "f.png"),
        ("~/x/y.png", "y.png"),
        ("D:/a.png", "a.png"),
        ("maria 改了 marias", "*** 改了 marias"),
        ("用 sk-abcdefghijklmnop1234 试", "用 *** 试"),
        (
            "前/后/左 1/2 https://a.b/c/d assets/whale/a.png",
            "前/后/左 1/2 https://a.b/c/d assets/whale/a.png",
        ),
    ],
)
def test_places_keys_and_names_are_left_out(said, kept):
    assert record.clean(said, people={"maria"}) == kept


def test_secrets_by_their_key_and_long_things():
    assert record.clean({"api_key": "abc", "parts": "head"}, people=()) == {"api_key": "***", "parts": "head"}
    long = "话" * 400
    assert (
        len(record.clean(long, people=())) < 400 and record.clean({"words": long}, people=())["words"] == long
    )
    assert record.clean(list(range(50)), people=())[-1] == "…共 50 个"


def test_the_record_is_only_added_to(tmp_path):
    record.add(tmp_path, {"op": "a.b", "to": 1, "changed": ["head"]})
    record.add(tmp_path, {"op": "a.c", "to": 2, "changed": ["hair"]})
    rows = record.read(tmp_path)
    assert [r["op"] for r in rows] == ["a.b", "a.c"] and record.since(rows, 2) == {"hair"}
    assert record.outside({"head": "a", "hair": "x", "hat": "q"}, {"head": "b", "hair": "y"}, {"hair"}) == [
        "head",
        "hat",
    ]


def test_what_was_said_finds_its_moment():
    rows = [{"number": 1, "try": 1, "at": 10}, {"number": 2, "try": 2, "at": 20}, {"number": 3, "at": 30}]
    looks = [
        {"try": 1, "at": 9, "good": True, "words": "好"},
        {"try": 2, "at": 19, "good": False, "words": "歪了"},
        {"try": 3, "at": 25, "good": None, "words": ""},
    ]
    assert moments.good(rows, looks) == 1 and moments.good(rows, looks, after=1) == 0
    looks[2] |= {"good": True, "words": "可以了"}  # nothing had changed since the second
    assert moments.good(rows, looks) == 2 and moments.spoken(rows, looks)[2]["words"] == "可以了"


def test_the_list_puts_every_operation_before_the_moment_it_led_to():
    rows = [{"number": 1, "try": 1}, {"number": 2, "try": 4}]
    log = [
        {"op": "asset.walk", "to": 1},
        {"op": "x.y", "to": 2},
        {"op": "asset.said", "to": 3, "params": {"number": 1}},
        {"op": "x.z", "to": 3},
    ]
    assert [(q["op"], q["at"]) for q in moments.done(rows, log, [])] == [
        ("asset.walk", 0),
        ("asset.said", 0),
        ("x.y", 1),
        ("x.z", 2),
    ]


def test_parts_that_were_to_stay_are_named():
    rows = [
        {"number": 1, "parts": {"head": "a", "hair": "x", "hat": "q"}},
        {"number": 2, "parts": {"head": "b", "hair": "y"}},
    ]
    assert moments.strayed(rows, {"parts": ["head"], "from": 1}) == ["hair", "hat"]
    assert moments.strayed(rows, None) == [] == moments.strayed([], {"parts": [], "from": 1})


def test_a_listener_hears_of_an_operation_before_it_runs(tmp_path):
    registry, heard = Registry(), []

    def run(context, values):
        heard.append("run")
        return Result(True)

    registry.add(Operation("a.b", "x", "x", run, params=(Param("n", "int", "n", default=1),)))
    registry.add_before(lambda op, actor, values: heard.append(values))
    registry.add_observer(lambda op, actor, values, result: heard.append(values))
    registry.invoke("a.b", {}, None, actor="human")
    assert heard[1] == "run" and heard[0] is heard[2]
    heard.clear()
    registry.invoke("a.b", {"strange": 1}, None, actor="human")
    assert heard == [{}]  # it was refused, so nothing ran
    registry.add_before(lambda *_: 1 / 0)
    assert registry.invoke("a.b", {}, None, actor="human").ok


def test_judging_marks_the_moment_in_the_page(tmp_path):
    moments.add(tmp_path, {"parts": {"head": "a"}, "step": "head", "try": 1, "at": 1})
    tries.add(tmp_path, {"try": 1})
    record.add(tmp_path, {"op": "asset.walk", "to": 1})
    stamp = moments.stamp(tmp_path)
    tries.judge(tmp_path, 1, True, "像")
    told = moments.told(tmp_path, "doll", (4, 3))
    assert (
        told["moments"][0]["said"]["good"] and told["done"][0]["at"] == 0 and moments.stamp(tmp_path) != stamp
    )


def test_the_picture_that_shows_the_change_is_taken():
    def row(step, **parts):
        return {"step": step, "parts": parts, "pictures": dict.fromkeys(moments.KINDS, "x.png")}

    was = row("head", head="a", hair_back="x", skirt="q")
    assert moments.show(was, None) == "own"
    assert moments.show(row("head", head="b", hair_back="x", skirt="q"), was) == "own"
    assert moments.show(row("head", head="a", hair_back="y", skirt="q"), was) == "head"
    assert moments.show(row("head", head="b", hair_back="x"), was) == "whole"


def test_only_what_changed_is_lit():
    row, was = {"parts": {"a": "2", "b": "1"}}, {"parts": {"b": "1", "a": "1"}}
    marks = np.array([[2, 4, 0, 5]])
    before = np.array([[4, 2, 4, 2]])  # the parts are counted in each on its own
    where = moments.moved(row, was, marks, before)
    assert where.tolist() == [[True, False, True, False]]
    clay = np.array([[0.5, 0.5, 0.96, 0.5]])
    out = moments.lit(clay, np.array([[0.6, 0.6, 0.5, 0.5]]), where)
    assert out[0, 0, 0] > out[0, 0, 2] + 0.1 and (out[0, 1] == 0.5).all() and out[0, 2, 2] < 0.96


def test_long_notes_are_broken_into_lines():
    assert moments.wrapped("短", 10) == "短"
    lines = moments.wrapped("字" * 35, 10).split("\n")
    assert [len(q) for q in lines] == [10, 10] and lines[1].endswith("…")
