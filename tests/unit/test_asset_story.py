# SPDX-License-Identifier: GPL-3.0-only
"""The history as steps that can be done again, as far as it needs no Blender."""

import json

import numpy as np
import pytest

from mrelay.asset import moments, story
from mrelay.core.ops import Operation, Registry, Result


def thing(points, build="a", rest="plain", faces=2, **more):
    return {
        "build": build,
        "faces": faces,
        "points": {"co": np.array(points, np.float32), **more},
        "rest": rest,
        "place": [],
    }


FLAT = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
BENT = [[0, 0, 0], [1, 0, 0.5], [0, 1, 0]]
WIDE = [[0, 0, 0], [3, 0, 0], [0, 3, 0]]


@pytest.mark.parametrize("amount, up", [(0, 0), (0.5, 0.25), (1, 0.5), (1.5, 0.75)])
def test_an_edit_goes_on_top_of_another_shape(amount, up):
    source, points = story.merged(thing(FLAT), thing(BENT), thing(WIDE), amount)
    assert source == "mine" and np.allclose(points["co"], [[0, 0, 0], [3, 0, up], [0, 3, 0]])


def test_an_edit_that_does_not_fit_says_why():
    flat, bent = thing(FLAT), thing(BENT)
    finer = thing([*FLAT, [1, 1, 0]], build="b", faces=5)
    with pytest.raises(story.Misfit, match="2 面 → 5 面"):
        story.merged(flat, bent, finer, 1, "头")
    with pytest.raises(story.Misfit, match="换了布线"):
        story.merged(flat, finer, thing(WIDE), 1, "头")
    assert (
        story.merged(flat, finer, flat, 1)[0] == "new"
    )  # nothing had changed before it: then it is as it was
    with pytest.raises(story.Misfit, match="不能只用一部分"):
        story.merged(flat, finer, flat, 0.5)
    with pytest.raises(story.Misfit, match="两边都改了"):
        story.merged(flat, thing(BENT, rest="thick"), thing(WIDE, rest="round"), 1)
    with pytest.raises(story.Misfit, match="没有了 key/笑"):
        story.merged(
            thing(FLAT, **{"key/笑": np.zeros((3, 3))}), thing(BENT, **{"key/笑": np.ones((3, 3))}), flat, 1
        )
    assert story.merged(flat, thing(BENT, rest="thick"), thing(WIDE), 1)[0] == "new"


def test_the_order_of_the_faces_does_not_matter():
    one, (corner, face) = story.ordered([0, 1, 2, 3, 1, 4, 2], [0, 4])
    other, (corner2, face2) = story.ordered([2, 1, 4, 2, 3, 0, 1], [0, 3])
    assert one == other and list(face) == [1, 0] and list(face2) == [0, 1]
    assert np.array_equal(np.array([0, 1, 2, 3, 1, 4, 2])[corner], np.array([2, 1, 4, 2, 3, 0, 1])[corner2])
    assert story.ordered([0, 1, 2, 3, 1, 2, 4], [0, 4])[0] != one and story.ordered([], [])[0] == b""


def rows():
    by = [
        [{"do": "op", "op": "asset.cover", "params": {"name": "q", "height": 1.6}, "changed": ["head"]}],
        [
            {"do": "op", "op": "test.size", "params": {"part": "head", "by": 1.1}, "changed": ["head"]},
            {"do": "script", "file": "a.py", "function": "hair", "text": "t", "params": {"width": 0.5}},
        ],
        [story.by_hand(["head"])],
    ]
    out = [
        {"number": n, "came": n - 1, "parts": {"head": str(n)}, "note": "", "by": q}
        for n, q in enumerate(by, 1)
    ]
    out.append(
        {"number": 4, "came": 2, "line": "宽", "parts": {"head": "4"}, "by": [story.by_hand(["head"])]}
    )
    out.append(
        {"number": 5, "came": 4, "line": "宽", "parts": {"head": "5"}, "by": [story.by_hand(["head"])]}
    )
    return out


def test_lines_leave_each_other_and_keep_their_way():
    have = rows()
    assert moments.lines(have) == {
        moments.MAIN: {"from": 0, "first": 1, "last": 3},
        "宽": {"from": 2, "first": 4, "last": 5},
    }
    assert [r["number"] for r in moments.path(have, 5)] == [1, 2, 4, 5]
    old = [{"number": n, "parts": {}} for n in (1, 2, 3)]  # written before there were lines
    assert [r["number"] for r in moments.path(old, 3)] == [1, 2, 3] and moments.came(old, old[0]) is None


def test_work_goes_on_where_it_stands(tmp_path):
    for n in range(3):
        moments.add(tmp_path, {"parts": {"head": str(n)}})
    assert moments.here(tmp_path, moments.read(tmp_path)) == {"number": 3, "line": moments.MAIN}
    moments.go(tmp_path, 1, "新")
    assert moments.add(tmp_path, {"parts": {}})["came"] == 1
    last = moments.add(tmp_path, {"parts": {}})
    assert (last["came"], last["line"], last["number"]) == (4, "新", 5)
    moments.go(tmp_path, 3, moments.MAIN)
    assert "line" not in moments.add(tmp_path, {"parts": {}})


def test_a_step_is_named_and_gets_other_numbers():
    have = rows()
    row, place = story.chosen(have, "2", {"width": 1})
    assert place == 1 and story.chosen(have, "2.1", {})[1] == 0
    with pytest.raises(ValueError, match=r"2\.1 test\.size"):
        story.chosen(have, "2", {})
    with pytest.raises(ValueError, match="只有 2 件事"):
        story.chosen(have, "2.3", {})
    new = story.with_numbers(row["by"][place], {"width": 0.8})
    assert new["params"] == {"width": 0.8} and row["by"][place]["params"] == {"width": 0.5}
    for bad in ({"wide": 1}, {"width": "x"}, {"width": True}, {"width": float("nan")}):
        with pytest.raises(ValueError):
            story.with_numbers(row["by"][place], bad)


def test_what_cannot_leave_this_computer_cannot_be_done_again(tmp_path):
    (tmp_path / "a.json").write_text("1", "utf-8")
    values = {
        "file": str(tmp_path / "a.json"),
        "api_key": "abcd",
        "other": "D:/elsewhere/b.png",
        "by": 2,
        "long": "啊" * 999,
    }
    params, lost, files = story.portable(values, tmp_path)
    assert params == {"file": "a.json", "by": 2, "long": "啊" * 999} and lost == ["api_key", "other"]
    assert files == {"a.json": story.sign(b"1")}
    assert "不能重放" in story.stuck({"lost": lost}) and not story.stuck({"do": "op"})


def test_a_script_is_kept_as_it_was(tmp_path):
    (tmp_path / "steps").mkdir()
    file = tmp_path / "steps" / "a.py"
    file.write_text("def hair(width=0.5, *, locks=3, at):\n    pass\n", "utf-8")
    sign, text = story.keep_text(tmp_path, "a.py")
    assert story.signature(text, "hair") == {"width": 0.5, "locks": 3, "at": None}
    step = {"do": "script", "file": "a.py", "function": "hair", "text": sign, "params": {}}
    file.write_text("def hair(): pass", "utf-8")
    code = story.call(tmp_path, [step, step, {"do": "hand"}], "result = have")
    assert code.count("def hair(width") == 1 and code.endswith("result = have\n")
    file.write_text("def other(): pass\n\ndef hair(): pass", "utf-8")
    two = step | {"text": story.keep_text(tmp_path, "a.py")[0]}
    with pytest.raises(story.Misfit, match="都有 hair"):
        story.call(tmp_path, [step, two], "")
    for bad in ("../a.py", "b.py", "a.txt"):
        with pytest.raises(ValueError):
            story.keep_text(tmp_path, bad)
    with pytest.raises(ValueError, match="都要有名字"):
        story.signature("def f(*a): pass", "f")


def test_the_history_as_text_says_the_numbers_and_stays_short():
    have = rows()
    looks = [{"try": 1, "at": 0, "good": False, "words": "头太小"}]
    at = {"number": 5, "line": "宽"}
    text = story.told(have, looks, 5, at, lambda q: {"by": 1.1})
    assert "主线（1–3）；宽（从 2 分出，4–5，现在在这）" in text
    assert "2.2 脚本 a.py 的 hair width=0.5" in text and "by=" not in text and "\n3" not in text
    many = [{"number": n, "parts": {"head": str(n)}, "note": "改" * 50} for n in range(1, 400)]
    for room in (500, 2000, 6000):
        text = story.told(many, looks, 399, {"number": 399, "line": moments.MAIN}, lambda q: {}, room)
        assert len(text) <= room and "\n399 " in text and "更早的" in text


def test_two_moments_are_compared():
    have = rows()
    have[2]["checks"] = {"EAR_CREASE": 0.9, "MESH_QUADS/head": 1.0}
    have[4]["checks"] = {"EAR_CREASE": 0.1, "MESH_QUADS/head": 0.5}
    found = moments.compared(have, 3, 5)
    assert found["parts"] == ["head"] and len(found["better"]) == len(found["worse"]) == 1, found
    assert "0.9" in found["better"][0].split("→")[0]
    assert moments.compared(have, 1, 5)["failed"][0] is None


def test_an_operation_gives_others_only_its_own_rights():
    reg = Registry()
    reg.add(
        Operation(
            id="a.cut", label="x", description="x", run=lambda c, v: Result(True, "cut"), effect="destructive"
        )
    )
    reg.add(Operation(id="a.all", label="x", description="x", run=lambda c, v: reg.within("a.cut", {}, c)))
    assert reg.invoke("a.all", {}, None, actor="human").ok
    assert reg.invoke("a.all", {}, None, actor="agent", tier="自动执行").outputs == {"pending": True}
    with pytest.raises(PermissionError):
        reg.within("a.cut", {}, None)


def test_the_page_plays_each_line(tmp_path):
    for row in rows():
        moments.add(tmp_path, {**row, "step": "head"})
    told = moments.told(tmp_path, "q", (1, 1))
    assert [q["moments"] for q in told["lines"]] == [[0, 1, 2], [0, 1, 3, 4]] and told["lines"][1]["own"] == [
        3,
        4,
    ]
    assert told["moments"][1]["did"][1].startswith("脚本 a.py 的 hair width=0.5") and json.dumps(told)
