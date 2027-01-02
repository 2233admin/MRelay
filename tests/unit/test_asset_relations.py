# SPDX-License-Identifier: GPL-3.0-only
"""A figure of a few parts loses some between rounds; the book says which, and what goes back with what."""

import pytest

from mrelay.asset import relations

LINKS = [
    ["cape", "joined", "collar", "sewn at the neck"],
    ["cape", "covers", "sleeve", "over its top edge"],
    ["front", "same", "rear", "one head of hair"],
    ["brooch", "covers", "cape", "pinned on it"],
]


def book(last, worked=(), **more):
    first = {"cape": 1.0, "collar": 1.0, "sleeve": 1.0, "boots": 1.0, "brooch": 1.0}
    first |= {"front": 2.0, "rear": 2.0}
    rounds = [
        {"number": 1, "worked": list(first), "scores": first},
        {"number": 2, "worked": list(worked), "scores": {**first, **last}},
    ]
    return {"relations": LINKS, "rounds": rounds, **more}


def test_close_parts_are_thought_of_and_far_ones_are_not():
    t = relations.think(book({}, keep={"cape": ["two layers"]}), "cape")
    assert {p for p, _, _ in t["look"]} == {"collar", "sleeve", "brooch"}
    assert t["skip"] == ["boots", "front", "rear"] and t["keep"] == ["two layers"]


def test_what_got_worse_is_told_and_goes_back_with_what_it_is_joined_to():
    b = book({"cape": 4.0, "rear": 2.2})
    assert relations.lost(b) == [("cape", 4.0, 1.0, 1)]
    assert relations.back(b) == [(["cape", "collar"], 1)]
    assert relations.forgotten(b) == pytest.approx(3.2 / 7)


def test_what_was_worked_on_is_left_for_the_eye():
    b = book({"cape": 4.0, "collar": 4.0, "rear": 5.0}, worked=["collar"])
    assert relations.back(b) == [(["front", "rear"], 1)]


def test_a_pick_by_eye_stands_above_the_ruler():
    b = book({"front": 0.5, "rear": 0.5}, worked=["front"], picked={"front": 1})
    assert relations.best(b)["front"][0] == 1 and relations.back(b) == [(["front", "rear"], 1)]
    with pytest.raises(ValueError, match="挑了不同的版"):
        relations.back({**b, "picked": {"front": 1, "rear": 2}})
    with pytest.raises(ValueError, match="账上没有"):
        relations.best({**b, "picked": {"front": 9}})


def test_shuffled_keeps_the_kinds_and_moves_the_names():
    b = book({})
    mixed = relations.shuffled(b, 1)
    assert [r[1] for r in mixed["relations"]] == [r[1] for r in LINKS]
    assert {p for r in mixed["relations"] for p in r[::2][:2]} == {p for r in LINKS for p in r[::2][:2]}
    assert [r[::2][:2] for r in mixed["relations"]] != [r[::2][:2] for r in LINKS]
    assert mixed["rounds"] == b["rounds"]


def test_wrong_relations_are_refused_and_chinese_kinds_are_read():
    assert relations.read([["领", "连着", "身"]]) == [("领", "joined", "身", "")]
    for wrong in (["a", "near", "b"], ["a", "joined", "a"]):
        with pytest.raises(ValueError):
            relations.read([wrong])


def test_told_names_the_round_to_look_at():
    words = relations.told(book({"cape": 4.0}), "sleeve")
    assert "做：sleeve" in words and "第 1 版" in words and "一起退回第 1 版：cape、collar" in words
