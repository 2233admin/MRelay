# SPDX-License-Identifier: GPL-3.0-only
"""What someone who works round after round is told."""

import json

import numpy as np
import pytest

from mrelay.asset import checks, live, loop, moments

AT = {
    "eye": [0.03, -0.1, 0.1],
    "nose": [0, -0.12, 0.06],
    "mouth": [0, -0.1, 0.03],
    "ear": [0.08, 0, 0.07],
    "chin": 0,
}


def test_places_of_a_head():
    spots = {
        "forehead": (0.01, -0.09, 0.17),
        "eyes": (-0.03, -0.1, 0.1),
        "nose": (0, -0.12, 0.06),
        "mouth": (0.01, -0.1, 0.03),
        "jaw": (0.05, -0.07, 0.02),
        "ears": (-0.085, 0, 0.07),
        "neck": (0, 0, -0.05),
        "skull": (0, 0.1, 0.15),
    }
    found = loop.regions(np.array(list(spots.values())), AT)
    assert [list(loop.REGIONS)[n] for n in found] == list(spots)


def test_a_change_that_missed_is_told():
    where = np.array([0, 0, 1, 2])  # forehead, forehead, eyes, nose
    row = {"head": loop.travel(np.array([0.05, 0.03, 0.01, 0]), where)}
    assert row["head"]["regions"]["forehead"] == [0.05, 0.889] and "nose" not in row["head"]["regions"]
    assert loop.told_moved(row, "额头")[1] == "" and "额头 5.0%" in loop.told_moved(row)[0]
    assert "几乎没动" in loop.told_moved(row, "nose")[1]
    assert "动得更多的是额头" in loop.told_moved(row, "眼睛")[1]
    assert loop.told_moved(row, "head")[1] == ""
    assert "什么都没动" in loop.told_moved({}, "额头")[1]
    row["skirt"] = {"most": 0.2}
    assert "skirt" in loop.told_moved(row, "额头")[1] and loop.told_moved(row, "skirt")[1] == ""
    assert "不认得" in loop.told_moved(row, "脑门")[1]


def history(*looks, said=None):
    """Looks as (how deep the crease of the ear is, the share of the lines that is met)."""
    rows, tried = [], []
    for n, (ear, met) in enumerate(looks, 1):
        found = {"EAR_CREASE": ear, "MESH_QUADS/head": 1.0}
        rows.append(
            {"number": n, "parts": {"head": str(n)}, "step": "head", "try": n, "checks": found, "set": "a"}
        )
        tried.append(
            {"try": n, "at": n, "near": ["head"], "near_met": [met, None], "good": None, "words": ""}
        )
    for n, good in (said or {}).items():
        tried[n - 1] |= {"good": good, "words": "x"}
    return rows, tried


def test_the_best_is_known_not_the_last():
    rows, looks = history((0.9, 0.3), (0.1, 0.4), (0.9, 0.2))
    assert loop.best(rows, looks, 3) == [2]
    said = loop.told_best(rows, looks, 3)
    assert "没过 0 项，现在 1 项" in said and "40%，现在 20%" in said and "number=2" in said
    assert loop.told_best(rows, looks, 2) == ""


def test_two_that_are_better_in_different_things_are_both_shown():
    rows, looks = history((0.1, 0.3), (0.9, 0.5))
    assert loop.best(rows, looks, 2) == [1, 2]
    assert "两个都给人看" in loop.told_best(rows, looks, 2) and "asset.back" not in loop.told_best(
        rows, looks, 2
    )


def test_what_a_person_likes_comes_first():
    rows, looks = history((0.9, 0.3), (0.1, 0.5), (0.9, 0.3), said={1: True})
    assert loop.best(rows, looks, 3)[:1] == [1] and 2 in loop.best(rows, looks, 3)
    rows, looks = history((0.9, 0.3), (0.1, 0.5), said={1: True, 2: False})
    assert loop.best(rows, looks, 2) == [1] and "人说不好" in loop.told_best(rows, looks, 2)


def test_only_what_was_measured_alike_is_compared():
    rows, looks = history((0.1, 0.4), (0.9, 0.4))
    rows[0]["set"] = "older"
    assert loop.best(rows, looks, 2) == [2]  # nothing to hold against each other
    looks[0]["near"] = ["hair_front"]
    assert loop.against(rows[0], rows[1], {q["try"]: q for q in looks}) == (0, 0, None, None)


def test_rounds_without_gain_lead_to_the_person():
    rows, looks = history((0.9, 0.3), (0.9, 0.4), (0.9, 0.4), (0.9, 0.39), (0.9, 0.405))
    assert loop.tired(rows, looks, 5) == 3 and "连着 3 轮" in loop.told_stop(rows, looks, 5, None)
    assert loop.tired(rows, looks, 2) == 0 and not loop.told_stop(rows, looks, 2, {"rounds": 9, "from": 0})
    assert "说好的 2 轮用完了" in loop.told_stop(rows, looks, 2, {"rounds": 2, "from": 3})


def test_a_note_is_shown_once_and_waits_for_an_answer(tmp_path):
    assert loop.remind(tmp_path) == ("", [])
    loop.say(tmp_path, " 刘海再短一点 ")
    loop.reply(tmp_path, "早了")  # it was not seen yet
    words, new = loop.remind(tmp_path)
    assert "刘海再短一点" in words and new == ["刘海再短一点"]
    words, new = loop.remind(tmp_path)
    assert "还没回" in words and "刘海" not in words and not new
    loop.reply(tmp_path, "剪到眉毛")
    assert loop.remind(tmp_path) == ("", []) and loop.notes(tmp_path)[0]["reply"] == "剪到眉毛"
    for bad in ("", " ", "啊" * 1001):
        with pytest.raises(ValueError):
            loop.say(tmp_path, bad)


def test_the_page_passes_a_note_on_only_with_its_key(tmp_path):
    page = live.Playback(tmp_path, "q", (1, 1), lambda n, p: (True, ""))
    page.arm("secret", 9)
    head = {"Host": "127.0.0.1:9", "Origin": "http://127.0.0.1:9", "Content-Type": "application/json"}

    def post(words, **more):
        body = json.dumps({"words": words}).encode()
        size = {"Content-Length": str(len(body))}
        return page.handle("POST", "/say", head | size | more, lambda n: body[:n]).status

    assert post("短一点") != 200 and not loop.notes(tmp_path)
    key = {"Authorization": "Bearer secret"}
    assert post("短一点", **key) == 200 and post("", **key) == 400 and post(3, **key) == 400
    assert [q["words"] for q in moments.told(tmp_path, "q", (1, 1))["notes"]] == ["短一点"]


def test_a_moment_says_what_the_newest_checks_found(tmp_path):
    moments.add(tmp_path, {"parts": {}, "checks": {"EAR_CREASE": 0.9}, "set": "older"})
    moments.measured(tmp_path, 1, {"EAR_CREASE": 0.5})
    row = moments.read(tmp_path)[0]
    assert row["checks"] == {"EAR_CREASE": 0.5} and row["set"] == checks.version()
    assert "0.9" in (tmp_path / "moments" / "moments.jsonl").read_text("utf-8")
