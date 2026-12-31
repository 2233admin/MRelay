"""The book of an experiment: who judges what, and what it says to do next."""

import pytest

from mrelay.loop import logic

GOAL = {
    "goal": "头",
    "purpose": "并排看认得出是同一个人",
    "subject": "甲",
    "systems": {
        "头发": {
            "weight": 3,
            "measures": {
                "线": {"floor": 0.3, "good": 0.8, "noise": 0.02},
                "偏差": {"floor": 20.0, "good": 0.0, "noise": 1.0},
            },
        },
        "脸": {"measures": {"轮廓": {"floor": 0.7, "good": 1.0, "noise": 0.01}}},
    },
}


@pytest.fixture
def root(tmp_path):
    logic.goal(tmp_path, GOAL)
    return tmp_path


def turn(root, line, off=10.0, **more):
    told = {
        "system": "头发",
        "changed": "改刘海",
        "why": "太厚",
        "kind": "激活",
        "values": {"线": line, "偏差": off},
    }
    return logic.add_round(root, "头", told | more)


def step(root, system="头发"):
    return logic.next_step(logic.load(root, "头"), system)[0]


def test_luck_is_worth_nothing_and_the_weakest_measure_counts(root):
    assert turn(root, 0.3, 0.0)["score"] == 0
    assert turn(root, 0.55, 0.0)["score"] == 0.5
    assert turn(root, 0.8, 15.0)["score"] == 0.25


def test_one_measure_that_got_worse_is_enough_for_worse(root):
    turn(root, 0.4)
    assert turn(root, 0.6, 14.0)["ruler"] == "worse"
    assert turn(root, 0.41, 9.5)["ruler"] == "same"
    assert turn(root, 0.5, 8.0)["ruler"] == "better"


def test_the_person_is_asked_only_about_what_got_better(root):
    turn(root, 0.4)
    assert step(root) == "问人"
    logic.judge(root, "头", 1, "可以")
    turn(root, 0.3)
    assert step(root) == "退回"
    turn(root, 0.5)
    assert step(root) == "问人"
    assert logic.state(logic.load(root, "头"))["waiting"]["rounds"] == [3]


def test_when_ruler_and_person_disagree_the_ruler_is_repaired(root):
    turn(root, 0.4)
    logic.judge(root, "头", 1, "可以")
    turn(root, 0.6)
    logic.judge(root, "头", 2, "不行", "像泥巴")
    assert step(root) == "改尺子"
    assert logic.agreement(logic.load(root, "头")) == (0.0, 1)


def test_a_refused_round_is_not_the_one_to_beat(root):
    turn(root, 0.4)
    turn(root, 0.7)
    logic.judge(root, "头", 2, "不行", "像泥巴")
    assert turn(root, 0.5)["against"] == 1


def test_three_rounds_without_gain_ask_for_another_way(root):
    turn(root, 0.4)
    logic.judge(root, "头", 1, "可以")
    for _ in range(3):
        turn(root, 0.405)
    assert step(root) == "分头试"  # one line of work goes round in circles: fresh starts first
    for arm in ("甲", "乙"):
        turn(root, 0.405, arm=arm)
    assert step(root) == "换做法"
    turn(root, 0.405, kind="示范")
    assert step(root) == "接着改"


def test_an_accepted_rule_makes_a_round_a_step_back(root):
    turn(root, 0.4)
    rule = logic.add_rule(
        root, "头", {"text": "偏差不超过 12", "from": [1], "check": {"measure": "偏差", "at_most": 12}}
    )
    assert not turn(root, 0.5, 10.5)["broke"]
    assert turn(root, 0.9, 12.5)["broke"] == []
    logic.judge_rule(root, "头", rule["id"], "可以")
    assert turn(root, 0.9, 12.5)["ruler"] == "worse"


def test_a_rule_needs_a_check_or_a_reason(root):
    turn(root, 0.4)
    with pytest.raises(ValueError, match="no_check"):
        logic.add_rule(root, "头", {"text": "好看", "from": [1]})
    with pytest.raises(ValueError, match="from"):
        logic.add_rule(root, "头", {"text": "好看", "no_check": "要人看", "from": [9]})


def test_a_task_that_cannot_tell_two_ways_apart_says_so(root):
    turn(root, 0.80, 0.0, arm="空手")
    turn(root, 0.80, 0.0, arm="有工具")
    assert "太容易" in logic.state(logic.load(root, "头"))["systems"]["头发"]["telling"]


def test_a_measure_without_luck_or_noise_is_refused(tmp_path):
    bad = {**GOAL, "systems": {"脸": {"measures": {"像": {"good": 1.0}}}}}
    with pytest.raises(ValueError, match="floor"):
        logic.goal(tmp_path, bad)


def test_new_measures_keep_the_rounds(root):
    turn(root, 0.4)
    logic.goal(root, GOAL)
    assert len(logic.load(root, "头")["rounds"]) == 1


def test_no_needs_words(root):
    turn(root, 0.4)
    with pytest.raises(ValueError, match="哪里"):
        logic.judge(root, "头", 1, "不行")


def test_only_a_person_judges():
    pytest.importorskip("mrelay.loop.ops")
    from mrelay.core.ops import REGISTRY

    assert not REGISTRY.get("loop.judge").agent and not REGISTRY.get("loop.judge_rule").agent
    assert REGISTRY.get("loop.round").agent


def test_only_the_newest_better_round_of_a_part_waits(root):
    turn(root, 0.4)
    turn(root, 0.5)
    turn(root, 0.6)
    assert logic.state(logic.load(root, "头"))["waiting"]["rounds"] == [3]


def test_what_the_person_took_is_checked_on_a_subject_nobody_tuned(tmp_path):
    logic.goal(tmp_path, GOAL | {"held": ["乙"]})
    turn(tmp_path, 0.4)
    assert step(tmp_path) == "问人"  # nothing is checked before a person has taken it
    logic.judge(tmp_path, "头", 1, "可以")
    assert step(tmp_path) == "换对象验"
    turn(tmp_path, 0.6, on="乙")
    assert step(tmp_path) == "接着改"
    turn(tmp_path, 0.5)
    assert logic.load(tmp_path, "头")["rounds"][-1]["against"] == 1  # the check is not the one to beat
    logic.judge(tmp_path, "头", 3, "可以")
    turn(tmp_path, 0.4, on="乙")
    assert step(tmp_path) == "改工具"


def test_only_subjects_that_are_held_back_can_be_checked(tmp_path):
    logic.goal(tmp_path, GOAL)
    with pytest.raises(ValueError, match="held"):
        turn(tmp_path, 0.4, on="丙")
    with pytest.raises(ValueError, match="held"):
        logic.goal(tmp_path, GOAL | {"held": ["甲"]})
