"""Goal reading rules ported from the original squad planner, and the role-preset gate. Pure Python."""

import itertools
import random

import pytest

from mrelay.agent.squad import plan_rules, roles


def test_copies_from_chinese_wording():
    plan = plan_rules.copy_plan("三位英雄各做一把椅子")
    assert plan is not None
    assert (plan.copies, plan.heroes, plan.noun) == (3, 3, "椅子")


def test_single_count_without_heroes_is_not_copies():
    assert plan_rules.copy_plan("做三把椅子") is None


def test_english_each_wording_makes_copies():
    plan = plan_rules.copy_plan("three heroes each build a chair")
    assert plan is not None and plan.copies == 3


def test_minimum_squad_size_solo_and_team():
    assert plan_rules.minimum_squad_size("做一个小屋") == 1
    assert plan_rules.minimum_squad_size("做一个小屋", team=True) == 3
    assert plan_rules.minimum_squad_size("如何做小屋") == 1


def test_followup_resume_solo_team_flags():
    assert plan_rules.is_followup("把它再高一点")
    assert plan_rules.is_resume_request("继续")
    assert not plan_rules.is_resume_request("继续做一个新的桌子")
    assert plan_rules.is_solo_request("你一个人做")
    assert not plan_rules.is_solo_request("不要你一个人做")
    assert plan_rules.wants_team("一起做个桌子")


def test_explicit_new_creation_is_not_followup():
    assert not plan_rules.is_followup("重新制作一个小屋")


@pytest.mark.parametrize("seed", range(20))
def test_copy_plan_counts_round_trip(seed):
    rng = random.Random(seed)
    count = rng.randint(2, plan_rules.MAX_COPIES)
    phrase = f"做{count}把椅子，每人一把"
    plan = plan_rules.copy_plan(phrase)
    assert plan is not None
    assert plan.copies == count
    assert plan.heroes <= plan_rules.MAX_AT_ONCE


@pytest.mark.parametrize("seed", range(20))
def test_copy_spot_row_is_centred(seed):
    rng = random.Random(seed)
    copies = rng.randint(2, plan_rules.MAX_COPIES)
    xs = [plan_rules.copy_spot(i, copies)[0] for i in range(copies)]
    assert abs(sum(xs)) < 1e-6
    assert all(b - a == pytest.approx(plan_rules.COPY_SPACING) for a, b in itertools.pairwise(xs))


def test_copy_name_uses_letters_and_keeps_chinese():
    assert plan_rules.copy_name("椅子", 0, chinese=True) == "椅子_A"
    assert plan_rules.copy_name("chair", 1, chinese=False) == "Chair_B"


def test_preset_allows_its_tools_only():
    assert roles.allowed("builder", "geometry.add_primitive")
    assert roles.allowed("inspector", "verify.in_frame")
    assert not roles.allowed("inspector", "geometry.add_primitive")
    assert not roles.allowed("builder", "nodes.edit")


def test_unknown_preset_is_refused():
    with pytest.raises(ValueError):
        roles.preset("persona")


def test_catalogue_has_no_persona_fields():
    for row in roles.catalogue():
        assert set(row) == {"id", "label", "capabilities", "tools", "skills"}
