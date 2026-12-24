# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/runtime/squad_plan.py (plan shape: crew size, copies,
# team). The model call is planner.steps_for, which goes through generation.llm.
"""Turns a natural-language goal into a squad plan: the shape read from the words, and the steps
planned by the local model. Nothing is executed here."""

from __future__ import annotations

from typing import Any

from ..planner import steps_for
from . import logic, plan_rules


def shape(goal: str, *, team: bool = False) -> dict[str, Any]:
    """The squad shape the wording asks for. Pure: no model, no scene."""
    copies = plan_rules.copy_plan(goal)
    roles = plan_rules.minimum_squad_size(goal, team=team)
    if copies is not None:
        roles = max(roles, min(copies.heroes, plan_rules.MAX_AT_ONCE))
    return {
        "roles": min(max(roles, 1), logic.MAX_ROLES),
        "team": bool(team or plan_rules.wants_team(goal)),
        "solo": plan_rules.is_solo_request(goal),
        "followup": plan_rules.is_followup(goal),
        "resume": plan_rules.is_resume_request(goal),
        "copies": None
        if copies is None
        else {"copies": copies.copies, "heroes": copies.heroes, "noun": copies.noun},
    }


def plan(registry, runtime, goal: str, *, team: bool = False, context: str = "") -> dict[str, Any]:
    """Shape plus planned steps and their assignment to roles. One model call, nothing run."""
    if plan_rules.is_resume_request(goal):
        raise ValueError("继续请求没有新的目标，请使用小队中已有的交接记录")
    info = shape(goal, team=team)
    steps = steps_for(registry, runtime, goal, context, team=info["team"])
    groups = logic.assign(steps, info["roles"])
    return {
        **info,
        "steps": steps,
        "assignment": [{"role": f"r{i}", "steps": g} for i, g in enumerate(groups, 1)],
    }
