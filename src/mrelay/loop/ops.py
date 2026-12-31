# SPDX-License-Identifier: GPL-3.0-only
"""`loop.*`: the book of an experiment. Agents write rounds and propose rules; only a person says whether
it is any good."""

from __future__ import annotations

import json

from ..agent import runtime as runtime_mod
from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic

_GOAL = Param("goal", "str", "目标的名字", required=True)
_SAID = Param("said", "enum", "可以还是不行", choices=logic.SAID, required=True)


def _root():
    return runtime_mod.current().project_root


def _told(text, what):
    try:
        told = json.loads(text)
    except ValueError as e:
        raise ValueError(f"{what} 不是合法的 JSON：{e}") from None
    if not isinstance(told, dict):
        raise ValueError(f"{what} 要是一个 JSON 对象")
    return told


def _goal(ctx, v):
    book = logic.goal(_root(), _told(v["plan"], "plan"))
    return Result(
        True, f"目标 {book['goal']}：{len(book['systems'])} 个子系统", {"systems": list(book["systems"])}
    )


def _round(ctx, v):
    one = logic.add_round(_root(), v["goal"], _told(v["round"], "round"))
    what, why = logic.next_step(logic.load(_root(), v["goal"]), one["system"])
    word = {"first": "起点", "better": "变好", "worse": "变差", "same": "没变"}[one["ruler"]]
    return Result(
        True, f"第 {one['n']} 轮：{word}，{one['score']:.2f}。下一步：{what}。{why}", one | {"next": what}
    )


def _state(ctx, v):
    said = logic.state(logic.load(_root(), v["goal"]))
    part = said["systems"][said["work_on"]]
    return Result(
        True, f"整体 {said['whole']:.2f}；先做{said['work_on']}：{part['next']}。{part['because']}", said
    )


def _rule(ctx, v):
    rule = logic.add_rule(_root(), v["goal"], _told(v["rule"], "rule"))
    return Result(True, f"规则 {rule['id']} 等人点头", {"id": rule["id"]})


def _judge(ctx, v):
    one = logic.judge(_root(), v["goal"], v["round"], v["said"], v["words"])
    what, why = logic.next_step(logic.load(_root(), v["goal"]), one["system"])
    return Result(True, f"第 {one['n']} 轮{one['said']}。下一步：{what}。{why}", {"next": what})


def _judge_rule(ctx, v):
    rule = logic.judge_rule(_root(), v["goal"], v["rule"], v["said"])
    return Result(True, f"规则 {rule['id']}：{rule['state']}", {})


for _op in (
    Operation(
        id="loop.goal",
        label="定目标和量法",
        description="Set what an experiment is for and how each part of it is measured. Every measure needs "
        "`floor` (what luck or something unrelated gets), `good` (what finished work of a person "
        "gets) and `noise` (how much the same thing differs measured twice). Rounds and rules "
        "already written are kept.",
        params=(
            Param(
                "plan",
                "str",
                'JSON：{"goal": 名字, "purpose": 最后要达到什么, "subject": 拿谁做, '
                '"held": [没调过的对象，只用来验], '
                '"systems": {子系统: {"weight": 数, "measures": {量法: {"floor", "good", "noise", "how"}}}}}',
                required=True,
            ),
        ),
        run=_goal,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="loop.round",
        label="记一轮",
        description="Write down one round: the one thing that was changed, why it should help, what kind of "
        "difficulty it is, and all measures of that part. Says whether it got better than the "
        "round to beat and the one thing to do next: go on, go back, ask the person, change the "
        "method, or repair the ruler.",
        params=(
            _GOAL,
            Param(
                "round",
                "str",
                'JSON：{"system", "changed": 改了什么, "why": 为什么会更好, "kind": 激活/示范/都难, '
                '"values": {量法: 数}, "arm": 哪种做法, "on": 在哪个 held 对象上验, "picture": 图}',
                required=True,
            ),
        ),
        run=_round,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="loop.state",
        label="看进度",
        description="Where an experiment stands: how far each part is, how often ruler and person agreed, the"
        " accepted rules, what waits for the person, and the next thing to do. Read this before "
        "starting a round.",
        params=(_GOAL,),
        run=_state,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="loop.rule",
        label="提一条规则",
        description="Propose a lasting rule learnt from rounds. It needs a check on a measure, or a reason "
        "why it cannot be checked. It counts once the person has accepted it; from then on a "
        "round that breaks it is a step back.",
        params=(
            _GOAL,
            Param(
                "rule",
                "str",
                'JSON：{"text", "from": [轮次], "check": {"measure", "at_least" 或 "at_most"}, '
                '"no_check": 查不了的原因, "subjects": [在哪些角色上成立]}',
                required=True,
            ),
        ),
        run=_rule,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="loop.judge",
        label="这一轮行不行",
        description="人来判一轮；说不行要写哪里不行",
        params=(
            _GOAL,
            Param("round", "int", "第几轮", required=True, min=1),
            _SAID,
            Param("words", "str", "哪里不行，或哪里好", default=""),
        ),
        run=_judge,
        undo=False,
        agent=False,
    ),
    Operation(
        id="loop.judge_rule",
        label="这条规则要不要",
        description="人来定一条规则以后算不算数",
        params=(_GOAL, Param("rule", "str", "规则编号", required=True), _SAID),
        run=_judge_rule,
        undo=False,
        agent=False,
    ),
):
    REGISTRY.add(_op)
