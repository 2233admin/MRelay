# SPDX-License-Identifier: GPL-3.0-only
"""Plan and proposal operations. The Agent proposes and runs steps; approval and control are human."""

from __future__ import annotations

import json
import time

from ..core import audit
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from ..memory import logic as memory_logic
from . import approvals, cards, instructions, logic, planner, proposals, questions
from . import runtime as runtime_mod
from .skills import logic as skill_logic


def _rt():
    return runtime_mod.current()


def _load(rt, plan_id: str) -> logic.PlanState:
    if not logic.valid_plan_id(plan_id):
        raise ValueError("plan_id is not a valid plan id")
    plans = logic.derive(audit.read(rt.log_path))
    if plan_id not in plans:
        raise ValueError(f"no plan {plan_id}")
    return plans[plan_id]


def _answer(rt, op_id, values, ok, message, plan_id, outputs=None):
    """Result carrying the plan view as it is after this operation (its own record applied)."""
    extra = dict(outputs or {})
    pseudo = {"op": op_id, "params": values, "ok": ok, "outputs": {"plan_id": plan_id, **extra}}
    result = {"plan_id": plan_id, **extra}
    plan = logic.derive([*audit.read(rt.log_path), pseudo]).get(plan_id)
    if plan is not None:
        result.update(logic.view(plan))
    return Result(ok, message, result)


def _propose(ctx, v):
    rt = _rt()
    steps = logic.parse_steps(v["steps_json"])
    logic.check_steps(REGISTRY, steps)
    plan_id = logic.new_plan_id()
    return _answer(
        rt, "plan.propose", v, True, f"计划已提交：{v['title']}", plan_id, {"step_count": len(steps)}
    )


def draft_plan(ctx, rt, brief, context="", *, team=False, demo=False, actor="human"):
    """Plan a brief with the local model and submit it for review; the shared path for every drafting op."""
    scene = getattr(ctx, "scene", None)
    if scene is not None:
        from .scene_context.ops import prompt_for

        context = f"{prompt_for(scene)}\n\n{context}" if context else prompt_for(scene)
    memo = memory_logic.prompt_block(rt.project_root)
    if memo:
        context = f"{memo}\n\n{context}" if context else memo
    steps = planner.steps_for(REGISTRY, rt, brief, context, team=team, demo=demo)
    raw = {"title": brief[:64], "steps_json": json.dumps(steps, ensure_ascii=False)}
    return REGISTRY.invoke(
        "plan.propose", raw, ctx, actor=actor, log_path=rt.log_path, project_root=rt.project_root
    )


def _skill_text(rt, key: str) -> str:
    return skill_logic.registry(rt.project_root).resolve(key).instructions


def _draft(ctx, v):
    rt = _rt()
    context = _skill_text(rt, v["skill"]) if v["skill"] else ""
    return draft_plan(ctx, rt, v["brief"], context, team=v["team"], demo=v["demo"])


def _cards_save(ctx, v):
    rt = _rt()
    known_skills = {row["key"] for row in skill_logic.list_skills(rt.project_root)}
    card = cards.save(
        rt.project_root,
        name=v["name"],
        text=v["text"],
        skill=v["skill"],
        op_ids=v["ops"],
        known_ops={op.id for op in REGISTRY.all() if op.agent},
        known_skills=known_skills,
    )
    return Result(True, f"已保存卡牌：{card['name']}", {"card": card["id"]})


def _cards_remove(ctx, v):
    rt = _rt()
    removed = cards.remove(rt.project_root, v["card"])
    return Result(True, f"已移除卡牌：{removed['name']}", {"card": v["card"]})


def _cards_send(ctx, v):
    rt = _rt()
    card = cards.get(rt.project_root, v["card"])
    raw = {"brief": cards.brief(card), "team": False, "demo": False, "skill": card["skill"]}
    return REGISTRY.invoke(
        "plan.draft", raw, ctx, actor="human", log_path=rt.log_path, project_root=rt.project_root
    )


def _instructions_open(ctx, v):
    target = instructions.create(_rt().project_root)
    return Result(True, f"项目说明：{target}", {"path": str(target)})


def _instructions_save(ctx, v):
    target = instructions.write(_rt().project_root, v["text"])
    return Result(True, f"已保存项目说明：{target.name}", {"path": str(target)})


def _revise(ctx, v):
    rt = _rt()
    old = _load(rt, v["plan_id"])
    context = "上一版计划：\n" + json.dumps(old.steps, ensure_ascii=False)
    answered = questions.answered_for_plan(rt.project_root, v["plan_id"])
    if answered:
        context += "\n已回答的提问：\n" + "\n".join(f"- {row['text']} → {row['answer']}" for row in answered)
    result = draft_plan(ctx, rt, v["note"], context)
    if not result.ok:
        return result
    new = result.outputs["plan_id"]
    return _answer(rt, "plan.revise", v, True, "已提交修改版", new, {"old_plan_id": v["plan_id"]})


def _need(plan: logic.PlanState, ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(f"{message}（当前状态：{plan.status}）")


def _wait_for_answers(rt, plan_id: str) -> None:
    """A plan with an open question waits: it cannot be approved or run until the human answers."""
    if questions.open_for_plan(rt.project_root, plan_id):
        raise ValueError("计划有待回答的提问，请先在面板中回答或跳过")


def _approve(ctx, v):
    rt = _rt()
    plan = _load(rt, v["plan_id"])
    _need(plan, plan.status == "proposed", "只能批准待审计划")
    _wait_for_answers(rt, v["plan_id"])
    return _answer(rt, "plan.approve", v, True, "已批准", v["plan_id"])


def _state_change(op_id, check, message):
    def run(ctx, v):
        rt = _rt()
        plan = _load(rt, v["plan_id"])
        check(plan)
        return _answer(rt, op_id, v, True, message, v["plan_id"])

    return run


def _run_next(ctx, v):
    rt = _rt()
    plan = _load(rt, v["plan_id"])
    _wait_for_answers(rt, v["plan_id"])
    if not plan.runnable:
        return _answer(rt, "plan.run_next", v, False, f"计划不可执行（{plan.status}）", v["plan_id"])
    step = plan.next_step()
    result = logic.agent_invoke(
        REGISTRY, step["op"], step["params"], ctx, log_path=rt.log_path, project_root=rt.project_root
    )
    if not result.ok:
        return _answer(
            rt, "plan.run_next", v, False, result.message, v["plan_id"], {"failed": True, "step": plan.cursor}
        )
    return _answer(
        rt, "plan.run_next", v, True, result.message, v["plan_id"], {"step": plan.cursor, "op": step["op"]}
    )


def _replay(ctx, v):
    from ..automation import logic as auto
    from ..automation import ops as auto_ops

    rt = _rt()
    _load(rt, v["plan_id"])
    folder = auto.replay_folder(rt.project_root, v["plan_id"])
    auto_ops.launch_viewer(rt, folder)
    return _answer(rt, "plan.replay", v, True, "已打开回放", v["plan_id"])


def _export_markdown(ctx, v):
    rt = _rt()
    plan = _load(rt, v["plan_id"])
    lines = [f"# {plan.title}", "", f"状态：{logic.view(plan)['state']}", ""]
    for index, step in enumerate(plan.steps, 1):
        note = ", ".join(f"{k}={val}" for k, val in sorted(step["params"].items()))
        lines.append(f"{index}. `{step['op']}`" + (f" — {note}" if note else ""))
    target = inside(rt.project_root / ".mrelay" / "plans" / f"{plan.id}.md", rt.project_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Result(
        True, f"计划已导出：{target.name}", {"path": target.relative_to(rt.project_root).as_posix()}
    )


def _approval_decide(ctx, v, *, approve: bool):
    rt = _rt()
    card = approvals.find(audit.read(rt.log_path), v["ref"])
    if not approve:
        return Result(True, f"已拒绝：{card['op']}", {"ref": card["ref"]})
    result = REGISTRY.invoke(
        card["op"], card["params"], ctx, actor="human", log_path=rt.log_path, project_root=rt.project_root
    )
    return Result(result.ok, result.message, {"ref": card["ref"], **result.outputs})


def _question_ask(ctx, v):
    rt = _rt()
    options = questions.parse_options(v["options_json"])
    if v["plan_id"]:
        _load(rt, v["plan_id"])
    item = questions.ask(rt.project_root, v["text"], options, v["plan_id"])
    return Result(True, f"已提问：{item['text']}", {"question": item["id"], "plan_id": v["plan_id"]})


def _question_answer(ctx, v):
    rt = _rt()
    item = questions.answer(rt.project_root, v["question"], v["answer"])
    return Result(True, f"已回答：{item['answer']}", {"question": item["id"]})


def _question_skip(ctx, v):
    rt = _rt()
    item = questions.skip(rt.project_root, v["question"])
    return Result(True, "已跳过提问", {"question": item["id"]})


def _mcp_read(ctx, v):
    rt = _rt()
    names = proposals.names(rt.project_root)
    if not names:
        raise ValueError("没有待审提案")
    name = names[-1]
    data = proposals.read(rt.project_root, name)
    return Result(
        True,
        f"提案 {data['op']}",
        {
            "proposal": name,
            "op": data["op"],
            "params_json": json.dumps(data["params"], ensure_ascii=False),
        },
    )


def _mcp_apply(ctx, v):
    rt = _rt()
    data = proposals.read(rt.project_root, v["proposal"])
    steps = [{"op": data["op"], "params": data["params"]}]
    logic.check_steps(REGISTRY, steps)
    raw = {"title": f"提案 {data['op']}", "steps_json": json.dumps(steps, ensure_ascii=False)}
    result = REGISTRY.invoke(
        "plan.propose", raw, ctx, actor="human", log_path=rt.log_path, project_root=rt.project_root
    )
    if result.ok:
        proposals.archive(rt.project_root, v["proposal"])
    return result


def _mcp_export(ctx, v):
    rt = _rt()
    if "scene.list" not in {op.id for op in REGISTRY.all()}:
        raise ValueError("scene.list is not registered")
    result = REGISTRY.invoke(
        "scene.list", {}, ctx, actor="human", log_path=rt.log_path, project_root=rt.project_root
    )
    if not result.ok:
        return result
    folder = rt.project_root / proposals.REPORTS
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(result.outputs, ensure_ascii=False, indent=1), encoding="utf-8")
    return Result(True, f"报告已导出：{path.name}", {"path": path.relative_to(rt.project_root).as_posix()})


_REF = Param("ref", "str", "审批编号", required=True)
_PLAN_ID = Param("plan_id", "str", "计划编号", required=True)
_PROPOSAL = Param("proposal", "str", "提案文件名", required=True)

_OPS = [
    Operation(
        id="plan.propose",
        label="提出计划",
        description="提交计划等待人工批准；steps_json 为 JSON 数组，每项含 op 与 params",
        params=(
            Param("title", "str", "计划名称", required=True),
            Param("steps_json", "str", "步骤（JSON）", required=True),
        ),
        run=_propose,
        undo=False,
    ),
    Operation(
        id="plan.draft",
        label="生成计划",
        description="由本机模型把需求规划为已登记操作的步骤，并提交待批准",
        params=(
            Param("brief", "str", "需求", required=True),
            Param("team", "bool", "团队协作", default=False),
            Param("demo", "bool", "演示回放", default=False),
            Param("skill", "str", "按技能说明规划（可选）", default=""),
        ),
        run=_draft,
        undo=False,
        agent=False,
        scheduled=True,
    ),
    Operation(
        id="plan.revise",
        label="提交修改",
        description="按修改意见重新规划，原计划标为已修改",
        params=(_PLAN_ID, Param("note", "str", "修改意见", required=True)),
        run=_revise,
        undo=False,
        agent=False,
    ),
    Operation(
        id="plan.approve",
        label="批准计划",
        description="人工批准计划，之后 Agent 才能执行其步骤；有待回答的提问时不能批准",
        params=(_PLAN_ID,),
        run=_approve,
        undo=False,
        agent=False,
    ),
    Operation(
        id="plan.reject",
        label="放弃计划",
        description="人工放弃待审计划",
        params=(_PLAN_ID,),
        run=_state_change(
            "plan.reject", lambda p: _need(p, p.status == "proposed", "只能放弃待审计划"), "已放弃"
        ),
        undo=False,
        agent=False,
    ),
    Operation(
        id="plan.pause",
        label="暂停",
        description="人工暂停计划",
        params=(_PLAN_ID,),
        run=_state_change("plan.pause", lambda p: _need(p, not p.paused, "已暂停"), "已暂停"),
        undo=False,
        agent=False,
    ),
    Operation(
        id="plan.resume",
        label="继续",
        description="人工恢复已暂停的计划",
        params=(_PLAN_ID,),
        run=_state_change(
            "plan.resume",
            lambda p: _need(p, p.paused and p.owner == "agent", "当前不能继续"),
            "已继续",
        ),
        undo=False,
        agent=False,
    ),
    Operation(
        id="plan.takeover",
        label="接管计划",
        description="人工接管：Agent 停止执行该计划",
        params=(_PLAN_ID,),
        run=_state_change("plan.takeover", lambda p: None, "已接管"),
        undo=False,
        agent=False,
    ),
    Operation(
        id="plan.run_next",
        label="执行下一步",
        description="执行已批准计划的下一步",
        params=(_PLAN_ID,),
        run=_run_next,
        undo=False,
    ),
    Operation(
        id="plan.replay",
        label="回放演示",
        description="在独立的 Blender 进程中打开该计划的回放",
        params=(_PLAN_ID,),
        run=_replay,
        undo=False,
        agent=False,
    ),
    Operation(
        id="mcp.read_proposal",
        label="读取待审提案",
        description="读取 MCP 服务排队的一条提案",
        params=(),
        run=_mcp_read,
        undo=False,
        agent=False,
    ),
    Operation(
        id="mcp.apply_proposal",
        label="审核并应用提案",
        description="把提案转为待批准计划，并归档提案文件",
        params=(_PROPOSAL,),
        run=_mcp_apply,
        undo=False,
        agent=False,
    ),
    Operation(
        id="mcp.export_report",
        label="导出场景报告",
        description="导出当前场景快照，供 MCP 客户端读取",
        params=(),
        run=_mcp_export,
        undo=False,
        agent=False,
    ),
]

_OPS += [
    Operation(
        id="plan.export_markdown",
        label="计划存为 Markdown",
        description="把计划导出到项目 .mrelay/plans 下的 Markdown 文件",
        params=(_PLAN_ID,),
        run=_export_markdown,
        undo=False,
        agent=False,
        effect="writes_files",
    ),
    Operation(
        id="question.ask",
        label="提问",
        description="向人工提出一个澄清问题（最多 4 个选项，空列表为自由回答）；只记录在项目中，不改动场景",
        params=(
            Param("text", "str", "问题", required=True),
            Param("options_json", "str", "选项（JSON 字符串数组，可为空）", default=""),
            Param("plan_id", "str", "关联计划（可选）", default=""),
        ),
        run=_question_ask,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="approval.approve",
        label="批准并执行",
        description="人工批准一条被档位拦下的操作，并以人工身份执行",
        params=(_REF,),
        run=lambda ctx, v: _approval_decide(ctx, v, approve=True),
        undo=False,
        agent=False,
    ),
    Operation(
        id="approval.reject",
        label="拒绝",
        description="人工拒绝一条被档位拦下的操作，不执行",
        params=(_REF,),
        run=lambda ctx, v: _approval_decide(ctx, v, approve=False),
        undo=False,
        agent=False,
    ),
    Operation(
        id="question.answer",
        label="回答提问",
        description="人工回答一个待答问题",
        params=(
            Param("question", "str", "提问编号", required=True),
            Param("answer", "str", "回答", required=True),
        ),
        run=_question_answer,
        undo=False,
        agent=False,
    ),
    Operation(
        id="question.skip",
        label="跳过提问",
        description="人工跳过一个待答问题",
        params=(Param("question", "str", "提问编号", required=True),),
        run=_question_skip,
        undo=False,
        agent=False,
    ),
    Operation(
        id="cards.save",
        label="新建卡牌",
        description="保存一张卡牌：名称、指令内容，可选绑定技能和操作编号（逗号分隔）",
        params=(
            Param("name", "str", "卡牌名称", required=True),
            Param("text", "str", "指令内容", required=True),
            Param("skill", "str", "绑定技能", default=""),
            Param("ops", "str", "绑定操作编号（逗号分隔）", default=""),
        ),
        run=_cards_save,
        undo=False,
        agent=False,
    ),
    Operation(
        id="cards.remove",
        label="移除卡牌",
        description="移除一张卡牌",
        params=(Param("card", "str", "卡牌编号", required=True),),
        run=_cards_remove,
        undo=False,
        agent=False,
    ),
    Operation(
        id="cards.send",
        label="发送给 Agent",
        description="把卡牌的指令与绑定技能发给规划，生成待批准计划",
        params=(Param("card", "str", "卡牌编号", required=True),),
        run=_cards_send,
        undo=False,
        agent=False,
    ),
    Operation(
        id="agent.instructions_open",
        label="创建说明文件",
        description="在项目 .mrelay 目录创建 AGENT.md（已存在则不改动），并报告路径",
        params=(),
        run=_instructions_open,
        undo=False,
        agent=False,
    ),
    Operation(
        id="agent.instructions_save",
        label="保存项目说明",
        description="覆盖项目的 AGENT.md，规划时作为参考资料读取",
        params=(Param("text", "str", "项目说明（Markdown）", required=True),),
        run=_instructions_save,
        undo=False,
        agent=False,
    ),
]

for _op in _OPS:
    REGISTRY.add(_op)
