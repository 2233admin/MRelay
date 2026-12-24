# SPDX-License-Identifier: GPL-3.0-only
"""Skill operations: reload, fill the chat, run through a conversation, plan from a skill, direct actions."""

from __future__ import annotations

import json

from ...core.ops import REGISTRY, Operation, Param, Result
from .. import ops as agent_ops
from .. import runtime as runtime_mod
from . import actions, content, export, logic

_SKILL = Param("skill", "str", "技能编号", required=True)


def _resolve(skill: str) -> str:
    rt = runtime_mod.current()
    return logic.registry(rt.project_root).resolve(skill).instructions


def _reload(ctx, v):
    rows = logic.list_skills()
    return Result(True, f"已载入 {len(rows)} 个技能", {"count": len(rows)})


def _fill_chat(ctx, v):
    return Result(True, "已填入对话", {"skill": v["skill"], "text": _resolve(v["skill"])})


def _run(ctx, v):
    rt = runtime_mod.current()
    return REGISTRY.invoke(
        "conversation.send",
        {"text": _resolve(v["skill"]), "scene_info": False, "reference": ""},
        ctx,
        actor="human",
        log_path=rt.log_path,
        project_root=rt.project_root,
    )


def _use_for_plan(ctx, v):
    rt = runtime_mod.current()
    name = logic.registry(rt.project_root).resolve(v["skill"]).name
    return agent_ops.draft_plan(ctx, rt, f"按技能「{name}」规划", _resolve(v["skill"]))


def _act(ctx, v):
    rt = runtime_mod.current()
    op_id = actions.op_for(v["skill"])
    params = json.loads(v["params_json"] or "{}")
    if not isinstance(params, dict):
        raise ValueError("params_json 必须是 JSON 对象")
    if op_id == "skills.save_content":
        params = {"skill": v["skill"], **params}
    return REGISTRY.invoke(
        op_id, params, ctx, actor="human", log_path=rt.log_path, project_root=rt.project_root
    )


def _save_content(ctx, v):
    rt = runtime_mod.current()
    document = json.loads(v["document_json"])
    expected = v["skill"].removeprefix("create-").replace("-", "_")
    if v["skill"] != "create-agent-content" and document.get("kind") != expected:
        raise ValueError("当前内容类型与此技能不匹配")
    known = {row["key"] for row in logic.list_skills(rt.project_root)}
    content.validate(rt.project_root, document, known)
    content.save(rt.project_root, document)
    return Result(True, f"已保存 {document['id']}", {"id": document["id"], "kind": document["kind"]})


def _export(ctx, v):
    rt = runtime_mod.current()
    report = export.export_skills(rt.project_root, overwrite=v["overwrite"])
    text = f"已导出 {len(report.written)} 个技能到 .claude/skills"
    if report.skipped:
        text += f"，跳过已存在的 {len(report.skipped)} 个"
    if report.invalid:
        text += f"，{len(report.invalid)} 个无法解析"
    return Result(
        True,
        text,
        {"written": report.written, "skipped": report.skipped, "invalid": report.invalid},
    )


_OPS = [
    Operation(
        id="skills.reload",
        label="重载技能",
        description="重新读取技能目录",
        run=_reload,
        undo=False,
        agent=False,
    ),
    Operation(
        id="skills.fill_chat",
        label="填入对话",
        description="取出技能说明，供填入对话框",
        params=(_SKILL,),
        run=_fill_chat,
        undo=False,
        agent=False,
    ),
    Operation(
        id="skills.run",
        label="运行技能",
        description="以技能说明开启一个新会话并发送问题",
        params=(_SKILL,),
        run=_run,
        undo=False,
        agent=False,
    ),
    Operation(
        id="skills.use_for_plan",
        label="用于规划",
        description="以技能说明生成计划，待人工批准",
        params=(_SKILL,),
        run=_use_for_plan,
        undo=False,
        agent=False,
    ),
    Operation(
        id="skills.act",
        label="直接动作",
        description="执行技能对应的直接动作，参数按该操作的定义填写",
        params=(_SKILL, Param("params_json", "str", "参数（JSON 对象）", default="{}")),
        run=_act,
        undo=False,
        agent=False,
    ),
    Operation(
        id="skills.export_claude",
        label="导出到 .claude/skills",
        description="把内置技能与项目技能复制到项目的 .claude/skills，供 Claude Code 加载",
        params=(Param("overwrite", "bool", "覆盖已有技能", default=False),),
        run=_export,
        undo=False,
        agent=False,
    ),
    Operation(
        id="skills.save_content",
        label="保存定义",
        description="保存对话中给出的角色、团队、指令集或工作流定义",
        params=(_SKILL, Param("document_json", "str", "定义（JSON）", required=True)),
        run=_save_content,
        undo=False,
        agent=False,
    ),
]

for _op in _OPS:
    REGISTRY.add(_op)
