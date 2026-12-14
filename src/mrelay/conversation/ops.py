# SPDX-License-Identifier: GPL-3.0-only
"""Conversation operations for the panel. Each operation works on the current session."""

from __future__ import annotations

import json

from ..agent import ops as agent_ops
from ..agent import runtime as runtime_mod
from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic

_live: dict[str, logic.Conversation] = {}


def _open(rt, ident: str) -> logic.Conversation:
    chat = _live.get(ident)
    if chat is None:
        chat = logic.Conversation(rt, ident)
        _live[ident] = chat
    return chat


def _new(ctx, v):
    rt = runtime_mod.current()
    record = logic.new_record()
    logic.save(rt.project_root, record)
    logic.set_current(rt.project_root, record["id"])
    return Result(True, "已新建会话", {"session": record["id"]})


def _send(ctx, v):
    rt = runtime_mod.current()
    ident = logic.current_id(rt.project_root) or _new(ctx, v).outputs["session"]
    parts = [v["reference"]] if v["reference"] else []
    if v["scene_info"]:
        scene = REGISTRY.invoke(
            "scene.list", {}, ctx, actor="human", log_path=rt.log_path, project_root=rt.project_root
        )
        if scene.ok:
            parts.append(json.dumps(scene.outputs, ensure_ascii=False))
    answer = _open(rt, ident).ask(v["text"], "\n".join(parts))
    logic.set_current(rt.project_root, answer["conversation_id"])
    return Result(True, "已回复", {"session": answer["conversation_id"], "reply": answer["answer"]})


def _cancel(ctx, v):
    rt = runtime_mod.current()
    ident = logic.current_id(rt.project_root)
    chat = _live.get(ident)
    if chat is None:
        return Result(False, "没有正在进行的提问")
    chat.stop()
    return Result(True, "已取消提问", {"draft": logic.draft(logic.load(rt.project_root, ident))})


def _search(ctx, v):
    rows = logic.search(runtime_mod.current().project_root, v["keyword"])
    return Result(
        True, f"{len(rows)} 个会话", {"count": len(rows), "results": json.dumps(rows, ensure_ascii=False)}
    )


def _resume(ctx, v):
    rt = runtime_mod.current()
    record = logic.load(rt.project_root, v["session"])
    logic.set_current(rt.project_root, record["id"])
    return Result(True, f"已恢复会话 · {logic.title_of(record)}", {"session": record["id"]})


def _current_record(rt):
    ident = logic.current_id(rt.project_root)
    if not ident:
        raise ValueError("请先提问或新建会话")
    return logic.load(rt.project_root, ident)


def _draft(ctx, v):
    rt = runtime_mod.current()
    record = _current_record(rt)
    text = logic.draft(record)
    if not text:
        raise ValueError("会话中还没有提问")
    logic.save(rt.project_root, dict(record, draft=text))
    return Result(True, "已整理需求", {"draft": text})


def _to_plan(ctx, v):
    rt = runtime_mod.current()
    record = _current_record(rt)
    brief = record.get("draft") or logic.draft(record)
    if not brief:
        raise ValueError("请先提问或整理需求")
    result = agent_ops.draft_plan(ctx, rt, brief, logic.transcript(record))
    return Result(result.ok, result.message, {**result.outputs, "draft": brief})


_OPS = [
    Operation(
        id="conversation.new",
        label="新建会话",
        description="新建一个空会话并设为当前",
        run=_new,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.send",
        label="发送消息",
        description="向当前会话发送一条问题，等待本机模型回复",
        params=(
            Param("text", "str", "问题", required=True),
            Param("scene_info", "bool", "附带场景信息", default=False),
            Param("reference", "str", "附加资料", default=""),
        ),
        run=_send,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.cancel",
        label="取消提问",
        description="取消正在进行的提问，并返回当前需求草稿",
        run=_cancel,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.search",
        label="搜索会话",
        description="按关键词搜索会话标题与内容，只返回编号、标题与时间",
        params=(Param("keyword", "str", "关键词", required=True),),
        run=_search,
        undo=False,
    ),
    Operation(
        id="conversation.resume",
        label="恢复会话",
        description="打开一个已有会话并设为当前",
        params=(Param("session", "str", "会话编号", required=True),),
        run=_resume,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.draft",
        label="整理需求",
        description="把当前会话的提问整理为需求草稿，不调用模型",
        run=_draft,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.to_plan",
        label="转到规划",
        description="以当前会话与需求生成计划，待人工批准",
        run=_to_plan,
        undo=False,
        agent=False,
    ),
]

for _op in _OPS:
    REGISTRY.add(_op)
