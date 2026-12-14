# SPDX-License-Identifier: GPL-3.0-only
"""Conversation operations for the panel and the Agent's read-only search."""

from __future__ import annotations

import json

from ..agent import runtime as runtime_mod
from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic

_live: dict[str, logic.Conversation] = {}
_CONV = Param("conversation_id", "str", "会话编号，留空为新会话", default="")


def _open(conversation_id: str) -> logic.Conversation:
    rt = runtime_mod.current()
    chat = _live.get(conversation_id)
    if chat is None:
        chat = logic.Conversation(rt, conversation_id)
        if conversation_id:
            _live[conversation_id] = chat
    return chat


def _new(ctx, v):
    rt = runtime_mod.current()
    record = logic.new_record()
    logic.save(rt.project_root, record)
    return Result(True, "已新建会话", {"conversation_id": record["id"]})


def _send(ctx, v):
    chat = _open(v["conversation_id"])
    answer = chat.ask(v["text"], v["context"])
    _live[answer["conversation_id"]] = chat
    return Result(True, "已回复", answer)


def _cancel(ctx, v):
    chat = _live.get(v["conversation_id"])
    if chat is None:
        return Result(False, "没有正在进行的提问")
    chat.stop()
    return Result(True, "已取消提问", {"conversation_id": v["conversation_id"]})


def _search(ctx, v):
    rows = logic.search(runtime_mod.current().project_root, v["query"])
    return Result(True, f"{len(rows)} 个会话", {"results": json.dumps(rows, ensure_ascii=False)})


def _resume(ctx, v):
    rt = runtime_mod.current()
    record = logic.load(rt.project_root, v["conversation_id"])
    return Result(
        True,
        f"已恢复会话 · {logic.title_of(record)}",
        {"conversation_id": record["id"], "count": len(record["turns"]), "title": logic.title_of(record)},
    )


def _draft(ctx, v):
    rt = runtime_mod.current()
    record = logic.load(rt.project_root, v["conversation_id"])
    text = logic.draft(record)
    if not text:
        raise ValueError("会话中还没有提问")
    logic.save(rt.project_root, dict(record, draft=text))
    return Result(True, "已整理需求", {"conversation_id": record["id"], "draft": text})


def _to_plan(ctx, v):
    rt = runtime_mod.current()
    record = logic.load(rt.project_root, v["conversation_id"])
    brief = v["brief"].strip() or record.get("draft") or logic.draft(record)
    if not brief:
        raise ValueError("请先提问或整理需求")
    return REGISTRY.invoke(
        "plan.generate",
        {"brief": brief, "context": logic.transcript(record)},
        ctx,
        actor="human",
        log_path=rt.log_path,
        project_root=rt.project_root,
    )


_OPS = [
    Operation(
        id="conversation.new",
        label="新建会话",
        description="新建一个空会话",
        run=_new,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.send",
        label="发送消息",
        description="向会话发送一条问题，等待本机模型回复",
        params=(
            _CONV,
            Param("text", "str", "问题", required=True),
            Param("context", "str", "附加资料", default=""),
        ),
        run=_send,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.cancel",
        label="取消提问",
        description="取消正在进行的提问",
        params=(_CONV,),
        run=_cancel,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.search",
        label="搜索会话",
        description="按关键词搜索会话标题与内容，只返回编号、标题与时间",
        params=(Param("query", "str", "关键词", default=""),),
        run=_search,
        undo=False,
    ),
    Operation(
        id="conversation.resume",
        label="恢复会话",
        description="打开一个已有会话",
        params=(Param("conversation_id", "str", "会话编号", required=True),),
        run=_resume,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.draft",
        label="整理需求",
        description="把会话中的提问整理为需求草稿，不调用模型",
        params=(Param("conversation_id", "str", "会话编号", required=True),),
        run=_draft,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.to_plan",
        label="转到规划",
        description="以会话与需求生成计划，待人工批准",
        params=(
            Param("conversation_id", "str", "会话编号", required=True),
            Param("brief", "str", "需求，留空使用草稿", default=""),
        ),
        run=_to_plan,
        undo=False,
        agent=False,
    ),
]

for _op in _OPS:
    REGISTRY.add(_op)
