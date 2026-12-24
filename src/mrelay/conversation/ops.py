# SPDX-License-Identifier: GPL-3.0-only
"""Conversation operations for the panel. Each operation works on the current session."""

from __future__ import annotations

import json

from ..agent import ops as agent_ops
from ..agent import runtime as runtime_mod
from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic

_live: dict[str, logic.Conversation] = {}
_STYLE = "默认"


def _open(rt, ident: str) -> logic.Conversation:
    chat = _live.get(ident)
    if chat is None:
        chat = logic.Conversation(rt, ident)
        _live[ident] = chat
    return chat


def progress(ident: str) -> dict:
    """What the panel shows while a turn runs: busy flag, partial reply, last error."""
    chat = _live.get(ident)
    if chat is None:
        return {"busy": False, "partial": "", "error": ""}
    return {"busy": chat.busy, "partial": chat.partial, "error": chat.error}


def any_busy() -> bool:
    return any(chat.busy for chat in _live.values())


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
    chat = _open(rt, ident)
    attached = chat.record.get("attachments", [])
    if attached:
        parts.append(logic.attachment_context(rt.project_root, attached))
    state = chat.send(v["text"], "\n".join(parts))
    if attached:
        chat.update(attachments=[])
    if state == "queued":
        waiting = len(chat.record["pending"])
        return Result(True, f"已排队，第 {waiting} 条", {"session": ident, "queued": waiting})
    return Result(True, "已开始回复", {"session": ident})


def _attach(ctx, v):
    rt = runtime_mod.current()
    chat = _current_chat(rt)
    attached = list(chat.record.get("attachments", []))
    if len(attached) >= logic.MAX_ATTACHMENTS:
        raise ValueError(f"附件最多 {logic.MAX_ATTACHMENTS} 个")
    item = logic.attach(rt.project_root, chat.record["id"], v["source"])
    chat.update(attachments=[*attached, item])
    return Result(True, f"已添加附件：{item['name']}", {"attachment": item["id"]})


def _detach(ctx, v):
    rt = runtime_mod.current()
    chat = _current_chat(rt)
    attached = list(chat.record.get("attachments", []))
    match = [item for item in attached if item["id"] == v["attachment"]]
    if not match:
        raise ValueError("没有这个附件")
    chat.update(attachments=[item for item in attached if item["id"] != v["attachment"]])
    copy = rt.project_root / match[0]["path"]
    copy.unlink(missing_ok=True)
    return Result(True, f"已移除附件：{match[0]['name']}", {"attachment": v["attachment"]})


def _cancel(ctx, v):
    rt = runtime_mod.current()
    ident = logic.current_id(rt.project_root)
    chat = _live.get(ident)
    if chat is None or not chat.busy:
        return Result(False, "没有正在进行的提问")
    chat.stop()
    return Result(True, "已取消提问", {"draft": logic.draft(logic.load(rt.project_root, ident))})


def _withdraw(ctx, v):
    rt = runtime_mod.current()
    ident = logic.current_id(rt.project_root)
    if not ident:
        raise ValueError("请先提问或新建会话")
    item = _open(rt, ident).withdraw()
    return Result(True, "已撤回排队消息", {"session": ident, "text": item["text"]})


def _search(ctx, v):
    rows = logic.search(runtime_mod.current().project_root, v["keyword"], include_archived=v["archived"])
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


def _turn_chat(index: int):
    """The current conversation object and a turn index that must exist."""
    rt = runtime_mod.current()
    ident = logic.current_id(rt.project_root)
    if not ident:
        raise ValueError("请先提问或新建会话")
    chat = _open(rt, ident)
    if not 0 <= index < len(chat.record["turns"]):
        raise ValueError("没有这条消息")
    return chat


def _regenerate(ctx, v):
    chat = _turn_chat(v["index"])
    chat.rewind(v["index"])
    return Result(True, "已重新生成", {"session": chat.record["id"]})


def _edit_resend(ctx, v):
    if not v["text"].strip():
        raise ValueError("修改后的问题不能为空")
    chat = _turn_chat(v["index"])
    chat.rewind(v["index"], question=v["text"].strip())
    return Result(True, "已发送修改后的问题", {"session": chat.record["id"]})


def _delete_turn(ctx, v):
    chat = _turn_chat(v["index"])
    chat.drop(v["index"])
    return Result(True, "已删除这条消息", {"session": chat.record["id"]})


def _rename(ctx, v):
    rt = runtime_mod.current()
    title = v["title"].strip()[: logic.MAX_TITLE]
    if not title:
        raise ValueError("标题不能为空")
    _current_chat(rt).update(title=title)
    return Result(True, f"已重命名：{title}")


def _current_chat(rt):
    ident = logic.current_id(rt.project_root)
    if not ident:
        raise ValueError("请先提问或新建会话")
    return _open(rt, ident)


def _pin(ctx, v):
    _current_chat(runtime_mod.current()).update(pinned=v["pinned"])
    return Result(True, "已置顶" if v["pinned"] else "已取消置顶")


def _archive(ctx, v):
    _current_chat(runtime_mod.current()).update(archived=v["archived"])
    return Result(True, "已归档" if v["archived"] else "已取消归档")


def _delete(ctx, v):
    if not v["confirm"]:
        raise ValueError("未确认删除")
    rt = runtime_mod.current()
    ident = logic.current_id(rt.project_root)
    if not ident:
        raise ValueError("请先提问或新建会话")
    chat = _live.get(ident)
    if chat is not None and chat.busy:
        raise ValueError("正在回复，请先取消提问")
    turns = logic.delete(rt.project_root, ident)
    _live.pop(ident, None)
    logic.set_current(rt.project_root, "")
    return Result(True, f"已删除会话，共 {turns} 轮", {"session": ""})


def _set_reply(ctx, v):
    style = "" if v["style"] == _STYLE else v["style"]
    language = "" if v["language"] == _STYLE else v["language"]
    custom = v["custom"].strip()
    if len(custom) > logic.MAX_CUSTOM:
        raise ValueError(f"自定义指令最多 {logic.MAX_CUSTOM} 字")
    _current_chat(runtime_mod.current()).update(style=style, language=language, custom=custom)
    return Result(True, "已保存回复设置")


def _save_input(ctx, v):
    if len(v["text"]) > logic.MAX_QUESTION:
        raise ValueError(f"草稿最多 {logic.MAX_QUESTION} 字")
    _current_chat(runtime_mod.current()).update(input=v["text"])
    return Result(True, "已保存草稿")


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


_TURN = Param("index", "int", "消息序号（从 0 开始）", required=True, min=0)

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
        description="向当前会话发送一条问题；回复中则排队，回复在面板中逐步显示",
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
        id="conversation.attach",
        label="添加附件",
        description="把一个文件复制进项目的会话附件目录，下一条提问时附上（文本内容会被读取）",
        params=(Param("source", "path", "附件文件", required=True),),
        run=_attach,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.detach",
        label="移除附件",
        description="移除一个待发附件并删除其副本",
        params=(Param("attachment", "str", "附件编号", required=True),),
        run=_detach,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.withdraw",
        label="撤回排队消息",
        description="撤回最后一条尚未开始回复的排队消息",
        run=_withdraw,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.regenerate",
        label="重新生成",
        description="删除该条回复及之后的内容，并重新提问",
        params=(_TURN,),
        run=_regenerate,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.edit_resend",
        label="编辑并重发",
        description="把该条提问改为新内容，删除之后的回复并重新发送",
        params=(_TURN, Param("text", "str", "修改后的问题", required=True)),
        run=_edit_resend,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.delete_turn",
        label="删除消息",
        description="删除一轮提问与回复；之后的上下文按剩余消息重建",
        params=(_TURN,),
        run=_delete_turn,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.search",
        label="搜索会话",
        description="按关键词搜索会话标题与内容，只返回编号、标题与时间",
        params=(
            Param("keyword", "str", "关键词", required=True),
            Param("archived", "bool", "包含已归档", default=False),
        ),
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
        id="conversation.rename",
        label="重命名会话",
        description="修改当前会话的标题",
        params=(Param("title", "str", "标题", required=True),),
        run=_rename,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.pin",
        label="置顶会话",
        description="置顶或取消置顶当前会话",
        params=(Param("pinned", "bool", "置顶", required=True),),
        run=_pin,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.archive",
        label="归档会话",
        description="归档或取消归档当前会话；归档后默认不出现在搜索结果中",
        params=(Param("archived", "bool", "归档", required=True),),
        run=_archive,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.delete",
        label="删除会话",
        description="删除当前会话文件及其全部消息（不可撤销）",
        params=(Param("confirm", "bool", "确认删除", required=True),),
        run=_delete,
        undo=False,
        agent=False,
        effect="destructive",
    ),
    Operation(
        id="conversation.set_reply",
        label="回复设置",
        description="设置当前会话的详细度、回复语言与自定义指令",
        params=(
            Param("style", "enum", "详细度", choices=("默认", "简洁", "详细"), default="默认"),
            Param("language", "enum", "回复语言", choices=("默认", "中文", "English"), default="默认"),
            Param("custom", "str", "自定义指令", default=""),
        ),
        run=_set_reply,
        undo=False,
        agent=False,
    ),
    Operation(
        id="conversation.save_input",
        label="保存草稿",
        description="保存当前会话输入框中的草稿文字",
        params=(Param("text", "str", "草稿", default=""),),
        run=_save_input,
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
