# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS, src/studio/agent/queued_messages.py.
# MRelay 2026-12-14: keep queue validation and steer semantics. ACP supports text
# with a snapshot of the optional reference, without deferred media attachments.
"""Persistent follow-up messages for a single project conversation."""

from uuid import uuid4


def queued_message_has_content(entry: dict) -> bool:
    """An attachment-only entry is a complete user message, including on reload."""
    if not isinstance(entry, dict):
        return False
    if str(entry.get("text", "")).strip():
        return True
    message = entry.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("blocks"), list):
        return False
    return any(
        isinstance(block, dict)
        and (
            (block.get("kind") in {"image", "file"} and isinstance(block.get("path"), str) and block["path"])
            or (block.get("kind") == "text" and str(block.get("text", "")).strip())
        )
        for block in message["blocks"]
    )


def is_pending_steer(entry: dict) -> bool:
    """A user message the running turn takes at its next tool boundary."""
    return (
        entry.get("mode") == "steer" and not entry.get("card_action_id") and queued_message_has_content(entry)
    )


def enqueue(record, text, context=""):
    waiting = list(record.get("pending", []))
    if len(waiting) >= 32:
        raise ValueError("待发消息已达 32 条，请先处理")
    item = dict(id=uuid4().hex, mode="steer", text=text.strip(), context=context)
    validate(item)
    return dict(record, pending=[*waiting, item])


def validate(item):
    if (
        not isinstance(item, dict)
        or not isinstance(item.get("text"), str)
        or not item["text"].strip()
        or len(item["text"]) > 8192
        or not isinstance(item.get("context"), str)
        or len(item["context"]) > 8192
        or not isinstance(item.get("id"), str)
        or len(item["id"]) != 32
        or not is_pending_steer(item)
    ):
        raise ValueError("待发消息无效")
    return item


def consume(record, item_id):
    waiting = list(record.get("pending", []))
    if not waiting or validate(waiting[0])["id"] != item_id:
        raise ValueError("待发消息已变更，请重新打开会话")
    return dict(record, pending=waiting[1:])
