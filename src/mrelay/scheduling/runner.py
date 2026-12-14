# SPDX-License-Identifier: GPL-3.0-only
"""Blender timer for scheduled drafts. It sleeps until the next due time; it drafts one plan per due task."""

from __future__ import annotations

import time

import bpy

from ..agent import logic as agent_logic
from ..agent import runtime as runtime_mod
from ..core import audit
from ..core.ops import REGISTRY
from . import logic
from . import ops as sched_ops

RETRY_SECONDS = 5.0
_planning = False


def _pending_approval(rt) -> bool:
    plans = agent_logic.derive(audit.read(rt.log_path))
    return any(plan.status == "proposed" for plan in plans.values())


def _tick() -> float | None:
    global _planning
    try:
        rt = runtime_mod.current()
    except RuntimeError:
        return None
    root = rt.project_root
    due = logic.due_now(root, time.time())
    if not due:
        return logic.next_delay(root)
    if bpy.context.mode != "OBJECT" or _planning or _pending_approval(rt):
        return RETRY_SECONDS
    ident = due[0]
    _planning = True
    try:
        REGISTRY.invoke(
            "plan.draft",
            {"brief": logic.brief_of(root, ident), "team": False, "demo": False},
            bpy.context,
            actor="schedule",
            log_path=rt.log_path,
            project_root=root,
        )
    finally:
        _planning = False
    logic.mark_fired(root, ident, time.time())
    return logic.next_delay(root)


def arm() -> None:
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    try:
        root = runtime_mod.current().project_root
    except RuntimeError:
        return
    delay = logic.next_delay(root)
    if delay is not None:
        bpy.app.timers.register(_tick, first_interval=delay, persistent=True)


def _on_load(_dummy) -> None:
    arm()


def register() -> None:
    sched_ops.on_change(arm)
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    arm()


def unregister() -> None:
    sched_ops.off_change(arm)
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
