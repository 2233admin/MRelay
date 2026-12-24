# SPDX-License-Identifier: GPL-3.0-only
"""Blender timer for scheduled drafts. It sleeps until the next due time; it drafts one plan per due task.

Occurrences that passed while Blender was closed are skipped and recorded as missed when the project opens."""

from __future__ import annotations

import time

import bpy

from ..agent import acp_profiles
from ..agent import logic as agent_logic
from ..agent import runtime as runtime_mod
from ..automation import actions
from ..blender import prefs
from ..core import audit
from ..core.ops import REGISTRY
from ..notify import logic as notify_logic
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
    logic.claim(root, ident, time.time())
    _planning = True
    try:
        result = REGISTRY.invoke(
            "plan.draft",
            {"brief": logic.brief_of(root, ident), "team": False, "demo": False},
            bpy.context,
            actor="schedule",
            log_path=rt.log_path,
            project_root=root,
        )
    finally:
        _planning = False
    logic.record(root, ident, result.ok)
    return logic.next_delay(root)


def reconcile_on_open() -> list[dict]:
    """Skip occurrences that passed while Blender was closed; they are recorded, never drafted.

    Then the automatic actions whose switches are on record their local notices."""
    try:
        rt = runtime_mod.current()
    except RuntimeError:
        return []
    root = rt.project_root
    missed = logic.skip_missed(root, time.time())
    enabled = {action.key: prefs.automation_enabled(action.key) for action in actions.ACTIONS}
    acp_rows = None
    if enabled["auto_acp_check"]:
        acp_rows = [acp_profiles.status(p, rt.processes.programs) for p in acp_profiles.PRESETS]
    for fields in actions.notices_on_open(enabled, missed, acp_rows):
        notify_logic.append(notify_logic.log_path(root), notify_logic.validate(**fields))
    return missed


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
    reconcile_on_open()
    arm()


def register() -> None:
    sched_ops.on_change(arm)
    if _on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load)
    reconcile_on_open()
    arm()


def unregister() -> None:
    sched_ops.off_change(arm)
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
