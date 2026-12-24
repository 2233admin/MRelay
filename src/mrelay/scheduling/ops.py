# SPDX-License-Identifier: GPL-3.0-only
"""Scheduling operations. A run drafts the plan for review; approval stays with a person."""

from __future__ import annotations

import time

from ..agent import ops as plan_ops
from ..agent import runtime as runtime_mod
from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic

_SCHEDULE = Param("schedule", "str", "定时规划编号", required=True)


_listeners: list = []


def on_change(callback) -> None:
    if callback not in _listeners:
        _listeners.append(callback)


def off_change(callback) -> None:
    if callback in _listeners:
        _listeners.remove(callback)


def _changed() -> None:
    for callback in list(_listeners):
        callback()


def _add(ctx, v):
    rt = runtime_mod.current()
    rule = logic.rule_from(v["kind"], v["at"], v["minutes"], v["date"], v["day"], time.time())
    ident = logic.add(rt.project_root, v["brief"], rule, v["zone"])
    _changed()
    return Result(True, "已添加定时规划", {"id": ident})


def _toggle(ctx, v):
    rt = runtime_mod.current()
    enabled = logic.toggle(rt.project_root)
    _changed()
    return Result(True, "已启用调度" if enabled else "已暂停调度", {"enabled": enabled})


def _remove(ctx, v):
    rt = runtime_mod.current()
    logic.remove(rt.project_root, v["schedule"])
    _changed()
    return Result(True, "已移除")


def _run_now(ctx, v):
    rt = runtime_mod.current()
    brief = logic.brief_of(rt.project_root, v["schedule"])
    logic.claim(rt.project_root, v["schedule"], time.time())
    result = plan_ops.draft_plan(ctx, rt, brief)
    logic.record(rt.project_root, v["schedule"], result.ok)
    _changed()
    return result


_OPS = [
    Operation(
        id="scheduling.add",
        label="添加定时规划",
        description="添加定时规划：到点时由本机模型起草计划，待人工批准",
        params=(
            Param("brief", "str", "需求", required=True),
            Param("kind", "enum", "类型", default="daily", choices=logic.KINDS),
            Param("at", "str", "时间 HH:MM（once 时为当天时间）", default="09:00"),
            Param("minutes", "int", "间隔分钟（interval）", default=60, min=1, max=10080),
            Param("date", "str", "日期 YYYY-MM-DD（once）", default=""),
            Param("day", "int", "星期 0 到 6，0 为周一（weekly）", default=0, min=0, max=6),
            Param("zone", "str", "时区 IANA 名称，留空取本机时区；创建后固定", default=""),
        ),
        run=_add,
        undo=False,
        agent=False,
    ),
    Operation(
        id="scheduling.toggle",
        label="启用或暂停调度",
        description="切换整个定时调度的启用状态",
        run=_toggle,
        undo=False,
        agent=False,
    ),
    Operation(
        id="scheduling.run_now",
        label="立即运行",
        description="立即为该定时规划起草计划，待人工批准",
        params=(_SCHEDULE,),
        run=_run_now,
        undo=False,
        agent=False,
    ),
    Operation(
        id="scheduling.remove",
        label="移除定时规划",
        description="移除一条定时规划",
        params=(_SCHEDULE,),
        run=_remove,
        undo=False,
        agent=False,
    ),
]

for _op in _OPS:
    REGISTRY.add(_op)
