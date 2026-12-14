# SPDX-License-Identifier: GPL-3.0-only
"""Scheduling operations. A run proposes the stored plan; approval stays with a person."""

from __future__ import annotations

import time

from ..agent import runtime as runtime_mod
from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic

_ID = Param("schedule_id", "str", "定时规划编号", required=True)


def _add(ctx, v):
    rt = runtime_mod.current()
    ident = logic.add(rt.project_root, v["rule_json"], v["brief"], v["steps_json"])
    return Result(True, "已添加定时规划", {"schedule_id": ident})


def _toggle(ctx, v):
    rt = runtime_mod.current()
    enabled = logic.toggle(rt.project_root, v["schedule_id"])
    return Result(
        True, "已启用" if enabled else "已暂停", {"schedule_id": v["schedule_id"], "enabled": enabled}
    )


def _remove(ctx, v):
    rt = runtime_mod.current()
    logic.remove(rt.project_root, v["schedule_id"])
    return Result(True, "已移除", {"schedule_id": v["schedule_id"]})


def _run_now(ctx, v):
    rt = runtime_mod.current()
    brief, steps_json = logic.steps_of(rt.project_root, v["schedule_id"])
    result = REGISTRY.invoke(
        "plan.propose",
        {"title": brief or "定时规划", "steps_json": steps_json},
        ctx,
        actor="schedule",
        log_path=rt.log_path,
        project_root=rt.project_root,
    )
    if result.ok:
        logic.mark_fired(rt.project_root, v["schedule_id"], time.time())
    return result


_OPS = [
    Operation(
        id="scheduling.add",
        label="添加定时规划",
        description="添加一条定时规划：rule_json 为调度规则，steps_json 为计划步骤",
        params=(
            Param("rule_json", "str", "调度规则（JSON）", required=True),
            Param("brief", "str", "说明", default=""),
            Param("steps_json", "str", "步骤（JSON 数组）", required=True),
        ),
        run=_add,
        undo=False,
        agent=False,
    ),
    Operation(
        id="scheduling.toggle",
        label="启用或暂停调度",
        description="切换定时规划的启用状态",
        params=(_ID,),
        run=_toggle,
        undo=False,
        agent=False,
    ),
    Operation(
        id="scheduling.run_now",
        label="立即运行",
        description="立即为该定时规划提交计划，待人工批准",
        params=(_ID,),
        run=_run_now,
        undo=False,
        agent=False,
    ),
    Operation(
        id="scheduling.remove",
        label="移除定时规划",
        description="移除一条定时规划",
        params=(_ID,),
        run=_remove,
        undo=False,
        agent=False,
    ),
]

for _op in _OPS:
    REGISTRY.add(_op)
