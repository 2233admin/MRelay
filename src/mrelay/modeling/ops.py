# SPDX-License-Identifier: GPL-3.0-only
"""The production backend's modeling steps and mesh gate, for agents that connect over MCP."""

from __future__ import annotations

import json
from typing import Any

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result

GATE_FLAGS = ("require_connected", "require_rig", "require_weights", "require_materials", "require_uv")


def _tools():
    try:
        from ..infheart.native.mcp import studio_tools
    except ImportError as error:
        raise ValueError(f"制作后端不可用：{error}") from error
    return studio_tools


def _object(text: str) -> dict[str, Any]:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("params 必须是 JSON 对象")
    return value


def _list(ctx, v):
    from ..infheart.native.automation import modeling_plan

    catalog = modeling_plan.catalog()
    names = sorted(_tools().MODEL_STEPS)
    if v.get("tool"):
        names = [_tools().validate_model_step({"tool": v["tool"], "describe": True})[0]]
    steps = {n: catalog[n].replace("(ctx, obj,", "(ctx, target,").replace("(ctx, ", "(") for n in names}
    return Result(True, f"{len(steps)} 个建模步骤", {"steps": steps})


def _step(ctx, v):
    tools = _tools()
    name, params, _ = tools.validate_model_step({"tool": v["tool"], "params": _object(v["params"])})
    reply = tools.model_result(name, params, False)
    return Result(True, f"{name} 已完成", json.loads(reply.text))


def _gate(ctx, v):
    names = json.loads(v["names"])
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError("names 必须是非空的对象名 JSON 数组")
    absent = [n for n in names if n not in bpy.context.view_layer.objects]
    if absent:
        raise ValueError(f"当前视图层没有这些对象：{absent}")
    args = {key: v[key] for key in ("limit_exclusive", "closed", *GATE_FLAGS)}
    report = json.loads(_tools().pipeline_result({"names": names, **args}).text)
    return Result(True, "验收通过" if report["passed"] else "验收未通过", report)


def _select(ctx, v):
    names = json.loads(v["names"])
    layer = ctx.view_layer
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("names 必须是对象名 JSON 数组")
    absent = [n for n in names if n not in layer.objects]
    if absent:
        raise ValueError(f"当前视图层没有这些对象：{absent}")
    for obj in list(ctx.selected_objects):
        obj.select_set(False)
    for name in names:
        layer.objects[name].select_set(True)
    layer.objects.active = layer.objects[names[-1]] if names else None
    return Result(True, f"已选择 {len(names)} 个对象", {"selected": names, "active": (names or [""])[-1]})


REGISTRY.add(
    Operation(
        id="model.select",
        label="选择对象",
        description="Select exactly these objects; the last one becomes active. Tools without an object "
        "parameter work on this selection. For a BOOLEAN modifier give [cutter, target].",
        params=(Param("names", "str", '对象名，JSON 数组文本，如 ["Cutter", "Body"]', required=True),),
        run=_select,
    )
)
REGISTRY.add(
    Operation(
        id="model.list_steps",
        label="建模步骤清单",
        description="List modeling steps and their signatures. Call before model.step.",
        params=(Param("tool", "str", "只看这一个步骤"),),
        run=_list,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="model.step",
        label="执行建模步骤",
        description="Run one modeling step from model.list_steps. params is JSON object text with "
        "every argument, including target. Start measured shapes, lofts and paths with reference_blockout.",
        params=(
            Param("tool", "str", "步骤名", required=True),
            Param("params", "str", "参数，JSON 对象文本", default="{}"),
        ),
        run=_step,
    )
)
REGISTRY.add(
    Operation(
        id="model.gate",
        label="网格验收",
        description="Read-only quality check of named meshes: closed surface, topology, triangle budget, and "
        "optionally UVs, materials and rig. Read passed and routing.tasks, repair, then run it again.",
        params=(
            Param("names", "str", '对象名，JSON 数组文本，如 ["Body"]', required=True),
            Param("limit_exclusive", "int", "总三角面上限（不含）", default=12000, min=1, max=12000),
            Param("closed", "bool", "要求封闭", default=True),
            *(Param(flag, "bool", flag, default=False) for flag in GATE_FLAGS),
        ),
        run=_gate,
        undo=False,
        effect="readonly",
    )
)
