# SPDX-License-Identifier: GPL-3.0-only
"""The production backend's modeling steps and mesh gate, for agents that connect over MCP."""

from __future__ import annotations

import base64
import json
import math
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import bpy
import numpy as np

from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from ..vision import photo

GATE_FLAGS = ("require_connected", "require_rig", "require_weights", "require_materials", "require_uv")
GAP = 8  # pixels between the pictures of a sheet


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


def _pixels(data: bytes):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "part.png"
        path.write_bytes(data)
        return photo.load(path)[..., :3]


def _sheet(images) -> dict[str, Any]:
    """The pictures of one step on one sheet in the project, read row by row in the order of image_order."""
    from ..blender.prefs import project_root

    parts = [_pixels(base64.b64decode(image.data)) for image in images]
    tall, wide = (max(p.shape[k] for p in parts) for k in (0, 1))
    columns = min(range(1, len(parts) + 1), key=lambda n: max(n * wide, math.ceil(len(parts) / n) * tall))
    rows = math.ceil(len(parts) / columns)
    sheet = np.ones((rows * (tall + GAP) - GAP, columns * (wide + GAP) - GAP, 3), np.float32)
    for n, part in enumerate(parts):
        y, x = n // columns * (tall + GAP), n % columns * (wide + GAP)
        sheet[y : y + part.shape[0], x : x + part.shape[1]] = part
    name = f".mrelay/renders/model-{uuid4().hex[:8]}.png"
    target = project_path(name, project_root())
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(photo.encode_png(sheet, color=True))
    return {"picture": name, "picture_columns": columns}


def _refused(name: str, params: dict[str, Any], report: dict[str, Any]) -> str:
    """Why an edit was undone, or nothing. reference_* steps keep what they built or only preview a fit."""
    if report.get("passed", True) or (name.startswith("reference_") and not params.get("apply")):
        return ""
    if name == "reference_curve_fit":
        return f"会翻转 {report['flipped_triangles']} 个三角面，新增 {report['new_intersections']} 处自交"
    return next((f"{i['object']}：{i['fix']}" for i in report["issues"] if i["blocking"]), "几何检查未通过")


def _step(ctx, v):
    tools = _tools()
    name, params, _ = tools.validate_model_step({"tool": v["tool"], "params": _object(v["params"])})
    reply = tools.model_result(name, params, False)
    report = json.loads(reply.text)
    reason = _refused(name, params, report)
    if reason:
        return Result(False, f"{name} 没有生效，模型保持原样。{reason}", report)
    if reply.images:
        report |= _sheet(reply.images)
    return Result(True, f"{name} 已完成", report)


def _gate(ctx, v):
    names = json.loads(v["names"])
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError("names 必须是非空的对象名 JSON 数组")
    absent = [n for n in names if n not in bpy.context.view_layer.objects]
    if absent:
        raise ValueError(f"当前视图层没有这些对象：{absent}")
    args = {key: v[key] for key in ("limit_exclusive", "closed", *GATE_FLAGS)}
    report = json.loads(_tools().pipeline_result({"names": names, **args}).text)
    if report["passed"]:
        part = "。面太多，贴得太近会闪的地方只查了一部分" if report["surface_scan"] == "incomplete" else ""
        return Result(True, f"验收通过{part}", report)
    first = report["routing"]["tasks"][0]
    count = len(report["routing"]["tasks"])
    return Result(True, f"验收未通过，{count} 项要修。{first['object']}：{first['fix']}", report)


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
        "every argument, including target. Start measured shapes, lofts and paths with reference_blockout. "
        "reference_crop and reference_review return a picture.",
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
            Param("limit_exclusive", "int", "总三角面上限（不含）", default=12000, min=1, max=2_000_000),
            Param("closed", "bool", "要求封闭", default=True),
            *(Param(flag, "bool", flag, default=False) for flag in GATE_FLAGS),
        ),
        run=_gate,
        undo=False,
        effect="readonly",
    )
)
