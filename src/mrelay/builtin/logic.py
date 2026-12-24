# SPDX-License-Identifier: GPL-3.0-only
"""What an agent may reach among Blender's own tools and enabled add-ons, and how requests are ranked and checked."""

from __future__ import annotations

import json
import math
import re
from typing import Any

MAX_STEPS = 60
MAX_POINTS = 50_000

# Files, scripts, preferences and windows stay with the user or with MRelay's own confined tools.
BLOCKED_MODULES = frozenset(
    [
        "action_map",
        "bas",
        "console",
        "ed",
        "extensions",
        "file",
        "mrelay",
        "mrelay_studio",
        "preferences",
        "render",
        "screen",
        "script",
        "text",
        "wm",
        "workspace",
        "world_file",
        "asset",
        "bl_pkg",
        "info",
        "ui",
        "buttons",
        "outliner",
        "sound",
    ]
)
BLOCKED = frozenset(
    [
        "image.save",
        "image.save_as",
        "image.save_sequence",
        "image.save_all_modified",
        "image.external_edit",
        "image.open",
        "node.shader_script_update",
        "object.link_to_collection",
        "anim.driver_button_edit",
    ]
)
KINDS = ("op", "modifier", "asset", "mesh", "curve", "tube", "crease", "material")
FIELDS = {
    "op": {"op", "args", "on", "mode", "select", "name"},
    "modifier": {"modifier", "on", "set", "apply", "name"},
    "asset": {"asset", "on", "set", "apply", "name"},
    "mesh": {"mesh", "name", "at", "collection"},
    "curve": {"curve", "name", "at", "collection"},
    "tube": {"tube", "name", "at", "collection"},
    "crease": {"crease", "on", "select"},
    "material": {"material", "on", "set"},
}
SYNONYMS = {
    "倒角": "bevel", "布尔": "boolean", "阵列": "array", "镜像": "mirror", "细分": "subdivide subsurf",
    "展开": "unwrap", "展uv": "unwrap uv", "旋转体": "screw spin", "车削": "screw spin", "放样": "bridge skin",
    "挤出": "extrude", "内插": "inset", "平滑": "smooth", "着色": "shade", "重拓扑": "remesh quadriflow",
    "减面": "decimate", "散布": "scatter", "毛发": "hair", "布料": "cloth", "绑定": "rig armature",
    "桥接": "bridge", "填充": "fill", "焊接": "weld merge", "实体化": "solidify", "厚度": "solidify",
    "螺旋": "screw spiral", "管": "tube pipe", "切割": "bisect knife", "包裹": "shrinkwrap",
    "lathe": "screw spin", "revolve": "screw spin", "loft": "bridge skin", "thickness": "solidify",
}  # fmt: skip


def allowed(ident: str) -> bool:
    module = ident.partition(".")[0]
    return module not in BLOCKED_MODULES and ident not in BLOCKED


def words(query: str) -> list[str]:
    text = query.casefold()
    for key, more in SYNONYMS.items():
        if key in text:
            text += " " + more
    return re.findall(r"[a-z0-9]+", text)


def score(terms: list[str], ident: str, label: str, description: str) -> float:
    """Whole words in the name count most, then parts of the name, then the description."""
    name = set(re.findall(r"[a-z0-9]+", f"{ident} {label}".casefold()))
    prose = set(re.findall(r"[a-z0-9]+", description.casefold()))
    total = 0.0
    for term in terms:
        total += (
            4 if term in name else 2 if any(n.startswith(term) for n in name) else 1 if term in prose else 0
        )
    return total / (1 + len(name) / 12)


def parse_steps(text: str) -> list[tuple[str, dict[str, Any]]]:
    steps = json.loads(text)
    if isinstance(steps, dict):
        steps = [steps]
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"steps 需要 1 到 {MAX_STEPS} 步")
    out = []
    for index, step in enumerate(steps):
        kinds = [k for k in KINDS if isinstance(step, dict) and k in step]
        if len(kinds) != 1:
            raise ValueError(f"第 {index} 步必须且只能包含其中一项：{', '.join(KINDS)}")
        unknown = set(step) - FIELDS[kinds[0]]
        if unknown:
            raise ValueError(
                f"第 {index} 步不支持这些字段：{sorted(unknown)}，可用：{sorted(FIELDS[kinds[0]])}"
            )
        if kinds[0] == "op" and not allowed(step["op"]):
            raise ValueError(f"第 {index} 步：{step['op']} 不对 Agent 开放")
        out.append((kinds[0], step))
    return out


def points(raw: Any, where: str, size: int = 3) -> list[tuple[float, ...]]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_POINTS:
        raise ValueError(f"{where} 需要 1 到 {MAX_POINTS} 个点")
    for point in raw:
        if not isinstance(point, list) or len(point) != size:
            raise ValueError(f"{where} 的每个点需要 {size} 个数")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in point):
            raise ValueError(f"{where} 只能包含有限数值")
    return [tuple(p) for p in raw]


def indices(raw: Any, where: str, count: int, sizes: range) -> list[tuple[int, ...]]:
    if not isinstance(raw, list) or len(raw) > MAX_POINTS:
        raise ValueError(f"{where} 必须是列表")
    for item in raw:
        if not isinstance(item, list) or len(item) not in sizes or len(set(item)) != len(item):
            raise ValueError(f"{where} 的每一项顶点数不对或有重复")
        if any(type(i) is not int or not 0 <= i < count for i in item):
            raise ValueError(f"{where} 引用了不存在的顶点")
    return [tuple(i) for i in raw]
