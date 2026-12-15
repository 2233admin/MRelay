# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/theme_collections/plan.py (plan validation, routes, dependencies) and
# the recipe geometry in src/studio/theme_collections/blender_scene.py. Objects are built in library_ops.py.
"""Theme collection production plans and parametric module geometry. Pure Python."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

RECIPES = ("box", "cylinder", "fence", "workbench", "mechanical_arm")
ROUTES = ("reuse", "parametric", "generate", "manual")
KINDS = ("image", "model", "video", "material")
_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")
Mesh = tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("标识只能用 1–64 个字母、数字、下划线或连字符")
    return value


def _vector(value: Any, *, positive: bool = False) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("坐标须为三个数")
    if any(type(v) not in (float, int) or not math.isfinite(v) or abs(v) > 10000 for v in value):
        raise ValueError("坐标须为有限数，且在 10000 米以内")
    if positive and any(v <= 0 for v in value):
        raise ValueError("尺寸须为正数")
    return tuple(float(v) for v in value)


def parse_slot(raw: dict[str, Any]) -> dict[str, Any]:
    allowed = {"id", "name", "kind", "route", "prompt", "asset_id", "recipe", "size", "dependencies", "notes"}
    if not isinstance(raw, dict) or set(raw) - allowed or not {"id", "name"} <= set(raw):
        raise ValueError("计划条目字段无效，需要 id 与 name")
    slot = {
        "id": _identifier(raw["id"]),
        "name": str(raw["name"]).strip()[:160],
        "kind": raw.get("kind", "model"),
        "route": raw.get("route", "generate"),
        "prompt": str(raw.get("prompt", ""))[:12000],
        "asset_id": str(raw.get("asset_id", "")),
        "recipe": raw.get("recipe", "box"),
        "size": list(_vector(raw.get("size", [1, 1, 1]), positive=True)),
        "dependencies": [_identifier(d) for d in raw.get("dependencies", [])],
        "notes": str(raw.get("notes", ""))[:4000],
    }
    if not slot["name"]:
        raise ValueError("计划条目需要名称")
    if slot["kind"] not in KINDS or slot["route"] not in ROUTES or slot["recipe"] not in RECIPES:
        raise ValueError("未知的资产类型、生产路线或模块配方")
    if slot["route"] == "reuse" and not slot["asset_id"]:
        raise ValueError("复用路线需要已有资产编号")
    if slot["route"] == "generate" and not slot["prompt"].strip():
        raise ValueError("生成路线需要生产说明")
    if slot["route"] == "parametric" and slot["kind"] not in ("model", "material"):
        raise ValueError("参数化路线只支持模型与材质")
    if slot["route"] == "generate" and slot["kind"] == "material":
        raise ValueError("PBR 材质须用参数化或手动路线")
    return slot


def parse_plan(raw: dict[str, Any]) -> dict[str, Any]:
    """A validated plan: slots with routes and dependencies, no cycles, no unknown references."""
    if not isinstance(raw, dict) or set(raw) != {"style", "slots"}:
        raise ValueError("计划需要 style 与 slots 两项")
    if not isinstance(raw["style"], str) or not raw["style"].strip() or len(raw["style"]) > 12000:
        raise ValueError("计划需要风格说明")
    if not isinstance(raw["slots"], list) or not 1 <= len(raw["slots"]) <= 64:
        raise ValueError("每批计划 1–64 个资产")
    slots = [parse_slot(item) for item in raw["slots"]]
    by_id = {slot["id"]: slot for slot in slots}
    if len(by_id) != len(slots):
        raise ValueError("计划中有重复的资产编号")
    _check_dependencies(by_id)
    return {"style": raw["style"], "slots": slots}


def _check_dependencies(by_id: dict[str, dict[str, Any]]) -> None:
    done: set[str] = set()
    active: set[str] = set()

    def visit(key: str) -> None:
        if key not in by_id:
            raise ValueError("依赖了不存在的资产")
        if key in active:
            raise ValueError("资产依赖存在循环")
        if key in done:
            return
        active.add(key)
        for dep in by_id[key]["dependencies"]:
            visit(dep)
        active.remove(key)
        done.add(key)

    for key in by_id:
        visit(key)


def digest(plan: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _box(origin: tuple[float, float, float], size: tuple[float, float, float]) -> Mesh:
    """A box standing with its bottom on ``origin``'s z and centred on its x and y."""
    x, y, z = (v / 2 for v in size)
    cx, cy, cz = origin
    verts = [
        (cx - x, cy - y, cz),
        (cx + x, cy - y, cz),
        (cx + x, cy + y, cz),
        (cx - x, cy + y, cz),
        (cx - x, cy - y, cz + 2 * z),
        (cx + x, cy - y, cz + 2 * z),
        (cx + x, cy + y, cz + 2 * z),
        (cx - x, cy + y, cz + 2 * z),
    ]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return verts, faces


def _merge(parts: list[Mesh]) -> Mesh:
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for part_verts, part_faces in parts:
        offset = len(verts)
        verts.extend(part_verts)
        faces.extend(tuple(i + offset for i in face) for face in part_faces)
    return verts, faces


def recipe_mesh(recipe: str, size: tuple[float, float, float], *, segments: int = 32) -> Mesh:
    """Vertices and faces for a parametric module of the given size, standing on z = 0."""
    if recipe not in RECIPES:
        raise ValueError("未知的模块配方")
    x, y, z = size
    if recipe == "box":
        return _box((0.0, 0.0, 0.0), size)
    if recipe == "cylinder":
        ring = [
            (math.cos(i * math.tau / segments) * x / 2, math.sin(i * math.tau / segments) * y / 2)
            for i in range(segments)
        ]
        verts = [(px, py, h) for h in (0.0, z) for px, py in ring]
        faces = [tuple(reversed(range(segments))), tuple(range(segments, 2 * segments))]
        faces += [
            (i, (i + 1) % segments, (i + 1) % segments + segments, i + segments) for i in range(segments)
        ]
        return verts, faces
    if recipe == "fence":
        posts = [_box((px, 0.0, 0.0), (0.06, 0.06, z)) for px in (-x / 2, x / 2)]
        rails = [_box((0.0, 0.0, height), (x, 0.045, 0.04)) for height in (0.15, z - 0.1)]
        count = max(2, min(32, int(x / 0.2)))
        bars = [
            _box((-x / 2 + x * (i + 1) / (count + 1), 0.0, 0.0), (0.02, 0.02, z - 0.25)) for i in range(count)
        ]
        return _merge([*posts, *rails, *bars])
    if recipe == "workbench":
        legs = [
            _box((px * x, py * y, 0.0), (0.07, 0.07, z - 0.1)) for px in (-0.42, 0.42) for py in (-0.42, 0.42)
        ]
        return _merge([_box((0.0, 0.0, z - 0.1), (x, y, 0.1)), *legs])
    base = _box((0.0, 0.0, 0.0), (x, y, z * 0.12))
    links = []
    height = z * 0.12
    for part in (0.45, 0.35, 0.2):
        span = z * 0.88 * part
        links.append(_box((0.0, 0.0, height), (x * 0.2, y * 0.2, span)))
        height += span
    return _merge([base, *links])
