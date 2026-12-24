# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/tools/scene_build_tools.py (structured spec applied to the scene)
"""build.validate and build.apply: place a structured spec of primitives into the scene as one undoable step.

Shapes reuse the geometry builder; no Python from the spec runs.

bpy lives here; the bounds are in logic.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import bpy

from ...core.ops import REGISTRY, Operation, Param, Result
from ...generation import llm
from ...geometry.ops import build_mesh
from .. import runtime as runtime_mod
from ..observe import ops as observe
from . import logic

_REFERENCE_SYSTEM = (
    "你是 Blender 场景建造的规划者。只根据给出的参考图摘要与需求，输出符合 schema 的建造规格 JSON。"
    "形状只能是 box、sphere、cylinder、cone、torus。不要声称已经建造。"
)
_MAX_PIXELS = 4096 * 4096
_VEC = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}

_SPEC = Param(
    "spec",
    "str",
    'JSON：{"items": [{name, shape, size, location, rotation, collection, color}]}',
    required=True,
)


def _validate_op(ctx, v: dict[str, Any]) -> Result:
    items = logic.parse_items(v["spec"])
    return Result(
        True, f"规格有效：{len(items)} 个物体", {"count": len(items), "names": [i.name for i in items]}
    )


def _collection(scene: bpy.types.Scene, name: str) -> bpy.types.Collection:
    if not name:
        return scene.collection
    found = bpy.data.collections.get(name)
    if found is None:
        found = bpy.data.collections.new(name)
        scene.collection.children.link(found)
    return found


def _material(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=f"{name}.material")
    base = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
    if base is not None:
        base.inputs["Base Color"].default_value = (*color, 1.0)
    return mat


def _apply_op(ctx, v: dict[str, Any]) -> Result:
    scene = observe.agent_scene(ctx.scene)
    items = logic.parse_items(v["spec"])
    taken = [i.name for i in items if i.name in bpy.data.objects]
    if taken:
        raise ValueError(f"已有同名物体：{', '.join(taken)}")
    made, collections = [], set()
    for item in items:
        mesh = bpy.data.meshes.new(item.name)
        build_mesh(mesh, item.shape, item.size)
        obj = bpy.data.objects.new(item.name, mesh)
        obj.location = item.location
        obj.rotation_euler = item.rotation
        if item.color is not None:
            mesh.materials.append(_material(item.name, item.color))
        target = _collection(scene, item.collection)
        target.objects.link(obj)
        collections.add(target.name)
        made.append(obj.name)
    return Result(True, f"已放入 {len(made)} 个物体", {"objects": made, "collections": sorted(collections)})


def _reference_schema() -> dict[str, Any]:
    item = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "shape": {"type": "string", "enum": list(logic.SHAPES)},
            "size": _VEC,
            "location": _VEC,
            "rotation": _VEC,
            "collection": {"type": "string"},
            "color": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        },
        "required": ["name", "shape", "size", "location", "rotation", "collection", "color"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"items": {"type": "array", "minItems": 1, "maxItems": logic.MAX_ITEMS, "items": item}},
        "required": ["items"],
        "additionalProperties": False,
    }


def _from_reference_op(ctx, v: dict[str, Any]) -> Result:
    path = Path(v["image"]).expanduser()
    if not path.is_file():
        raise ValueError("参考图不存在")
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = image.size
        if width * height > _MAX_PIXELS:
            raise ValueError("参考图过大（最多 4096 x 4096）")
        flat = list(image.pixels)
    finally:
        bpy.data.images.remove(image)
    summary = logic.analyse_pixels(flat, width, height)
    rt = runtime_mod.current()
    model = rt.model or llm.models(rt.egress, rt.llm_port)[0]
    user = (
        "参考图摘要（只含尺寸与颜色，不含图片本身）："
        f"{json.dumps(summary, ensure_ascii=False)}\n需求：{v['brief'].strip()}"
    )
    spec = llm.chat(
        rt.egress,
        rt.llm_port,
        model=model,
        system=_REFERENCE_SYSTEM,
        user=user,
        schema=_reference_schema(),
        name="build",
        max_tokens=4096,
    )
    logic.parse_items(spec)
    applied = _apply_op(ctx, {"spec": spec})
    return Result(applied.ok, f"参考图建造：{applied.message}", {**applied.outputs, "summary": summary})


REGISTRY.add(
    Operation(
        id="build.from_reference",
        label="参考图建造",
        description="本机分析参考图的尺寸与主色，把摘要与需求交给本机模型生成建造规格，校验后放入场景；图片本身不外发",
        params=(
            Param("image", "path", "参考图路径", required=True),
            Param("brief", "str", "需求（最多 8192 字）", required=True),
        ),
        run=_from_reference_op,
        effect="undoable",
    )
)
REGISTRY.add(
    Operation(
        id="build.validate",
        label="检查建造规格",
        description="检查结构化建造规格（物体、形状、尺寸、位置、集合、颜色），不改动场景",
        params=(_SPEC,),
        run=_validate_op,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="build.apply",
        label="按规格建造",
        description="按结构化规格放入基础几何（最多 200 个），整批一次可撤销；不执行规格以外的代码",
        params=(_SPEC,),
        run=_apply_op,
        effect="undoable",
    )
)
