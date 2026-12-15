# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/tools/scene_build_tools.py (structured spec applied to the scene)
"""build.validate and build.apply: place a structured spec of primitives into the scene as one undoable step.

Shapes reuse the geometry builder; no Python from the spec runs.

bpy lives here; the bounds are in logic.py."""

from __future__ import annotations

from typing import Any

import bpy

from ...core.ops import REGISTRY, Operation, Param, Result
from ...geometry.ops import build_mesh
from ..observe import ops as observe
from . import logic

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
