# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/scene_tidy.py
"""scene.tidy: hand-made part holders become groups, stray origins come home.

bpy lives here; the rules are in logic.py."""

from __future__ import annotations

from typing import Any

import bpy
from mathutils import Matrix, Vector

from ...core.ops import REGISTRY, Operation, Param, Result
from ..observe import ops as observe
from . import logic


def _imported(obj) -> bool:
    node = obj
    while node is not None:
        if any(node.get(mark) for mark in logic.IMPORT_MARKS):
            return True
        node = node.parent
    return False


def _grouped(obj) -> bool:
    return bool(obj.children) and any(mark in obj for mark in logic.GROUP_MARKS)


def _animated(obj) -> bool:
    return obj.animation_data is not None and obj.animation_data.action is not None


def _holder(obj) -> bool:
    return logic.is_holder(
        obj.type,
        [child.type for child in obj.children],
        grouped=_grouped(obj),
        animated=_animated(obj),
        constrained=bool(obj.constraints) or obj.empty_display_type == "IMAGE",
    )


def _centre_origin(obj) -> bool:
    """Bring a stray origin to the centre of the mesh's box, the mesh staying where it is; False when kept."""
    mesh = obj.data
    if mesh is None or not logic.can_recentre(
        obj.type,
        users=mesh.users,
        linked=mesh.library is not None,
        children=len(obj.children),
        constrained=bool(obj.constraints),
        animated=_animated(obj),
        modifiers=[modifier.type for modifier in obj.modifiers],
        has_vertices=bool(mesh.vertices),
    ):
        return False
    points = [tuple(vertex.co) for vertex in mesh.vertices]
    low = tuple(min(p[axis] for p in points) for axis in range(3))
    high = tuple(max(p[axis] for p in points) for axis in range(3))
    if not logic.origin_outside(low, high):
        return False
    centre = logic.centre_of(points)
    mesh.transform(Matrix.Translation(-Vector(centre)), shape_keys=True)
    obj.matrix_world = obj.matrix_world @ Matrix.Translation(Vector(centre))
    mesh.update()
    return True


def tidy_objects(scene: bpy.types.Scene, objects: list[bpy.types.Object]) -> dict[str, list[str]]:
    """Group the holders among objects and re-centre their stray origins; returns the names changed."""
    targets = [obj for obj in objects if obj.library is None and not _imported(obj)]
    centred = [obj.name for obj in targets if _centre_origin(obj)]
    if centred:
        scene.view_layers[0].update()
    grouped = []
    for obj in targets:
        if _holder(obj):
            obj[logic.GROUP_MARKS[0]] = True
            grouped.append(obj.name)
    return {"grouped": grouped, "centred": centred}


def _tidy_op(ctx, v: dict[str, Any]) -> Result:
    scene = observe.agent_scene(ctx.scene)
    done = tidy_objects(scene, observe._named(scene, v["objects"]))
    message = f"已整理：分组 {len(done['grouped'])}，回正原点 {len(done['centred'])}"
    return Result(True, message, done)


REGISTRY.add(
    Operation(
        id="scene.tidy",
        label="整理场景",
        description="把手工部件的容器改为组，跑偏的原点移回部件中心（物体不动，可撤销）",
        params=(Param("objects", "str", "物体（逗号分隔，空为选区）", default=""),),
        run=_tidy_op,
        effect="undoable",
    )
)
