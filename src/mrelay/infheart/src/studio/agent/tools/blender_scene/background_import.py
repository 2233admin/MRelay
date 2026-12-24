"""Land a background Blender build: the ``Build`` collection in its ``result.blend``, as one owned assembly.

(W08) The worker saves the ``Build`` collection of an empty factory file, so appending it brings exactly what the
build script made. ``payload["placement_m"]`` (16 numbers, row by row, metres) puts the assembly's root where a
build placeholder stands — its size untouched, its bottom centre on the placeholder's bottom centre, turned as the
placeholder is. ``payload["unit_m"]`` (metres per unit of the file) keeps the build's size in metres whatever the
scene's unit scale. Runs inside ``bas.agent_data_changes``: one Undo step takes the whole build away, and a failure
removes everything the append created.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import bpy
from mathutils import Matrix

from .json_types import JsonObject, JsonValue
from .....utils.group_display import settle_group_empty
from .....utils.object_group import GROUP_PROP

if TYPE_CHECKING:
    from bpy.types import Collection, Context, ID, Object

BUILD_COLLECTION = "Build"
OBJECT_MODE_NEEDED = "Switch Blender to Object Mode to land the background build."


def _data() -> set[ID]:
    # What appending a build's collection may create: its objects and their data, materials, images, texts.
    return {*bpy.data.objects, *bpy.data.meshes, *bpy.data.curves, *bpy.data.materials, *bpy.data.images,
            *bpy.data.collections, *bpy.data.texts, *bpy.data.cameras, *bpy.data.lights}


def _placement(value: JsonValue, scale: float) -> Matrix | None:
    """A root world matrix from 16 numbers (row by row, metres), in scene units; None without one."""
    if value is None:
        return None
    if (not isinstance(value, list) or len(value) != 16
            or any(type(item) not in (int, float) or not math.isfinite(item) for item in value)):
        raise ValueError("The background build's placement must be a finite 4×4 matrix.")
    matrix = Matrix([value[row * 4:row * 4 + 4] for row in range(4)])
    matrix.translation = matrix.translation / scale
    if abs(matrix.to_3x3().determinant()) < 1e-9:
        raise ValueError("The background build's placement has a zero scale.")
    return matrix


def _unit_factor(value: JsonValue, scale: float) -> float:
    """Scene units per unit of the build's file: its unit (metres, the worker's scene unit scale) over the scene's.
    The root carries it, so the build keeps its size in metres in a scene of any unit scale."""
    unit = 1.0 if value is None else value
    if type(unit) not in (int, float) or not math.isfinite(unit) or unit <= 0:
        raise ValueError("The background build's unit must be a positive number of metres.")
    factor = float(unit) / scale
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("The background build's unit does not fit this scene's unit scale.")
    return factor


def _bounds_m(objects: list[Object], scale: float) -> list[list[float]] | None:
    """World bounds of the build's meshes in metres, modifiers included; None without mesh vertices."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    low = [math.inf, math.inf, math.inf]
    high = [-math.inf, -math.inf, -math.inf]
    measured = False
    for obj in objects:
        if obj.type != "MESH":
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            matrix = evaluated.matrix_world
            for vertex in mesh.vertices:
                point = matrix @ vertex.co
                for axis in range(3):
                    low[axis] = min(low[axis], point[axis])
                    high[axis] = max(high[axis], point[axis])
                measured = True
        finally:
            evaluated.to_mesh_clear()
    if not measured:
        return None
    return [[value * scale for value in low], [value * scale for value in high]]


def append_build(path: str) -> Collection:
    """Append the ``Build`` collection from a background build's file; its objects come along with it."""
    with bpy.data.libraries.load(str(path), link=False) as (data_from, data_to):
        if BUILD_COLLECTION not in data_from.collections:
            raise ValueError(f'The background build file holds no "{BUILD_COLLECTION}" collection.')
        data_to.collections = [BUILD_COLLECTION]
    collection = data_to.collections[0] if data_to.collections else None
    if collection is None:
        raise ValueError(f'The background build file holds no "{BUILD_COLLECTION}" collection.')
    return collection


def execute_background_import(context: Context, payload: JsonObject) -> JsonObject:
    scene, view_layer = context.scene, context.view_layer
    if context.mode != "OBJECT":
        raise ValueError(OBJECT_MODE_NEEDED)
    scale = scene.unit_settings.scale_length or 1.0
    before = _data()
    selection = tuple(context.selected_objects)
    active = view_layer.objects.active
    pose = _placement(payload.get("placement_m"), scale)
    factor = _unit_factor(payload.get("unit_m"), scale)
    name = str(payload.get("name", "")).strip() or "Background Build"
    try:
        assembly = append_build(str(payload["path"]))
        scene.collection.children.link(assembly)
        assembly.name = name
        root = bpy.data.objects.new(name, None)
        assembly.objects.link(root)
        root.empty_display_type = "PLAIN_AXES"
        # The build is one group: a click selects it whole, a double-click enters it.
        root[GROUP_PROP] = 1
        members = list(assembly.all_objects)
        for obj in members:
            if obj is root:
                continue
            if obj.parent is None or obj.parent not in members:
                # An appended object's world matrix is not evaluated yet; without a parent its own transform is
                # where the script put it.
                authored = obj.matrix_basis.copy()
                obj.parent = root
                obj.matrix_parent_inverse = Matrix.Identity(4)
                obj.matrix_basis = authored
        root.matrix_world = (pose if pose is not None else Matrix.Identity(4)) @ Matrix.Scale(factor, 4)
        settle_group_empty(root)
        view_layer.update()
        bounds = _bounds_m(members, scale)
        root.select_set(True, view_layer=view_layer)
        for obj in members:
            obj.select_set(False, view_layer=view_layer)
        view_layer.objects.active = root
    except Exception:
        bpy.data.batch_remove(_data() - before)
        view_layer.update()
        for obj in selection:
            if obj.name in view_layer.objects:
                obj.select_set(True, view_layer=view_layer)
        view_layer.objects.active = active
        raise
    return {"applied": len(members), "collection": assembly.name, "root": root.name,
            "objects": [root.name, *(obj.name for obj in members if obj is not root)], "bounds_m": bounds}
