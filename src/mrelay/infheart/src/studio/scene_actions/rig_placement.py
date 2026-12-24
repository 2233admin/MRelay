"""Put a finished rig result where its scene source stands and take the source's place in view."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math

import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

from ..clients.history.history import StudioHistoryItem
from ..core.asset_origin import AssetOrigin, write_asset_origin
from ..core.model_import import ModelImportError, _import_model_objects
from ..core.retexture_request import result_faces_blender_front


@dataclass(frozen=True)
class RigTarget:
    """The scene mesh a rig request was made from, frozen when the request is approved."""

    scene: str
    name: str
    pointer: int


def rig_target(scene: bpy.types.Scene, obj: bpy.types.Object) -> RigTarget:
    return RigTarget(scene.name, obj.name, obj.as_pointer())


def _source(context: bpy.types.Context, target: RigTarget) -> bpy.types.Object | None:
    obj = bpy.data.objects.get(target.name)
    if obj is None or obj.as_pointer() != target.pointer or context.scene.name != target.scene:
        return None
    return obj if context.scene.objects.get(obj.name) is obj else None


# Result vertices compared against the source when choosing how the result turns.
_SAMPLES = 2000


def _source_points(context: bpy.types.Context, source: bpy.types.Object) -> list[Vector]:
    """The source's evaluated mesh in its own object space, as the request snapshot uploaded it."""
    evaluated = source.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        return [vertex.co.copy() for vertex in mesh.vertices]
    finally:
        evaluated.to_mesh_clear()


def _result_points(objects: Iterable[bpy.types.Object]) -> list[Vector]:
    """The imported meshes' rest vertices where the importer put them."""
    return [obj.matrix_world @ vertex.co for obj in objects if obj.type == "MESH" for vertex in obj.data.vertices]


def _base(points: list[Vector]) -> tuple[Vector, float]:
    """The bottom centre of the points' bounds and their height."""
    low = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    high = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    return Vector(((low.x + high.x) / 2, (low.y + high.y) / 2, low.z)), high.z - low.z


def fit_to_source(source: list[Vector], result: list[Vector]) -> Matrix:
    """The transform that lays the result over the source in the source's object space.

    Tripo returns a rigged model normalized to its own frame (feet on the ground, centred,
    resized and possibly turned), not in the coordinates it was given. Its height and bottom
    centre are matched to the source's, and of the four upright quarter turns the one whose
    vertices sit closest to the source's surface wins.
    """
    if not source or not result:
        return Matrix.Identity(4)
    source_base, source_height = _base(source)
    result_base, result_height = _base(result)
    scale = source_height / result_height if result_height > 1e-6 and source_height > 1e-6 else 1.0
    tree = KDTree(len(source))
    for index, point in enumerate(source):
        tree.insert(point, index)
    tree.balance()
    sample = result[::max(1, len(result) // _SAMPLES)]
    best: tuple[float, Matrix] | None = None
    for turn in range(4):
        fit = (Matrix.Translation(source_base) @ Matrix.Scale(scale, 4)
               @ Matrix.Rotation(turn * math.pi / 2, 4, "Z") @ Matrix.Translation(-result_base))
        distance = sum(tree.find(fit @ point)[2] for point in sample) / len(sample)
        # Keep the result as it came unless another turn fits clearly better.
        if best is None or distance < best[0] * 0.95:
            best = (distance, fit)
    return best[1]


def place_rig_result(context: bpy.types.Context, item: StudioHistoryItem, target: RigTarget) -> bool:
    """Import the rigged model over its source mesh, hide the source and select the new rig.

    Returns False without touching the scene when the source is gone, renamed or in another
    scene; the result stays in history for a manual drop.
    """
    source = _source(context, target)
    path = item.get_output_file_model()
    if source is None or not path:
        return False
    source_task = item.spec.params.get("source_task")
    provider_front = not result_faces_blender_front(item.spec.action,
                                                    source_task if isinstance(source_task, str) else "")
    imported = _import_model_objects(path, context=context, provider_front=provider_front)
    if not imported:
        raise ModelImportError("No objects imported from model: {path}", path=path)

    members = set(imported)
    roots = [obj for obj in imported if obj.parent not in members]
    context.view_layer.update()
    placement = source.matrix_world @ fit_to_source(_source_points(context, source), _result_points(imported))
    for root in roots:
        root.matrix_world = placement @ root.matrix_world
    collections = tuple(source.users_collection)
    if collections:
        for obj in imported:
            for collection in tuple(obj.users_collection):
                collection.objects.unlink(obj)
            for collection in collections:
                collection.objects.link(obj)
    origin = AssetOrigin("history", "", item.task_id, item.query.identity, path, "model")
    for root in roots:
        write_asset_origin(root, origin)

    view_layer = context.view_layer
    source.select_set(False, view_layer=view_layer)
    source.hide_set(True, view_layer=view_layer)
    for obj in imported:
        obj.select_set(True, view_layer=view_layer)
    view_layer.objects.active = next((obj for obj in roots if obj.type == "ARMATURE"), roots[0])
    view_layer.update()
    bpy.ops.ed.undo_push(message="Automatic rigging")
    return True
