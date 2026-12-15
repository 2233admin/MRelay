"""Import a verified Forma draft as one owned, undoable Blender assembly.

``placement_m`` (16 numbers, row by row, metres) sets the assembly root's world matrix: a build placeholder's place
and turn. Parts that Forma exports as instances of one mesh keep sharing it inside the assembly (linked
duplicates); the mesh is welded and measured once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import bpy
from mathutils import Matrix, Vector

from ....core.model_import import _import_model_objects, weld_gltf_vertices
from ...forma_runtime import FORMA_VERSION
from .....utils.group_display import settle_group_empty
from .....utils.object_group import GROUP_PROP
from .json_types import JsonObject, JsonValue

if TYPE_CHECKING:
    from bpy.types import Collection, Context, ID, Object, Scene, Text


@dataclass(frozen=True)
class _ExistingAssembly:
    root: Object
    collection: Collection
    source: Text
    members: frozenset[Object]
    data_uids: frozenset[int]


def _data() -> set[ID]:
    # These are the datablocks created by a generated, mesh-only GLB.
    return {*bpy.data.objects, *bpy.data.meshes, *bpy.data.materials, *bpy.data.images,
            *bpy.data.collections, *bpy.data.texts}


def _bounds_meters(obj: Object, scale: float) -> list[list[float]]:
    if obj.type != "MESH" or not obj.data.vertices:
        raise ValueError(f"Forma part {obj.name} arrived without mesh vertices.")
    points = [obj.matrix_world @ vertex.co for vertex in obj.data.vertices]
    return [[min(point[axis] for point in points) * scale for axis in range(3)],
            [max(point[axis] for point in points) * scale for axis in range(3)]]


def _resolve_assembly(scene: Scene, identity: JsonObject) -> _ExistingAssembly:
    root = next((obj for obj in scene.objects if obj.session_uid == identity["root_uid"]), None)
    if root is None or root.get("forma_draft_id") != identity["draft_id"]:
        raise ValueError("The applied Forma draft is no longer the current version of this assembly.")
    if len(root.users_collection) != 1:
        raise ValueError("The Forma assembly must have one dedicated collection for an in-place revision.")
    collection = root.users_collection[0]
    source = bpy.data.texts.get(str(root.get("forma_source", "")))
    members = frozenset(root.children_recursive)
    member_uids, data_uids = identity["member_uids"], identity["data_uids"]
    assert isinstance(member_uids, list) and isinstance(data_uids, list)
    if (source is None or source.session_uid != identity["source_uid"]
            or collection.session_uid != identity["collection_uid"]
            or {obj.session_uid for obj in members} != set(member_uids)
            or set(collection.objects) != {root, *members}):
        raise ValueError("The Forma assembly or its contents changed outside the draft. Apply this as a new assembly.")
    assembly_users = {scene, collection, *members}
    if any(users - assembly_users for users in bpy.data.user_map(subset=members).values()):
        raise ValueError("Parts of the Forma assembly are used elsewhere. Apply this as a new assembly.")
    return _ExistingAssembly(root, collection, source, members,
                             frozenset(uid for uid in data_uids if type(uid) is int))


def _placement(value: JsonValue, scale: float) -> Matrix | None:
    """A root world matrix from 16 numbers (row by row, metres), in scene units; None without one."""
    if value is None:
        return None
    if (not isinstance(value, list) or len(value) != 16
            or any(type(item) not in (int, float) or not math.isfinite(item) for item in value)):
        raise ValueError("The Forma placement must be a finite 4×4 matrix.")
    matrix = Matrix([value[row * 4:row * 4 + 4] for row in range(4)])
    matrix.translation = matrix.translation / scale
    if abs(matrix.to_3x3().determinant()) < 1e-9:
        raise ValueError("The Forma placement has a zero scale.")
    return matrix


def _remove_unused_data(owned: frozenset[int]) -> None:
    # Removing meshes releases their materials, which in turn release images.
    for datablocks in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        unused = tuple(data for data in datablocks if data.session_uid in owned and not data.users)
        if unused:
            bpy.data.batch_remove(ids=unused)


def execute_forma_import(context: Context, payload: JsonObject) -> JsonObject:
    scene, view_layer = context.scene, context.view_layer
    if context.mode != "OBJECT":
        raise ValueError("Switch Blender to Object Mode before applying the Forma draft.")
    scale = scene.unit_settings.scale_length
    before = _data()
    selection = tuple(context.selected_objects)
    active = view_layer.objects.active
    expected = payload["bounds_m"]
    assert isinstance(expected, dict)
    placement = payload.get("location_m")
    location = Vector(placement) / scale if isinstance(placement, list) else None
    if location is not None and any(not math.isfinite(value) for value in location):
        raise ValueError("The Forma placement is outside Blender's coordinate range.")
    pose = _placement(payload.get("placement_m"), scale)
    replacement = payload.get("replacement")
    existing = _resolve_assembly(scene, replacement) if isinstance(replacement, dict) else None
    old_transform = existing.root.matrix_basis.copy() if existing else None
    old_source = None
    try:
        imported = _import_model_objects(str(payload["path"]), context=context)
        found: set[str] = set()
        meshes: list[tuple[Object, str]] = []
        welded: set[int] = set()
        for obj in imported:
            if obj.type != "MESH":
                continue
            name = obj.name
            if name not in expected:
                stem, _, suffix = name.rpartition(".")
                if suffix.isdigit() and stem in expected:
                    name = stem
            bounds = expected.get(name)
            if not isinstance(bounds, list) or name in found:
                raise ValueError(f"Forma returned an unexpected mesh part: {obj.name}.")
            found.add(name)
            # Instances of one Forma mesh stay linked duplicates inside the assembly: weld their mesh once.
            if obj.data.session_uid not in welded:
                welded.add(obj.data.session_uid)
                weld_gltf_vertices((obj.data,), distance=1e-7 / scale)
            for measured, planned in zip(_bounds_meters(obj, scale), bounds, strict=True):
                assert isinstance(planned, list)
                for a, b in zip(measured, planned, strict=True):
                    assert isinstance(b, (int, float))
                    if not math.isclose(a, b, rel_tol=2e-6, abs_tol=1e-6):
                        raise ValueError(f"Blender imported {name} at unexpected physical bounds.")
            obj["forma_part"] = name
            meshes.append((obj, name))
        if found != expected.keys():
            raise ValueError(f"Blender did not import every named Forma part: {', '.join(sorted(expected.keys() - found))}.")

        if existing is None:
            collection = bpy.data.collections.new(str(payload["name"]))
            scene.collection.children.link(collection)
            root = bpy.data.objects.new(str(payload["name"]), None)
            collection.objects.link(root)
            root.empty_display_type = "PLAIN_AXES"
            source = bpy.data.texts.new(f"{root.name}.forma")
            source.use_fake_user = True
        else:
            root, collection, source = existing.root, existing.collection, existing.source
        members = set(imported)
        for obj in imported:
            if collection not in obj.users_collection:
                collection.objects.link(obj)
            for owner in tuple(obj.users_collection):
                if owner != collection:
                    owner.objects.unlink(obj)
            if obj.parent not in members:
                authored = obj.matrix_world.copy()
                obj.parent = root
                obj.matrix_parent_inverse = Matrix.Identity(4)
                obj.matrix_basis = authored
        if pose is not None and existing is None:
            root.matrix_world = pose
        elif location is not None:
            transform = root.matrix_world.copy()
            transform.translation = location
            root.matrix_world = transform
        view_layer.update()
        placed = [_bounds_meters(obj, scale) for obj, _name in meshes]
        root.select_set(True, view_layer=view_layer)
        for obj in imported:
            obj.select_set(False, view_layer=view_layer)
        view_layer.objects.active = root
        if existing:
            old_source = source.as_string()
            source.clear()
        source.write(str(payload["script"]))
    except Exception:
        if existing and old_transform is not None:
            existing.root.matrix_basis = old_transform
            if old_source is not None:
                existing.source.clear()
                existing.source.write(old_source)
        bpy.data.batch_remove(_data() - before)
        view_layer.update()
        for obj in selection:
            if obj.name in view_layer.objects:
                obj.select_set(True, view_layer=view_layer)
        view_layer.objects.active = active
        raise

    owned = {data.session_uid for data in _data() - before
             if isinstance(data, (bpy.types.Mesh, bpy.types.Material, bpy.types.Image))}
    if existing:
        old_names = {obj.get("forma_part"): obj.name for obj in existing.members if "forma_part" in obj}
        bpy.data.batch_remove(ids=existing.members)
        _remove_unused_data(existing.data_uids)
        owned.update(existing.data_uids)
        for obj, name in meshes:
            obj.name = old_names.get(name, name)
    root["forma_source"] = source.name
    root["forma_version"] = FORMA_VERSION
    root["forma_draft_id"] = str(payload["draft_id"])
    root[GROUP_PROP] = 1
    settle_group_empty(root)
    parts = [{"name": obj.name, "part": name, "bounds_m": bounds,
              "materials": [slot.material.name for slot in obj.material_slots if slot.material is not None]}
             for (obj, name), bounds in zip(meshes, placed, strict=True)]
    return {"applied": len(parts), "root": root.name, "collection": collection.name,
            "source_text": source.name, "parts": parts,
            "objects": [root.name, *(obj.name for obj in imported)],
            "_identity": {"root_uid": root.session_uid, "collection_uid": collection.session_uid,
                          "source_uid": source.session_uid, "member_uids": [obj.session_uid for obj in imported],
                          "data_uids": sorted(owned)}}
