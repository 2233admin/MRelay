# Ported from InfHeartOS src/place_tool/utils/obj_bbox.py, src/place_tool/utils/raycast.py, src/place_tool/op.py, src/utils/ground_place.py, src/utils/placement_alignment.py, src/align_object/object_bound.py, src/transform_tool/pick.py
# SPDX-License-Identifier: GPL-3.0-only
"""Scene-side helpers the viewport tools share: boxes, rays, duplicates and selection units."""

from __future__ import annotations

from contextlib import contextmanager

import bpy
import numpy as np
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import arrange, grouping, placement

# Objects whose box the tools measure. Point clouds and Grease Pencil measure by ``bound_box``.
HAS_BBOX = {"MESH", "CURVE", "FONT", "LATTICE", "LIGHT", "POINTCLOUD", "GREASEPENCIL"}
_BOX_FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}


def _mesh_extent(mesh) -> tuple[Vector, Vector] | None:
    count = len(mesh.vertices)
    if not count:
        return None
    co = np.empty(count * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(count, 3)
    return Vector(co.min(axis=0).tolist()), Vector(co.max(axis=0).tolist())


class AlignObject:
    """An object's box in its own axes: exact over the evaluated mesh ("ACCURATE") or its ``bound_box`` ("FAST").

    A mesh with no vertices of its own (a geometry-nodes instancer) measures its instances when
    ``build_instance`` is on.
    """

    def __init__(self, obj: bpy.types.Object, mode: str = "ACCURATE", build_instance: bool = True):
        self.obj = obj
        self.mode = mode
        self.build_instance = build_instance
        self.low, self.high = self._extent()
        self._bvh = None

    def _default(self) -> tuple[Vector, Vector]:
        points = [Vector(v) for v in self.obj.bound_box]
        return (
            Vector(tuple(min(p[a] for p in points) for a in range(3))),
            Vector(tuple(max(p[a] for p in points) for a in range(3))),
        )

    def _extent(self) -> tuple[Vector, Vector]:
        if self.obj.type != "MESH" or self.mode != "ACCURATE":
            return self._default()
        graph = bpy.context.view_layer.depsgraph
        found = _mesh_extent(self.obj.evaluated_get(graph).data)
        if found is not None:
            return found
        if not self.build_instance:
            return self._default()
        evaluated = self.obj.evaluated_get(graph)
        points = []
        for inst in graph.object_instances:
            if not inst.is_instance or inst.parent != evaluated:
                continue
            try:
                mesh = inst.object.to_mesh()
            except RuntimeError:
                continue
            extent = _mesh_extent(mesh)
            if extent is not None:
                world = inst.matrix_world
                points += [
                    world @ Vector((x, y, z))
                    for x in (extent[0].x, extent[1].x)
                    for y in (extent[0].y, extent[1].y)
                    for z in (extent[0].z, extent[1].z)
                ]
            inst.object.to_mesh_clear()
        if not points:
            return self._default()
        inverse = self.mx.inverted_safe()
        local = [inverse @ p for p in points]
        return (
            Vector(tuple(min(p[a] for p in local) for a in range(3))),
            Vector(tuple(max(p[a] for p in local) for a in range(3))),
        )

    @property
    def mx(self) -> Matrix:
        return self.obj.matrix_world

    @property
    def size(self) -> Vector:
        return self.high - self.low

    def corners(self, local: bool = False) -> list[Vector]:
        """The 8 corners, x-major: (x0,y0,z0), (x0,y0,z1), (x0,y1,z0), ..."""
        pts = [
            Vector((x, y, z))
            for x in (self.low.x, self.high.x)
            for y in (self.low.y, self.high.y)
            for z in (self.low.z, self.high.z)
        ]
        return pts if local else [self.mx @ p for p in pts]

    def center(self, local: bool = False) -> Vector:
        c = (self.low + self.high) / 2
        return c if local else self.mx @ c

    def axis_center(self, axis: str, invert: bool, local: bool = False) -> Vector:
        """The centre of the box face on ``axis``: the low side, or the high side when ``invert``."""
        point = (self.low + self.high) / 2
        index = AXIS_INDEX[axis]
        point[index] += self.size[index] / 2 * (1 if invert else -1)
        return point if local else self.mx @ point

    def bvh(self) -> BVHTree:
        return BVHTree.FromPolygons(self.corners(), _BOX_FACES)


class AlignObjects:
    """Several objects' shared world box."""

    def __init__(self, items: list[AlignObject]):
        self.items = items
        points = [p for item in items for p in item.corners()]
        self.low = Vector(tuple(min(p[a] for p in points) for a in range(3)))
        self.high = Vector(tuple(max(p[a] for p in points) for a in range(3)))

    @property
    def size(self) -> Vector:
        return self.high - self.low

    def corners(self) -> list[Vector]:
        return [
            Vector((x, y, z))
            for x in (self.low.x, self.high.x)
            for y in (self.low.y, self.high.y)
            for z in (self.low.z, self.high.z)
        ]

    def center(self) -> Vector:
        return (self.low + self.high) / 2

    def axis_center(self, axis: str, invert: bool) -> Vector:
        point = self.center()
        index = AXIS_INDEX[axis]
        point[index] += self.size[index] / 2 * (1 if invert else -1)
        return point

    def bvh(self) -> BVHTree:
        return BVHTree.FromPolygons(self.corners(), _BOX_FACES)


def overlaps(moving: list[bpy.types.Object], context, mode: str = "ACCURATE", instances: bool = False) -> str:
    """The name of a visible object whose box intersects the moving selection's box, or ""."""
    boxes = [AlignObject(obj) for obj in moving if obj.type in HAS_BBOX]
    if not boxes:
        return ""
    tree = boxes[0].bvh() if len(boxes) == 1 else AlignObjects(boxes).bvh()
    skip = set(moving)
    for obj in moving:
        skip.update(obj.children_recursive)
    for obj in context.view_layer.objects:
        if obj in skip or obj.hide_get() or obj.type not in HAS_BBOX:
            continue
        if tree.overlap(AlignObject(obj, mode, instances).bvh()):
            return obj.name
    return ""


def resolve_axis(context, obj=None) -> tuple[str, bool]:
    """The up axis placing uses for ``obj``: its own (Alt+click picks it) or the scene's."""
    settings = context.scene.mrelay_place
    obj = obj if obj is not None else context.object
    if settings.use_object_axis and obj is not None:
        return obj.mrelay_place_axis, obj.mrelay_place_invert_axis
    return settings.axis, settings.invert_axis


def up_rotation(context, obj) -> Matrix:
    """The turn taking +Z onto ``obj``'s up axis in the world (its rotation, then its own up axis)."""
    axis, invert = resolve_axis(context, obj)
    rotation = obj.matrix_world.to_quaternion().to_matrix()
    up = rotation @ Vector(placement.axis_vector(axis, invert))
    return Matrix(placement.rotation_between((0.0, 0.0, 1.0), tuple(up)))


def mouse_ray(context, coord) -> tuple[Vector, Vector]:
    region, rv3d = context.region, context.region_data
    return region_2d_to_origin_3d(region, rv3d, coord), region_2d_to_vector_3d(region, rv3d, coord)


@contextmanager
def hidden(objects):
    """Hide the objects (and their unselected children) for a ray cast, restoring visibility and selection."""
    states = {}
    selected = {obj: obj.select_get() for obj in objects}
    try:
        for obj in objects:
            for child in obj.children_recursive:
                if child not in objects and child not in states:
                    states[child] = child.hide_get()
                    child.hide_set(True)
            states.setdefault(obj, obj.hide_get())
            obj.hide_set(True)
        yield
    finally:
        for obj, value in states.items():
            obj.hide_set(value)
        for obj, value in selected.items():
            obj.select_set(value)


def cast(context, origin: Vector, direction: Vector, skip=()):
    """The first hit along the ray, skipping objects named in ``skip``: (location, normal, object) or None."""
    graph = context.evaluated_depsgraph_get()
    start = origin.copy()
    direction = direction.normalized()
    for _ in range(16):
        hit, location, normal, _index, obj, _matrix = context.scene.ray_cast(graph, start, direction)
        if not hit:
            return None
        if obj is None or obj.name not in skip:
            return location, normal.normalized(), obj
        start = location + direction * 1e-4
    return None


def floor_below(context, point: Vector) -> Vector | None:
    """The first surface straight below ``point``; hide the moving objects before calling."""
    found = cast(context, point + Vector((0.0, 0.0, 1e-3)), Vector((0.0, 0.0, -1.0)))
    return found[0] if found else None


def is_board(obj) -> bool:
    """Picture planes and whiteboards are boards: an upright object stands in front of them."""
    return obj is not None and bool(obj.get("mrelay_picture") or obj.get("mrelay_whiteboard"))


def surface_kind(obj) -> str:
    if obj is None:
        return placement.SURFACE_GROUND
    return placement.SURFACE_BOARD if is_board(obj) else placement.SURFACE_MODEL


def under(obj, objects: set) -> bool:
    """Whether one of ``objects`` is an ancestor of ``obj``: it already moves with that one."""
    node = obj.parent
    while node is not None:
        if node in objects:
            return True
        node = node.parent
    return False


def rigid_movers(context) -> list[bpy.types.Object]:
    """The selection's roots: children follow their parent, so only the roots move."""
    selected = list(context.selected_objects)
    chosen = set(selected)
    movers = [obj for obj in selected if not under(obj, chosen)]
    active = context.object
    if active is not None and active not in chosen and not under(active, chosen):
        movers.append(active)
    return movers


def min_world_z(objects) -> float | None:
    values = [
        (obj.matrix_world @ Vector(corner)).z
        for obj in objects
        if obj is not None
        for corner in obj.bound_box
    ]
    return min(values) if values else None


def clamp_to_ground(context, objects) -> float:
    """Raise objects so their combined box does not sink below Z = 0; returns the lift."""
    context.view_layer.update()
    lift = placement.ground_lift(min_world_z(objects))
    if lift:
        for obj in objects:
            obj.matrix_world = Matrix.Translation((0.0, 0.0, lift)) @ obj.matrix_world
    return lift


def duplicate(context, objects, mode: str) -> dict:
    """Copy the objects into the active collection (``INSTANCE`` shares data); copied parts keep their parents."""
    copies = {}
    collection = context.collection or context.scene.collection
    for obj in objects:
        copy = obj.copy()
        if mode == "COPY" and copy.data is not None:
            copy.data = obj.data.copy()
        collection.objects.link(copy)
        copies[obj] = copy
    for obj, copy in copies.items():
        if obj.parent in copies:
            copy.parent = copies[obj.parent]
    return copies


def swap_selection_to_copies(context, copies: dict) -> None:
    active = context.view_layer.objects.active
    for obj, copy in copies.items():
        obj.select_set(False)
        copy.select_set(True)
    if active in copies:
        context.view_layer.objects.active = copies[active]


def units(objects):
    """The selection as wholes: a selected group stands for its parts."""
    return grouping.selection_units(objects)


def unit_points(obj, graph) -> list[Vector]:
    """World points measuring a unit: a group's parts, an evaluated mesh's vertices, or its box corners."""
    if grouping.is_group(obj):
        return [
            p
            for part in obj.children_recursive
            if part.type in HAS_BBOX | {"META", "SURFACE", "CURVES"}
            for p in unit_points(part, graph)
        ]
    item = obj.evaluated_get(graph)
    mat = item.matrix_world
    if item.type == "MESH":
        extent = _mesh_extent(item.data)
        if extent is not None:
            co = np.empty(len(item.data.vertices) * 3, dtype=np.float32)
            item.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            world = co @ np.array(mat.to_3x3()).T + np.array(mat.translation)
            low, high = world.min(axis=0), world.max(axis=0)
            return [Vector(low.tolist()), Vector(high.tolist())]
    return [mat @ Vector(corner) for corner in item.bound_box]


def measure(obj, graph) -> arrange.Measure:
    bounds = arrange.bounds_of([tuple(p) for p in unit_points(obj, graph)])
    if bounds is None:
        location = tuple(obj.matrix_world.translation)
        bounds = (location, location)
    return arrange.Measure(obj.name, bounds[0], bounds[1])


def translate(obj, delta) -> None:
    obj.matrix_world = Matrix.Translation(Vector(delta)) @ obj.matrix_world


def selectable(obj) -> bool:
    """Whether a click may select ``obj``: visible, and neither it nor its collections disable selection."""
    return (
        not obj.hide_select
        and obj.visible_get()
        and not any(collection.hide_select for collection in obj.users_collection)
    )


def sweep(context, origin: Vector, direction: Vector, passes: int = 16):
    """The first object along the ray and the first selectable one (either may be None); locked ones let it through."""
    graph = context.view_layer.depsgraph
    first = None
    start = origin.copy()
    for _ in range(passes):
        hit, location, _normal, _index, obj, _matrix = context.scene.ray_cast(graph, start, direction)
        if not hit or obj is None:
            return first, None
        candidate = context.view_layer.objects.get(obj.name)
        if first is None:
            first = candidate
        if candidate is not None and selectable(candidate):
            return first, candidate
        start = location + direction * 1e-4
    return first, None
