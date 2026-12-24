"""The selection's box as the stretch handles and the stretch drag see it.

One object stretches in its own axes (its turn, not its scale); several stretch
in the world box around them all, as the scale and rotate handles measure a
group (``place_tool/gzg.py``). Corners follow ``handle_layout.box_corner_index``.
"""
from __future__ import annotations

from dataclasses import dataclass

import bpy
from mathutils import Matrix, Vector

from ..utils.handle_layout import StretchHandle
from ..utils.object_group import group_parts, is_group, selection_units
from .utils.obj_bbox import C_OBJECT_TYPE_HAS_BBOX, cached_accurate_align_object

# An axis thinner than this (world units) is flat: a board's depth, a plane. It has nothing to stretch.
FLAT = 1e-6


BOX_EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))
"""The twelve edges between ``SelectionBox.corners`` (corner index bits pick the far side per axis)."""


@dataclass(frozen=True)
class SelectionBox:
    """``origin`` is the (-,-,-) corner, ``axes`` unit directions, ``extents`` lengths along them."""
    origin: Vector
    axes: tuple[Vector, Vector, Vector]
    extents: tuple[float, float, float]

    def point(self, shares: tuple[float, float, float]) -> Vector:
        return self.origin + sum((axis * (extent * share) for axis, extent, share
                                  in zip(self.axes, self.extents, shares)), Vector())

    def corners(self) -> list[Vector]:
        return [self.point(((index & 1) * 1.0, (index >> 1 & 1) * 1.0, (index >> 2 & 1) * 1.0)) for index in range(8)]

    def edges(self) -> list[tuple[Vector, Vector]]:
        corners = self.corners()
        return [(corners[a], corners[b]) for a, b in BOX_EDGES]

    def handle_point(self, handle: StretchHandle) -> Vector:
        return self.point(tuple(handle.share(axis) for axis in range(3)))

    def anchor(self, handle: StretchHandle) -> Vector:
        """The point that stays put: the opposite corner, edge or face."""
        return self.point(tuple(.5 if not side else (0.0 if side > 0 else 1.0) for side in handle.sides))

    @property
    def flat(self) -> tuple[bool, bool, bool]:
        return tuple(extent <= FLAT for extent in self.extents)

    def faces_seen(self, rv3d: bpy.types.RegionView3D) -> dict[tuple[int, int], bool]:
        """Which of the six faces the view sees: perspective by the eye's side of each face, ortho by direction."""
        seen = {}
        view = rv3d.view_matrix.inverted()
        eye = view.translation
        forward = (view.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        for axis in range(3):
            for side in (-1, 1):
                normal = self.axes[axis] * side
                centre = self.point(tuple(.5 if other != axis else (1.0 if side > 0 else 0.0) for other in range(3)))
                seen[(axis, side)] = (normal.dot(eye - centre) > 0.0 if rv3d.is_perspective
                                      else normal.dot(-forward) > 0.0)
        return seen


_STRETCHY = frozenset(C_OBJECT_TYPE_HAS_BBOX - {"LIGHT"})


def stretchable(context: bpy.types.Context) -> list[bpy.types.Object]:
    """The selected objects a stretch carries: those with a box, minus children of another selected one.

    A selected group stretches through its root, its parts following.
    """
    selected = context.selected_objects
    groups = [unit for unit in selection_units(selected) if is_group(unit) and _parts(unit)]
    held = set(groups)
    objects = [obj for obj in selected if obj.type in _STRETCHY and not any(p in held for p in _parents(obj))]
    chosen = set(objects)
    return [*groups, *(obj for obj in objects if not any(parent in chosen for parent in _parents(obj)))]


def _parts(obj: bpy.types.Object) -> list[bpy.types.Object]:
    """The objects whose boxes make up ``obj``'s: a group's parts with a box, or the object itself."""
    return group_parts(obj, _STRETCHY) if is_group(obj) else [obj]


def _world_points(obj: bpy.types.Object) -> list[Vector]:
    return [point for part in _parts(obj) for point in cached_accurate_align_object(part).get_bbox_pts(is_local=False)]


def _parents(obj: bpy.types.Object):
    parent = obj.parent
    while parent is not None:
        yield parent
        parent = parent.parent


def selection_box(objects: list[bpy.types.Object]) -> SelectionBox | None:
    if not objects:
        return None
    if len(objects) == 1 and is_group(objects[0]):
        # A group's box turns with its root and wraps all its parts.
        root = objects[0].matrix_world
        rotation = root.to_quaternion().to_matrix()
        axes = tuple(rotation.col[axis].normalized() for axis in range(3))
        local = [Vector(tuple(axis.dot(point) for axis in axes)) for point in _world_points(objects[0])]
        if not local:
            return None
        low = Vector(tuple(min(point[axis] for point in local) for axis in range(3)))
        high = Vector(tuple(max(point[axis] for point in local) for axis in range(3)))
        origin = sum((axes[axis] * low[axis] for axis in range(3)), Vector())
        return SelectionBox(origin, axes, tuple(high[axis] - low[axis] for axis in range(3)))
    if len(objects) == 1:
        align = cached_accurate_align_object(objects[0])
        rotation = objects[0].matrix_world.to_quaternion().to_matrix()
        scale = objects[0].matrix_world.to_scale()
        axes = tuple(rotation.col[axis].normalized() for axis in range(3))
        low = Vector((align.min_x, align.min_y, align.min_z))
        high = Vector((align.max_x, align.max_y, align.max_z))
        extents = tuple(abs((high[axis] - low[axis]) * scale[axis]) for axis in range(3))
        return SelectionBox(objects[0].matrix_world @ low, axes, extents)
    points = [point for obj in objects for point in _world_points(obj)]
    low = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    high = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    return SelectionBox(low, (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))),
                        tuple(high[axis] - low[axis] for axis in range(3)))


def stretch_matrix(box: SelectionBox, anchor: Vector, factors: tuple[float, float, float]) -> Matrix:
    """The world transform that scales the box by ``factors`` along its axes, keeping ``anchor`` still."""
    frame = Matrix.Identity(4)
    for axis in range(3):
        frame.col[axis][:3] = box.axes[axis]
    frame.translation = anchor
    return frame @ Matrix.Diagonal((*factors, 1.0)) @ frame.inverted()
