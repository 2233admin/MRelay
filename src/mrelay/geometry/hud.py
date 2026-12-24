# Ported from InfHeartOS src/gizmo/__init__.py
# SPDX-License-Identifier: GPL-3.0-only
"""Image plane labels: each picture plane's name and pixel size along its top edge, following its turn.

POST_PIXEL drawing with ``blf`` rotated along the projected top edge; back faces and edges shorter
than 20 px are skipped, crowded names elide and the size drops first.
"""

from __future__ import annotations

import math

import blf
import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from ..interaction.logic import truncate
from . import scene

_PAD_PX = 4.0
_NAME_SIZE_GAP = 10.0
_TEXT = (1.0, 1.0, 1.0, 0.9)
_handle = None


def picture_image(obj):
    material = obj.active_material
    if material is None or material.node_tree is None:
        return None
    for node in material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            return node.image
    return None


def labelled(context):
    """Visible picture planes and whiteboards in this view."""
    space = context.space_data
    for obj in context.visible_objects:
        if obj.type != "MESH" or not scene.is_board(obj) or len(obj.data.vertices) < 4:
            continue
        if getattr(space, "local_view", None) and not obj.local_view_get(space):
            continue
        yield obj


def top_edge(region, rv3d, obj):
    """The plane's top edge on screen, left to right: ((2D, 3D), (2D, 3D)), or None."""
    mesh, mx = obj.data, obj.matrix_world
    if len(mesh.vertices) == 4:
        points = [mx @ mesh.vertices[3].co, mx @ mesh.vertices[2].co]
    else:
        corners = [Vector(c) for c in obj.bound_box]
        z_max = max(c.z for c in corners)
        top = [c for c in corners if abs(c.z - z_max) <= 1e-6]
        if len(top) < 2:
            return None
        points = [mx @ min(top, key=lambda c: c.x), mx @ max(top, key=lambda c: c.x)]
    projected = [location_3d_to_region_2d(region, rv3d, p) for p in points]
    if None in projected:
        return None
    left, right = (projected[0], points[0]), (projected[1], points[1])
    if left[0].x > right[0].x:
        left, right = right, left
    return left, right


def faces_viewer(obj, eye: Vector, forward: Vector, perspective: bool) -> bool:
    """Back faces get no label."""
    verts = obj.data.vertices
    mx = obj.matrix_world
    a, b, c = (mx @ verts[i].co for i in range(3))
    normal = (b - a).cross(c - b)
    if normal.length < 1e-12:
        return True
    return normal.dot(eye - a) > 0 if perspective else normal.dot(-forward) > 0


def size_text(image) -> str:
    if image is None:
        return ""
    width, height = image.size[0], image.size[1]
    return f"{width} x {height} px" if width > 0 and height > 0 else ""


def _draw():
    context = bpy.context
    space = context.space_data
    if space is None or not space.overlay.show_overlays or not context.scene.mrelay_place.show_image_hud:
        return
    region, rv3d = context.region, context.region_data
    if region is None or rv3d is None:
        return
    scale = context.preferences.system.ui_scale
    font = max(1, round(13 * scale))
    blf.size(0, font)
    view = rv3d.view_matrix.inverted()
    eye, forward = view.translation, view.to_3x3() @ Vector((0.0, 0.0, -1.0))
    for obj in labelled(context):
        if not faces_viewer(obj, eye, forward, rv3d.is_perspective):
            continue
        edge = top_edge(region, rv3d, obj)
        if edge is None:
            continue
        (left, _l3), (right, _r3) = edge
        dx, dy = right.x - left.x, right.y - left.y
        length = math.hypot(dx, dy)
        if length < 20:
            continue
        ux, uy = dx / length, dy / length
        vx, vy = -uy, ux
        angle = math.atan2(dy, dx)
        pad = _PAD_PX * scale
        size = size_text(picture_image(obj))
        size_width = blf.dimensions(0, size)[0] if size else 0.0
        gap = _NAME_SIZE_GAP * scale
        if length - size_width - gap - pad < font * 5:
            size, size_width = "", 0.0
        room = length - size_width - gap - pad
        if room < font * 2:
            continue
        name = truncate(obj.name, room, lambda sample: blf.dimensions(0, sample)[0])
        blf.color(0, *_TEXT)
        blf.enable(0, blf.ROTATION)
        blf.rotation(0, angle)
        try:
            blf.position(0, left.x + vx * pad, left.y + vy * pad, 0)
            blf.draw(0, name)
            if size:
                blf.position(0, right.x + vx * pad - ux * size_width, right.y + vy * pad - uy * size_width, 0)
                blf.draw(0, size)
        finally:
            blf.disable(0, blf.ROTATION)


def register():
    global _handle
    if _handle is None:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
