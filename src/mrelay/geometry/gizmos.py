# Ported from InfHeartOS src/place_tool/gzg.py, src/place_tool/stretch_gzg.py, src/place_tool/custom_gizmo.py, src/utils/corner_handle.py, src/transform_tool/gzg.py, src/transform_tool/custom_gizmos/__init__.py, src/place_tool/utils/gz.py
# SPDX-License-Identifier: GPL-3.0-only
"""The transform tool's handles: rotate ring, raise arrow, up-axis arrows, stretch box, translate arrows.

Handles keep a constant screen size and are hover-tested on the CPU, so hovering never reads the
GPU depth buffer back. A stretch handle on top of the ring or the arrow gives way; a small box on
screen keeps only its corners, a tiny one none.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Matrix, Vector

from . import handles, modal, scene, transform_ops
from .gizmo_shapes import SHAPES

TOOL = modal.TOOL
RIM_PX = 8.0
FACE_PX = 5.0
RIM_ALPHA = 0.85
FACE = (0.97, 0.97, 0.98, 1.0)
BOX_ALPHA = 0.5
BOX_ALPHA_STRETCH = 0.9
HIDDEN_ALPHA = 0.3
FACE_DOT_PX = 6.5
FACE_DOT_CORE_PX = 2.8
EDGE_BAR_HALF_PX = 9.0
EDGE_BAR_WIDTH_PX = 7.0
_CIRCLE_STEPS = 20
_MIN_ARROW_SHARE = 0.2
_WORLD_UP = Vector((0.0, 0.0, 1.0))
# The rotate ring's arc (``gz_shape_ROTATE``): its mid radius and ends, in gizmo units and degrees.
_RING_RADIUS = 0.94
_RING_ARC = (-175.0, -5.0)
_HITS = {name: handles.ShapeHitTest(verts) for name, verts in SHAPES.items() if name in ("gz_shape_ROTATE",)}


def _tool_active(context) -> bool:
    tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
    return tool is not None and tool.idname == TOOL


def handle_color(context) -> tuple[float, float, float]:
    try:
        return tuple(context.scene.mrelay_place.gizmo_color)[:3]
    except AttributeError:
        return (0.48, 0.40, 1.0)


def world_per_pixel(context, depth: Vector) -> float:
    """World units covered by one region pixel at ``depth``; 0 behind the view."""
    region, rv3d = context.region, context.region_data
    if region is None or rv3d is None or region.width <= 0:
        return 0.0
    scale = abs(rv3d.window_matrix[0][0]) * region.width * 0.5
    if scale < 1e-12:
        return 0.0
    if not rv3d.is_perspective:
        return 1.0 / scale
    distance = -(rv3d.view_matrix @ Vector(depth)).z
    return distance / scale if distance > 1e-9 else 0.0


def at_depth(context, depth: Vector, point: Sequence[float]) -> Vector | None:
    """The world point under region ``point`` on the view plane through ``depth``."""
    region, rv3d = context.region, context.region_data
    origin = (
        location_3d_to_region_2d(region, rv3d, depth) if region is not None and rv3d is not None else None
    )
    unit = world_per_pixel(context, depth)
    if origin is None or unit <= 0.0:
        return None
    view = rv3d.view_matrix.inverted().to_3x3()
    right, up = view.col[0].normalized(), view.col[1].normalized()
    return Vector(depth) + right * ((point[0] - origin.x) * unit) + up * ((point[1] - origin.y) * unit)


def arrow_frame(context, top: Vector, up: Vector = _WORLD_UP):
    """The top centre on screen and the screen direction of ``up`` there; None when it points nowhere."""
    region, rv3d = context.region, context.region_data
    base = location_3d_to_region_2d(region, rv3d, top) if region is not None and rv3d is not None else None
    if base is None:
        return None
    step = max(world_per_pixel(context, top), 1e-6) * 20.0
    direction = up.normalized() if up.length > 1e-9 else _WORLD_UP
    ahead = location_3d_to_region_2d(region, rv3d, top + direction * step)
    if ahead is None:
        return None
    screen_up = (ahead.x - base.x, ahead.y - base.y)
    if math.hypot(*screen_up) < 20.0 * _MIN_ARROW_SHARE:
        return None
    return (base.x, base.y), screen_up


def _tris(shader, points, color) -> None:
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, "TRIS", {"pos": points}).draw(shader)


def draw_raise_arrow(context, top: Vector, up: Vector, *, highlight: bool, alpha: float) -> None:
    frame = arrow_frame(context, top, up)
    if frame is None:
        return
    _base, _tip, shaft, head = handles.raise_arrow(*frame, context.preferences.system.ui_scale)
    world = [at_depth(context, top, point) for point in (*shaft, *head)]
    if any(point is None for point in world):
        return
    gpu.state.blend_set("ALPHA")
    try:
        color = (*handle_color(context), 1.0 if highlight else alpha)
        _tris(
            gpu.shader.from_builtin("UNIFORM_COLOR"), [world[i] for i in (0, 1, 2, 0, 2, 3, 4, 5, 6)], color
        )
    finally:
        gpu.state.blend_set("NONE")


def draw_corner_square(context, center, right, up, unit, *, highlight: bool) -> None:
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    try:
        for half, color in (
            (RIM_PX, (*handle_color(context), 1.0 if highlight else RIM_ALPHA)),
            (FACE_PX, FACE),
        ):
            size = half * unit
            c = [
                center + right * (dx * size) + up * (dy * size)
                for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            _tris(shader, [c[i] for i in (0, 1, 2, 0, 2, 3)], color)
    finally:
        gpu.state.blend_set("NONE")


def draw_face_dot(context, center, right, up, unit, *, highlight: bool) -> None:
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    try:
        rim_color = (*handle_color(context), 1.0 if highlight else RIM_ALPHA)
        for radius, color in (
            (FACE_DOT_PX + (1.0 if highlight else 0.0), rim_color),
            (FACE_DOT_CORE_PX, FACE),
        ):
            rim = [
                center
                + (
                    right * math.cos(s / _CIRCLE_STEPS * math.tau)
                    + up * math.sin(s / _CIRCLE_STEPS * math.tau)
                )
                * radius
                * unit
                for s in range(_CIRCLE_STEPS)
            ]
            _tris(shader, [p for i in range(_CIRCLE_STEPS) for p in (center, rim[i], rim[i - 1])], color)
    finally:
        gpu.state.blend_set("NONE")


def _polyline(context, points, color, width) -> None:
    region = context.region
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    shader.bind()
    shader.uniform_float("viewportSize", (region.width, region.height))
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("color", color)
    batch_for_shader(shader, "LINES", {"pos": points}).draw(shader)


def draw_edge_bar(context, center: Vector, along: Vector, *, highlight: bool) -> None:
    unit = world_per_pixel(context, center)
    if context.region is None or unit <= 0.0:
        return
    scale = context.preferences.system.ui_scale
    direction = along.normalized() if along.length > 1e-9 else Vector((1.0, 0.0, 0.0))
    half = (EDGE_BAR_HALF_PX + (1.5 if highlight else 0.0)) * unit * scale
    gpu.state.blend_set("ALPHA")
    try:
        color = (*handle_color(context), 1.0 if highlight else RIM_ALPHA)
        width = (EDGE_BAR_WIDTH_PX + (1.0 if highlight else 0.0)) * scale
        _polyline(context, [center - direction * half, center + direction * half], color, width)
    finally:
        gpu.state.blend_set("NONE")


def _dashes(start: Vector, end: Vector, dash: float) -> list[Vector]:
    length = (end - start).length
    if dash <= 0.0 or length <= dash:
        return [start, end]
    points = []
    position = 0.0
    while position < length:
        points += [start.lerp(end, position / length), start.lerp(end, min(length, position + dash) / length)]
        position += dash * 2.0
    return points


def draw_box_outline(context, corners, faces_seen, *, strong: bool) -> None:
    """The 12 edges of a box; edges between two faces the view does not see are dashed and fainter."""
    if context.region is None or len(corners) != 8:
        return
    scale = context.preferences.system.ui_scale
    solid, hidden = [], []
    for axis in range(3):
        first, second = (other for other in range(3) if other != axis)
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                ends = []
                for side in (-1, 1):
                    sides = [0, 0, 0]
                    sides[axis], sides[first], sides[second] = side, s1, s2
                    ends.append(Vector(corners[handles.box_corner_index(sides)]))
                if faces_seen.get((first, s1), False) or faces_seen.get((second, s2), False):
                    solid += ends
                else:
                    unit = world_per_pixel(context, ends[0]) or world_per_pixel(context, ends[1])
                    hidden += _dashes(ends[0], ends[1], 3.0 * unit * scale)
    color = handle_color(context)
    gpu.state.blend_set("ALPHA")
    try:
        for points, alpha, width in (
            (solid, BOX_ALPHA_STRETCH if strong else BOX_ALPHA, 1.5),
            (hidden, HIDDEN_ALPHA, 1.0),
        ):
            if points:
                _polyline(context, points, (*color, alpha), width * scale)
    finally:
        gpu.state.blend_set("NONE")


# ---------------------------------------------------------------------------
# Gizmo types
# ---------------------------------------------------------------------------


class MRELAY_GT_rotate_ring(bpy.types.Gizmo):
    bl_idname = "MRELAY_GT_rotate_ring"

    def setup(self):
        if not hasattr(self, "shape"):
            self.shape = self.new_custom_shape("TRIS", SHAPES["gz_shape_ROTATE"])

    def draw(self, context):
        self.setup()
        gpu.state.blend_set("ALPHA")
        try:
            self.draw_custom_shape(self.shape)
        finally:
            gpu.state.blend_set("NONE")

    def test_select(self, context, location):
        region, rv3d = context.region, context.region_data
        if region is None or rv3d is None:
            return -1
        matrix = rv3d.perspective_matrix @ self.matrix_world
        slack = handles.HIT_SLACK_PX * context.preferences.system.ui_scale
        return 0 if _HITS["gz_shape_ROTATE"].hit(matrix, region.width, region.height, location, slack) else -1


class MRELAY_GT_raise_arrow(bpy.types.Gizmo):
    """The raise handle: a filled arrow facing the view along ``matrix_basis``'s Z axis."""

    bl_idname = "MRELAY_GT_raise_arrow"

    def _up(self) -> Vector:
        return self.matrix_basis.to_3x3() @ Vector((0.0, 0.0, 1.0))

    def draw(self, context):
        draw_raise_arrow(
            context, self.matrix_basis.translation, self._up(), highlight=self.is_highlight, alpha=self.alpha
        )

    def test_select(self, context, location):
        frame = arrow_frame(context, self.matrix_basis.translation, self._up())
        if frame is None:
            return -1
        point = (float(location[0]), float(location[1]))
        return 0 if handles.arrow_hit(point, *frame, context.preferences.system.ui_scale) else -1


class MRELAY_GT_stretch_handle(bpy.types.Gizmo):
    """A corner square, an edge bar or a face dot on the selection's box, facing the view."""

    bl_idname = "MRELAY_GT_stretch_handle"
    kind = "corner"
    along = None

    def draw(self, context):
        center = self.matrix_basis.translation
        unit = world_per_pixel(context, center) * context.preferences.system.ui_scale
        if unit <= 0.0 or context.region_data is None:
            return
        rotation = context.region_data.view_rotation
        right, up = rotation @ Vector((1.0, 0.0, 0.0)), rotation @ Vector((0.0, 1.0, 0.0))
        if self.kind == "edge" and self.along is not None:
            draw_edge_bar(context, center, self.along, highlight=self.is_highlight)
        elif self.kind == "face":
            draw_face_dot(context, center, right, up, unit, highlight=self.is_highlight)
        else:
            draw_corner_square(context, center, right, up, unit * 7.0 / 8.0, highlight=self.is_highlight)

    def test_select(self, context, location):
        region, rv3d = context.region, context.region_data
        if rv3d is None:
            return -1
        center = location_3d_to_region_2d(region, rv3d, self.matrix_basis.translation)
        if center is None:
            return -1
        direction = (1.0, 0.0)
        if self.kind == "edge" and self.along is not None:
            step = world_per_pixel(context, self.matrix_basis.translation) * 10.0
            ahead = location_3d_to_region_2d(
                region, rv3d, self.matrix_basis.translation + self.along.normalized() * step
            )
            if ahead is not None:
                direction = (ahead.x - center.x, ahead.y - center.y)
        hit = handles.stretch_hit(
            self.kind,
            (center.x, center.y),
            direction,
            (float(location[0]), float(location[1])),
            context.preferences.system.ui_scale,
        )
        return 0 if hit else -1


class MRELAY_GT_box_outline(bpy.types.Gizmo):
    """The selection's box: never selectable."""

    bl_idname = "MRELAY_GT_box_outline"
    corners = ()
    faces_seen = {}
    strong = False

    def draw(self, context):
        draw_box_outline(context, self.corners, self.faces_seen, strong=self.strong)

    def test_select(self, context, location):
        return -1


class MRELAY_GT_move_plane(bpy.types.Gizmo):
    bl_idname = "MRELAY_GT_move_plane"

    def setup(self):
        self.use_draw_offset_scale = True
        if not hasattr(self, "shape"):
            self.shape = self.new_custom_shape("TRIS", SHAPES["gz_shape_PLANE"])

    def draw(self, context):
        self.setup()
        gpu.state.blend_set("ALPHA")
        try:
            self.draw_custom_shape(self.shape)
        finally:
            gpu.state.blend_set("NONE")

    def draw_select(self, context, select_id):
        self.setup()
        self.draw_custom_shape(self.shape, select_id=select_id)


def _new(group, kind: str, context, *, scale_basis=None, color=None, alpha=None):
    settings = context.scene.mrelay_place
    gizmo = group.gizmos.new(kind)
    gizmo.scale_basis = settings.gizmo_scale if scale_basis is None else scale_basis
    gizmo.color = color if color is not None else handle_color(context)
    gizmo.color_highlight = (1.0, 1.0, 1.0) if color is None else gizmo.color
    gizmo.alpha = settings.gizmo_alpha if alpha is None else alpha
    gizmo.alpha_highlight = 1.0
    gizmo.use_draw_modal = True
    return gizmo


# ---------------------------------------------------------------------------
# The ring, the raise arrow and the up-axis arrows (place_tool/gzg.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MainHandles:
    """Where the ring and the raise arrow are on screen (region pixels) at the last redraw."""

    top: tuple[float, float]
    ring: tuple[tuple[float, float], ...]
    arrow: tuple[tuple[float, float], tuple[float, float]] | None


MAIN_HANDLES: dict[int, MainHandles] = {}


def _main_poll(context) -> bool:
    obj = context.object
    return (
        obj is not None
        and obj.mode == "OBJECT"
        and obj.select_get()
        and obj.type in scene.HAS_BBOX
        and _tool_active(context)
    )


class MRELAY_GGT_place(bpy.types.GizmoGroup):
    bl_idname = "MRELAY_GGT_place"
    bl_label = "MRelay 放置手柄"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        if _main_poll(context):
            return True
        modal.hud_hover_clear()
        return False

    def setup(self, context):
        self.ring = _new(self, MRELAY_GT_rotate_ring.bl_idname, context)
        self.ring.color_highlight = self.ring.color
        self.ring.use_tooltip = False
        self.ring.target_set_operator("mrelay.tool_rotate")
        self.arrow = _new(self, MRELAY_GT_raise_arrow.bl_idname, context)
        self.arrow.use_tooltip = False
        prop = self.arrow.target_set_operator("mrelay.tool_translate")
        prop.axis, prop.plane, prop.along_up = "Z", False, True
        self.axis_arrows = {}
        for axis, invert in product(("X", "Y", "Z"), (False, True)):
            gizmo = _new(
                self, "GIZMO_GT_arrow_3d", context, color=tuple(context.scene.mrelay_place.box_color)[:3]
            )
            gizmo.color_highlight = gizmo.color
            op = gizmo.target_set_operator("mrelay.geometry_set_place_axis")
            op.axis, op.invert_axis = axis, invert
            self.axis_arrows[(axis, invert)] = gizmo
        self.refresh(context)

    def refresh(self, context) -> None:
        settings = context.scene.mrelay_place
        obj = context.object
        axis, invert = scene.resolve_axis(context, obj)
        for key, gizmo in self.axis_arrows.items():
            gizmo.hide = not settings.setting_axis
            current = key == (axis, invert)
            base = tuple(settings.box_color)[:3]
            gizmo.color = gizmo.color_highlight = tuple(min(1.0, c * 1.3) for c in base) if current else base
        frame = self.frame(context)
        if frame is not None:
            self.ring.matrix_basis = frame
            self.arrow.matrix_basis = frame
            self.publish(context, frame)
            self.place_axis_arrows(context)
        stretching = modal.DRAGGING["stretch"]
        self.arrow.hide = settings.setting_axis or stretching
        lights_only = [o.type for o in context.selected_objects] == ["LIGHT"]
        self.ring.hide = settings.setting_axis or stretching or lights_only

    def frame(self, context) -> Matrix | None:
        """The ring and arrow stand on the selection's up face, turned onto its up axis."""
        obj = context.object
        axis, invert = scene.resolve_axis(context, obj)
        selected = [o for o in context.selected_objects if o.type in scene.HAS_BBOX]
        if not selected:
            return None
        try:
            boxes = [scene.AlignObject(o) for o in selected]
            top = (
                boxes[0].axis_center(axis, not invert)
                if len(boxes) == 1
                else scene.AlignObjects(boxes).axis_center(axis, not invert)
            )
            self.center = boxes[0].center() if len(boxes) == 1 else scene.AlignObjects(boxes).center()
        except ReferenceError:
            return None
        return Matrix.LocRotScale(top, modal.up_rotation(context, obj), Vector((1.0, 1.0, 1.0)))

    def place_axis_arrows(self, context) -> None:
        frames = modal.local_frames(context.object)
        for (axis, invert), gizmo in self.axis_arrows.items():
            q = frames[modal._UP_FRAMES[(axis, invert)]]
            gizmo.matrix_basis = Matrix.LocRotScale(self.center, q, Vector((2.0, 2.0, 2.0)))

    def publish(self, context, frame: Matrix) -> None:
        """Where the ring and the raise arrow are on screen; the stretch handles keep clear of them."""
        region, rv3d = context.region, context.region_data
        if region is None or rv3d is None:
            return
        top = frame.translation
        top_2d = location_3d_to_region_2d(region, rv3d, top)
        if top_2d is None:
            return
        prefs = context.preferences
        unit = (
            world_per_pixel(context, top)
            * prefs.system.ui_scale
            * prefs.view.gizmo_size
            * context.scene.mrelay_place.gizmo_scale
        )
        steps = 24
        arc = [
            math.radians(_RING_ARC[0] + (_RING_ARC[1] - _RING_ARC[0]) * i / steps) for i in range(steps + 1)
        ]
        ring = []
        for angle in arc:
            p = location_3d_to_region_2d(
                region, rv3d, frame @ (Vector((math.cos(angle), math.sin(angle), 0.0)) * _RING_RADIUS * unit)
            )
            if p is not None:
                ring.append((p.x, p.y))
        found = arrow_frame(context, top, frame.to_3x3() @ Vector((0.0, 0.0, 1.0)))
        arrow = handles.raise_arrow(*found, prefs.system.ui_scale)[:2] if found is not None else None
        MAIN_HANDLES[region.as_pointer()] = MainHandles((top_2d.x, top_2d.y), tuple(ring), arrow)

    def draw_prepare(self, context):
        self.refresh(context)
        self.hover(context)

    def invoke_prepare(self, context, gizmo):
        self.refresh(context)

    def hover(self, context) -> None:
        region, rv3d = context.region, context.region_data
        items = ((self.ring, "拖动旋转"), (self.arrow, "拖动升降"))
        hovered = next(((g, t) for g, t in items if g.is_highlight and not g.hide), None)
        if hovered is None or region is None or rv3d is None:
            modal.hud_hover_clear()
            return
        point = location_3d_to_region_2d(region, rv3d, hovered[0].matrix_basis.translation)
        if point is not None:
            modal.hud_hover(context, hovered[1], "Shift+拖动会先复制", (point.x, point.y))


# ---------------------------------------------------------------------------
# The stretch box (place_tool/stretch_gzg.py)
# ---------------------------------------------------------------------------

_KEYMAP_NAME = "MRelay Stretch Handles"


class MRELAY_GGT_stretch(bpy.types.GizmoGroup):
    bl_idname = "MRELAY_GGT_stretch"
    bl_label = "MRelay 拉伸手柄"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def setup_keymap(cls, keyconfig):
        """Blender's gizmo tweak with any modifier, Alt included (Alt scales about the centre)."""
        keymap = keyconfig.keymaps.new(name=_KEYMAP_NAME, space_type="EMPTY", region_type="WINDOW")
        if not keymap.keymap_items:
            keymap.keymap_items.new("gizmogroup.gizmo_tweak", "LEFTMOUSE", "CLICK_DRAG", any=True)
        return keymap

    @classmethod
    def poll(cls, context):
        obj = context.object
        if obj is None or obj.mode != "OBJECT" or not obj.select_get() or not _tool_active(context):
            return False
        return bool(transform_ops.stretchable(context))

    def setup(self, context):
        self.box = self.gizmos.new(MRELAY_GT_box_outline.bl_idname)
        self.box.use_draw_modal = True
        self.handles = []
        self.last_shown: set[int] = set()
        for handle in handles.stretch_handles():
            gizmo = self.gizmos.new(MRELAY_GT_stretch_handle.bl_idname)
            gizmo.kind = handle.kind
            gizmo.use_draw_modal = True
            gizmo.use_tooltip = False
            gizmo.target_set_operator("mrelay.tool_stretch").sides = handle.sides
            gizmo.hide = True
            self.handles.append((handle, gizmo))

    def draw_prepare(self, context):
        objects = transform_ops.stretchable(context)
        box = transform_ops.selection_box(objects) if objects else None
        region, rv3d = context.region, context.region_data
        shown: set[int] = set()
        if box is not None and region is not None and rv3d is not None:
            view = rv3d.view_matrix.inverted()
            forward = (view.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
            faces = box.faces_seen(tuple(view.translation), tuple(forward), rv3d.is_perspective)
            self.box.corners = box.corners()
            self.box.faces_seen = faces
            self.box.strong = True
            shown = self.shown(context, box, faces)
        self.last_shown = shown
        if self.box.hide != (box is None):
            self.box.hide = box is None
        for index, (_handle, gizmo) in enumerate(self.handles):
            hide = index not in shown
            if gizmo.hide != hide:
                gizmo.hide = hide
        self.hover(context)

    def shown(self, context, box, faces) -> set[int]:
        region, rv3d = context.region, context.region_data
        projected = [location_3d_to_region_2d(region, rv3d, Vector(c)) for c in self.box.corners]
        visible = [p for p in projected if p is not None]
        if not visible:
            return set()
        xs, ys = [p.x for p in visible], [p.y for p in visible]
        span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        flat = box.flat
        candidates = []
        for index, (handle, gizmo) in enumerate(self.handles):
            if not any(handles.stretched_sides(handle, flat)) or not handles.handle_visible(
                handle, faces, flat
            ):
                continue
            point = Vector(box.handle_point(handle))
            gizmo.matrix_basis = Matrix.Translation(point)
            if handle.kind == "edge":
                gizmo.along = Vector(box.axes[next(a for a in range(3) if not handle.sides[a])])
            screen = location_3d_to_region_2d(region, rv3d, point)
            if screen is not None:
                candidates.append((index, handle.kind, (screen.x, screen.y)))
        scale = context.preferences.system.ui_scale
        main = MAIN_HANDLES.get(region.as_pointer()) if not modal.DRAGGING["stretch"] else None
        if main is not None:
            candidates = handles.beside_main_handles(
                candidates, main.top, main.ring, main.arrow, scale=scale, held=self.last_shown
            )
        return set(handles.keep_stretch_handles(candidates, span, scale=scale, held=self.last_shown))

    def hover(self, context) -> None:
        region, rv3d = context.region, context.region_data
        hovered = next(((h, g) for h, g in self.handles if g.is_highlight and not g.hide), None)
        if hovered is None or region is None or rv3d is None:
            return
        point = location_3d_to_region_2d(region, rv3d, hovered[1].matrix_basis.translation)
        if point is None:
            return
        even = context.scene.mrelay_place.corner_drag != "FREE"
        corner = hovered[0].kind == "corner"
        hint = "Shift 自由拉伸 · Alt 以中心缩放" if corner and even else "Shift 等比 · Alt 以中心缩放"
        modal.hud_hover(context, handles.stretch_title(hovered[0], even), hint, (point.x, point.y))


# ---------------------------------------------------------------------------
# Translate arrows, planes and the view dial (transform_tool/gzg.py)
# ---------------------------------------------------------------------------


def _axis_color(context, axis: str):
    ui = context.preferences.themes[0].user_interface
    return tuple({"X": ui.axis_x, "Y": ui.axis_y, "Z": ui.axis_z}[axis][:3])


def _axis_frame(axis: str) -> Matrix:
    """World frames whose +Z points along X, Y or Z."""
    if axis == "X":
        return Euler((0.0, math.radians(90), 0.0)).to_matrix().to_4x4()
    if axis == "Y":
        return Euler((math.radians(-90), 0.0, 0.0)).to_matrix().to_4x4()
    return Matrix.Identity(4)


class MRELAY_GGT_transform(bpy.types.GizmoGroup):
    bl_idname = "MRELAY_GGT_transform"
    bl_label = "MRelay 变换手柄"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        if obj is None or not context.selected_objects or obj.mode not in {"OBJECT", "EDIT"}:
            return False
        tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
        if tool is None or tool.idname != TOOL:
            return False
        return context.scene.mrelay_place.gizmo_show

    def setup(self, context):
        settings = context.scene.mrelay_place
        self.dial = _new(self, "GIZMO_GT_dial_3d", context, scale_basis=0.2, color=(0.9, 0.9, 0.9))
        self.dial.line_width = 2
        op = self.dial.target_set_operator("mrelay.tool_translate")
        op.axis, op.plane = "VIEW", False
        self.arrows, self.planes = {}, {}
        for axis in ("X", "Y", "Z"):
            arrow = _new(
                self, "GIZMO_GT_arrow_3d", context, scale_basis=1.0, color=_axis_color(context, axis)
            )
            arrow.line_width = 2
            arrow.length = 0.8
            op = arrow.target_set_operator("mrelay.tool_translate")
            op.axis, op.plane = axis, False
            self.arrows[axis] = arrow
            plane = _new(
                self,
                MRELAY_GT_move_plane.bl_idname,
                context,
                scale_basis=0.28,
                color=_axis_color(context, axis),
            )
            op = plane.target_set_operator("mrelay.tool_translate")
            op.axis, op.plane = axis, True
            self.planes[axis] = plane
        del settings

    def draw_prepare(self, context):
        if context.region_data is None:
            return
        rv3d = context.region_data
        location = self.position(context)
        distance = rv3d.view_distance * 0.2 * 0.15
        for axis, arrow in self.arrows.items():
            arrow.matrix_basis = Matrix.Translation(location) @ _axis_frame(axis)
            arrow.matrix_offset = Matrix.Translation((0.0, 0.0, distance))
        offsets = {"X": (-2.0, 2.0), "Y": (2.0, -2.0), "Z": (-2.0, 2.0)}
        for axis, plane in self.planes.items():
            plane.matrix_basis = Matrix.Translation(location) @ _axis_frame(axis)
            plane.matrix_offset = Matrix.Translation((*offsets[axis], 0.0))
        self.dial.matrix_basis = Matrix.LocRotScale(location, rv3d.view_rotation, Vector((1.0, 1.0, 1.0)))
        self.fade(context)

    @staticmethod
    def position(context) -> Vector:
        if context.mode == "EDIT_MESH":
            objects = context.objects_in_mode_unique_data
            points = [o.matrix_world @ v.co for o in objects for v in o.data.vertices if v.select]
            if points:
                return sum(points, Vector()) / len(points)
        objects = context.selected_objects
        return sum((o.matrix_world.translation for o in objects), Vector()) / max(1, len(objects))

    def fade(self, context) -> None:
        """Handles seen end-on fade out, then hide, as the original's variable opacity."""
        settings = context.scene.mrelay_place
        alpha = settings.gizmo_alpha
        region, rv3d = context.region, context.region_data
        if context.scene.transform_orientation_slots[0].type == "VIEW":
            for axis, gizmo in self.planes.items():
                gizmo.hide, gizmo.alpha = axis != "Z", alpha
            for axis, gizmo in self.arrows.items():
                gizmo.hide, gizmo.alpha = axis == "Z", alpha
            return
        for axis, gizmo in self.arrows.items():
            base = gizmo.matrix_basis
            a = location_3d_to_region_2d(region, rv3d, base @ Vector())
            b = location_3d_to_region_2d(region, rv3d, base @ Vector((0.0, 0.0, rv3d.view_distance * 0.1)))
            if a is None or b is None:
                continue
            length = (a - b).length
            gizmo.hide = length < 10
            gizmo.alpha = alpha * (length - 10) / 10 if length < 20 and settings.gizmo_alpha_vary else alpha
            for other in {"X", "Y", "Z"} - {axis}:
                self.planes[other].hide = gizmo.hide
                self.planes[other].alpha = gizmo.alpha


# ---------------------------------------------------------------------------
# Locked object and group hover (studio/gui/scene_lock_hover.py)
# ---------------------------------------------------------------------------

HOVER_CHECK_INTERVAL = 0.08
_HOVER: dict = {"time": 0.0, "location": None, "target": "", "kind": "", "area": 0}


def hover_target(context, location) -> tuple[str, str]:
    """The locked object or the unselected group under region ``location``: (name, "locked" | "group")."""
    from . import grouping

    origin, direction = scene.mouse_ray(context, location)
    first, under = scene.sweep(context, origin, direction)
    if first is not None and grouping.is_locked(first):
        return grouping.locked_top(first).name, "locked"
    if under is not None:
        unit = grouping.selection_unit(under, grouping.entered_group(context.view_layer.objects))
        if grouping.is_group(unit) and not unit.select_get():
            return unit.name, "group"
    return "", ""


def hover_edges(obj) -> list[Vector]:
    """The box around a locked object or a group (all its parts), in LINES order."""
    parts = [p for p in (obj, *obj.children_recursive) if p.type in scene.HAS_BBOX] or [obj]
    points = [p.matrix_world @ Vector(c) for p in parts for c in p.bound_box]
    if not points:
        return []
    box = handles.box_from_points([tuple(p) for p in points], handles.WORLD_AXES)
    return [Vector(p) for a, b in box.edges() for p in (a, b)]


class MRELAY_GT_hover_probe(bpy.types.Gizmo):
    """Never selectable: reads where the pointer rests and outlines the locked object or group under it."""

    bl_idname = "MRELAY_GT_hover_probe"

    def test_select(self, context, location):
        now = time.monotonic()
        area = context.area.as_pointer() if context.area else 0
        if now - _HOVER["time"] >= HOVER_CHECK_INTERVAL or _HOVER["area"] != area:
            _HOVER.update(time=now, area=area, location=(float(location[0]), float(location[1])))
            try:
                name, kind = hover_target(context, location)
            except (ReferenceError, RuntimeError):
                name, kind = "", ""
            if (name, kind) != (_HOVER["target"], _HOVER["kind"]):
                _HOVER.update(target=name, kind=kind)
                if context.area is not None:
                    context.area.tag_redraw()
        return -1

    def draw(self, context):
        target = _HOVER["target"]
        obj = context.view_layer.objects.get(target) if target else None
        if obj is None or context.region is None:
            return
        points = hover_edges(obj)
        dashed = []
        for a, b in zip(points[0::2], points[1::2]):
            dashed += _dashes(a, b, 4.0 * (world_per_pixel(context, a) or 0.01))
        color = (1.0, 0.78, 0.3, 0.9) if _HOVER["kind"] == "locked" else (*handle_color(context), 0.9)
        gpu.state.blend_set("ALPHA")
        try:
            if dashed:
                _polyline(context, dashed, color, 1.5 * context.preferences.system.ui_scale)
        finally:
            gpu.state.blend_set("NONE")


class MRELAY_GGT_hover(bpy.types.GizmoGroup):
    bl_idname = "MRELAY_GGT_hover"
    bl_label = "MRelay 锁定与组提示"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        if context.mode == "OBJECT" and _tool_active(context):
            return True
        _HOVER.update(target="", kind="")
        return False

    def setup(self, context):
        self.probe = self.gizmos.new(MRELAY_GT_hover_probe.bl_idname)
        self.probe.use_draw_modal = False

    def draw_prepare(self, context):
        title = modal.HUD["title"]
        ours = title.endswith("已锁定") or title.startswith("组 · ")
        obj = context.view_layer.objects.get(_HOVER["target"]) if _HOVER["target"] else None
        if obj is None or _HOVER["location"] is None:
            if modal.HUD["owner"] == "hover" and ours:
                modal.hud_hover_clear()
            return
        if _HOVER["kind"] == "locked":
            modal.hud_hover(
                context, f"「{obj.name}」已锁定", "右键它即可解锁 · 在这里拖动即框选", _HOVER["location"]
            )
        else:
            parts = len(obj.children_recursive)
            modal.hud_hover(context, f"组 · {obj.name} · {parts} 个部件", "双击 进组", _HOVER["location"])


types = (
    MRELAY_GT_rotate_ring,
    MRELAY_GT_raise_arrow,
    MRELAY_GT_stretch_handle,
    MRELAY_GT_box_outline,
    MRELAY_GT_move_plane,
    MRELAY_GT_hover_probe,
)
groups = (MRELAY_GGT_place, MRELAY_GGT_stretch, MRELAY_GGT_transform, MRELAY_GGT_hover)


def register():
    for cls in (*types, *groups):
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed((*types, *groups)):
        bpy.utils.unregister_class(cls)
