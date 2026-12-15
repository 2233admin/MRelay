# Ported from InfHeartOS src/place_tool/op.py, src/place_tool/stretch.py, src/place_tool/tool.py, src/place_tool/draw_bbox.py, src/transform_tool/op.py, src/transform_tool/mouse_modal.py, src/transform_tool/object_lock.py, src/utils/get_gz_matrix.py
# SPDX-License-Identifier: GPL-3.0-only
"""The transform tool's interactive drags: move (slide or place), rotate, scale, stretch, translate.

Each drag is a small state object (``MoveDrag``, ``StretchDrag``) fed with rays and pixel offsets, and
an operator that turns events into those calls, draws the overlay and names the keys in the status bar.
A drag is one undo step; Esc or a right-click puts everything back.
"""

from __future__ import annotations

import contextlib
import math
import time
from math import radians
from types import SimpleNamespace

import blf
import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_origin_3d, region_2d_to_vector_3d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector

from . import grouping, handles, placement, scene, transform_ops
from .placement import SURFACE_BOARD, SURFACE_GROUND

TOOL = "mrelay.transform"
SCATTER_TOOL = "mrelay.scatter"
_MODIFIER_KEYS = frozenset({"LEFT_CTRL", "RIGHT_CTRL", "LEFT_SHIFT", "RIGHT_SHIFT", "LEFT_ALT", "RIGHT_ALT"})

# ---------------------------------------------------------------------------
# Caption beside the pointer (the original's scene HUD), drawn by one handler
# ---------------------------------------------------------------------------

HUD: dict = {
    "area": 0,
    "title": "",
    "badge": "",
    "detail": "",
    "pointer": None,
    "tone": "neutral",
    "owner": "",
}
_hud_handle = None


def _draw_hud():
    context = bpy.context
    area = context.area
    if not HUD["title"] or area is None or area.as_pointer() != HUD["area"] or HUD["pointer"] is None:
        return
    region = context.region
    x, y = HUD["pointer"][0] - region.x + 18, HUD["pointer"][1] - region.y - 30
    scale = context.preferences.system.ui_scale
    size = round(13 * scale)
    lines = [(HUD["title"] + (f"  ·  {HUD['badge']}" if HUD["badge"] else ""), size, (1.0, 1.0, 1.0, 0.95))]
    if HUD["detail"]:
        lines.append((HUD["detail"], round(11 * scale), (0.85, 0.87, 0.92, 0.85)))
    widths = []
    for text, font, _color in lines:
        blf.size(0, font)
        widths.append(blf.dimensions(0, text)[0])
    pad, gap = 7 * scale, 5 * scale
    height = sum(font for _t, font, _c in lines) + gap * (len(lines) - 1) + pad * 2
    width = max(widths) + pad * 2
    top = y + size + pad
    accent = {"accent": (0.48, 0.4, 1.0, 0.92), "danger": (0.85, 0.25, 0.22, 0.92)}.get(
        HUD["tone"], (0.1, 0.1, 0.12, 0.82)
    )
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    old = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        quad = [(x, top - height), (x + width, top - height), (x + width, top), (x, top)]
        shader.bind()
        shader.uniform_float("color", accent)
        batch_for_shader(shader, "TRIS", {"pos": [quad[i] for i in (0, 1, 2, 0, 2, 3)]}).draw(shader)
        cursor = top - pad
        for text, font, color in lines:
            cursor -= font
            blf.size(0, font)
            blf.color(0, *color)
            blf.position(0, x + pad, cursor + font * 0.15, 0)
            blf.draw(0, text)
            cursor -= gap
    finally:
        gpu.state.blend_set(old)


def hud_show(
    context, event, title: str, *, badge: str = "", detail: str = "", keys: str = "", tone="neutral"
):
    global _hud_handle
    if _hud_handle is None:
        _hud_handle = bpy.types.SpaceView3D.draw_handler_add(_draw_hud, (), "WINDOW", "POST_PIXEL")
    HUD.update(
        owner="drag",
        area=context.area.as_pointer() if context.area else 0,
        title=title,
        badge=badge,
        detail=detail,
        tone=tone,
        pointer=(event.mouse_x, event.mouse_y) if event is not None else HUD["pointer"],
    )
    if keys and context.workspace is not None:
        context.workspace.status_text_set(keys)
    if context.area is not None:
        context.area.tag_redraw()


def hud_hover(context, title: str, detail: str, point) -> None:
    """A handle's hover caption beside it (region ``point``); a running drag's caption wins."""
    global _hud_handle
    if HUD["owner"] == "drag" and HUD["title"]:
        return
    if _hud_handle is None:
        _hud_handle = bpy.types.SpaceView3D.draw_handler_add(_draw_hud, (), "WINDOW", "POST_PIXEL")
    region = context.region
    HUD.update(
        owner="hover",
        area=context.area.as_pointer(),
        title=title,
        badge="",
        detail=detail,
        tone="neutral",
        pointer=(region.x + point[0], region.y + point[1]),
    )


def hud_hover_clear() -> None:
    if HUD["owner"] == "hover":
        HUD.update(title="", pointer=None, owner="")


def hud_clear(context) -> None:
    global _hud_handle
    HUD.update(title="", pointer=None, owner="")
    if _hud_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_hud_handle, "WINDOW")
        _hud_handle = None
    if context.workspace is not None:
        context.workspace.status_text_set(None)
    if context.area is not None:
        context.area.tag_redraw()


# ---------------------------------------------------------------------------
# Frames the handles stand on (utils/get_gz_matrix.py)
# ---------------------------------------------------------------------------

_UP_FRAMES = {
    ("X", False): 0,
    ("Y", False): 1,
    ("Z", False): 2,
    ("X", True): 3,
    ("Y", True): 4,
    ("Z", True): 5,
}


def local_frames(obj) -> tuple[Quaternion, ...]:
    """Six frames whose +Z points along the object's ±X, ±Y, ±Z (the arrows that set the up axis)."""
    rot = obj.matrix_world.decompose()[1]
    return (
        rot @ Quaternion((0.0, 1.0, 0.0), radians(90)),
        rot @ Quaternion((1.0, 0.0, 0.0), radians(-90)),
        rot @ Quaternion((0.0, 0.0, 1.0), radians(-90)),
        rot @ Quaternion((0.0, 1.0, 0.0), radians(-90)),
        rot @ Quaternion((1.0, 0.0, 0.0), radians(90)) @ Quaternion((0.0, 0.0, 1.0), radians(0.0)),
        rot @ Quaternion((0.0, 1.0, 0), radians(-180)),
    )


def up_rotation(context, obj) -> Quaternion:
    """The turn taking +Z to the up axis placing uses for ``obj``: the ring, raise arrow and raise drag stand on it."""
    axis, invert = scene.resolve_axis(context, obj)
    return local_frames(obj)[_UP_FRAMES[(axis, bool(invert))]]


# ---------------------------------------------------------------------------
# Move: slide at the current height, or place on the surface under the pointer
# ---------------------------------------------------------------------------


class MoveDrag:
    """The move drag's state. ``slide`` keeps the height; ``place`` rests on the surface under the pointer."""

    def __init__(self, context, *, magnet: bool = False):
        self.context = context
        self.settings = context.scene.mrelay_place
        self.axis, self.invert = scene.resolve_axis(context)
        self.selected = [o for o in context.selected_objects if o.type in scene.HAS_BBOX] or [context.object]
        self.movers = scene.rigid_movers(context)
        self.start = {obj: obj.matrix_world.copy() for obj in self.movers}
        boxes = [scene.AlignObject(o) for o in self.selected if o.type in scene.HAS_BBOX]
        if len(boxes) == 1:
            self.bottom = boxes[0].axis_center(self.axis, self.invert)
            points = boxes[0].corners()
        elif boxes:
            shared = scene.AlignObjects(boxes)
            self.bottom = shared.axis_center(self.axis, self.invert)
            points = shared.corners()
        else:
            self.bottom = context.object.matrix_world.translation.copy()
            points = [self.bottom.copy()]
        self.box_points = points
        _loc, quat, _sca = context.object.matrix_world.decompose()
        self.locked_rotation = quat.to_matrix().to_4x4()
        self.pivot = Matrix.Translation(self.bottom) @ self.locked_rotation
        inverse = self.pivot.inverted_safe()
        self._box_local = [inverse @ p for p in self.box_points]
        self.magnet = magnet
        self.mode = ""
        self.rotate = 0.0
        self.z_offset = 0.0
        self.turned = 0.0
        self.raise_mode = False
        self.align_flip = False
        self.height = 0.0
        self.level = False
        self.lift = 0.0
        self.contact = None
        self.contact_normal = Vector((0.0, 0.0, 1.0))
        self.contact_shadow = False
        self.drop_from = None
        self.pointer_hit = None
        self.follows = False
        self.surface = SURFACE_GROUND
        self.surface_name = ""
        self.overlap = ""

    @property
    def box_points(self) -> list[Vector]:
        """The selection's box where it is now: it moves rigidly with the pivot."""
        return [self.pivot @ p for p in self._box_local] if hasattr(self, "_box_local") else self._points

    @box_points.setter
    def box_points(self, points) -> None:
        self._points = points

    # Modes --------------------------------------------------------------

    def wanted(self, ctrl: bool) -> str:
        return "place" if ctrl != self.magnet else "slide"

    def enter(self, mode: str, origin: Vector, direction: Vector, view: Vector) -> None:
        """Start sliding or placing from where the selection is now, so switching never jumps."""
        self.mode = mode
        self.bases = {obj: obj.matrix_world.copy() for obj in self.movers}
        self.pivot_base = self.pivot.copy()
        self.contact_shadow = mode == "slide"
        if mode == "place":
            self.drop_from = None
            if self.settings.orient == "NORMAL":
                rotation = tuple(tuple(row) for row in self.pivot.to_3x3().normalized())
                self.rotate = placement.current_yaw(rotation, self.axis, self.invert)
            return
        normal = Vector(placement.slide_normal(tuple(view)))
        self.level = abs(view.z) < placement.LEVEL_SINE
        point = self.pivot.translation.copy()
        grab = placement.ray_plane(tuple(origin), tuple(direction), tuple(point), tuple(normal))
        self.slide_plane = (point, normal, Vector(grab) if grab else None)
        self.lift = 0.0
        self.slide_contact()

    def slide_to(self, origin: Vector, direction: Vector) -> None:
        """Move the selection with the pointer in the slide plane, keeping its height and turn."""
        point, normal, grab = self.slide_plane
        hit = placement.ray_plane(tuple(origin), tuple(direction), tuple(point), tuple(normal))
        if hit is None:
            return
        if grab is None:
            self.slide_plane = (point, normal, Vector(hit))
            return
        shift = Matrix.Translation(Vector(hit) - grab + Vector((0.0, 0.0, self.lift)))
        for obj, base in self.bases.items():
            obj.matrix_world = shift @ base
        self.pivot = shift @ self.pivot_base
        if self.settings.ground_place:
            lift = scene.clamp_to_ground(self.context, self.movers)
            if lift:
                self.pivot.translation.z += lift
        self.context.view_layer.update()
        self.slide_contact()

    def slide_contact(self) -> None:
        """The overlay's shadow ring: the first surface straight below the selection."""
        pivot = self.pivot.translation.copy()
        with scene.hidden(self.selected):
            floor = scene.floor_below(self.context, pivot)
        below = Vector((pivot.x, pivot.y, floor.z if floor is not None else min(pivot.z, 0.0)))
        self.contact, self.contact_normal = below, Vector((0.0, 0.0, 1.0))
        self.follows, self.pointer_hit = False, None
        self.height = max(0.0, pivot.z - below.z)
        self.drop_from = pivot if self.height > 0.005 else None

    def _steps(self):
        return self.settings.offset_steps() if self.raise_mode else self.settings.angle_steps()

    def wheel(self, up: bool, shift: bool, alt: bool) -> None:
        """Wheel turns the selection about its up axis; D with the wheel raises it; Shift+Alt snaps to 90°."""
        if self.mode == "slide":
            value = placement.wheel_step(
                raise_mode=self.raise_mode, shift=shift, alt=alt, wheel_up=up, steps=self._steps()
            )
            if self.raise_mode:
                self.lift += value
                return
            axis = (
                self.pivot.to_3x3().normalized() @ Vector(placement.axis_vector(self.axis, self.invert))
            ).normalized()
            rotation = Matrix.Rotation(value, 4, axis)
            now, start = self.pivot.translation.copy(), self.pivot_base.translation.copy()
            turn_now = Matrix.Translation(now) @ rotation @ Matrix.Translation(-now)
            turn_start = Matrix.Translation(start) @ rotation @ Matrix.Translation(-start)
            for obj in list(self.bases):
                obj.matrix_world = turn_now @ obj.matrix_world
                self.bases[obj] = turn_start @ self.bases[obj]
            self.pivot = turn_now @ self.pivot
            self.pivot_base = turn_start @ self.pivot_base
            self.turned += value
            self.context.view_layer.update()
            return
        if not self.raise_mode and shift and alt:
            before = self.rotate
            self.rotate = placement.snap_quarter_turn(self.rotate, up)
            self.turned += self.rotate - before
            return
        value = placement.wheel_step(
            raise_mode=self.raise_mode, shift=shift, alt=alt, wheel_up=up, steps=self._steps()
        )
        if self.raise_mode:
            self.z_offset += value
        else:
            self.rotate += value
            self.turned += value

    # Placing ----------------------------------------------------------------

    def pivot_matrix(self, location: Vector, normal: Vector) -> Matrix:
        index = scene.AXIS_INDEX[self.axis]
        offset = Vector((0.0, 0.0, 0.0))
        offset[index] = self.z_offset * (-1 if self.invert else 1)
        if self.settings.orient != "NORMAL":
            return Matrix.Translation(location) @ self.locked_rotation @ Matrix.Translation(offset)
        rotation = Matrix(placement.up_frame(self.axis, self.invert, tuple(normal), self.rotate))
        return Matrix.Translation(location) @ rotation.to_4x4() @ Matrix.Translation(offset)

    def rest(self, origin: Vector, direction: Vector) -> placement.Rest:
        """Where the selection rests for this pointer ray (the selection hidden)."""
        found = scene.cast(self.context, origin, direction)
        direction = direction.normalized()
        if found is None:
            ground = placement.ground_point(tuple(origin), tuple(direction))
            location = Vector(ground) if ground else origin + direction * 10.0
            self.follows, self.surface, self.surface_name = False, SURFACE_GROUND, ""
            return placement.Rest(tuple(location), placement.UP, False, SURFACE_GROUND)
        location, normal, obj = found
        target = obj.original if obj is not None else None
        kind = scene.surface_kind(target)
        follows = placement.follows_surface(self.settings.align_mode, kind, flipped=self.align_flip)
        ray = (location - origin).normalized()
        floor = None
        if kind == SURFACE_BOARD and not follows:
            front = Vector(placement.facing_normal(tuple(normal), tuple(ray)))
            found_floor = scene.floor_below(self.context, location + front * placement.BOARD_CLEARANCE * 2)
            floor = tuple(found_floor) if found_floor is not None else None
        rest = placement.resolve_rest(kind, follows, tuple(location), tuple(normal), tuple(ray), floor=floor)
        self.follows, self.surface = rest.follows, rest.kind
        self.surface_name = target.name if target is not None else ""
        self.pointer_hit = location.copy() if rest.push is not None else None
        return rest

    def place_at(self, origin: Vector, direction: Vector) -> None:
        with scene.hidden(self.selected):
            rest = self.rest(origin, direction)
        location = Vector(rest.location)
        if rest.push is not None:
            push = Vector(rest.push)
            location = location + push * (
                placement.half_depth([tuple(p) for p in self.box_points], rest.push)
                + placement.BOARD_CLEARANCE
            )
        self.contact, self.contact_normal = location.copy(), Vector(rest.normal)
        before = {obj: obj.matrix_world.copy() for obj in self.movers}
        new = self.pivot_matrix(location, Vector(rest.normal))
        delta = new @ self.pivot.inverted_safe()
        for obj in self.movers:
            obj.matrix_world = delta @ obj.matrix_world
        pivot = new
        if self.settings.ground_place:
            lift = scene.clamp_to_ground(self.context, self.movers)
            if lift:
                pivot.translation.z += lift
        self.context.view_layer.update()
        if self.settings.coll_stop:
            self.overlap = scene.overlaps(
                self.selected,
                self.context,
                self.settings.other_bbox_calc_mode,
                self.settings.build_other_inst,
            )
            if self.overlap:
                for obj, matrix in before.items():
                    obj.matrix_world = matrix
                self.context.view_layer.update()
                return
        self.pivot = pivot

    def reset(self) -> None:
        self.rotate = 0.0
        self.z_offset = 0.0
        self.turned = 0.0

    def cancel(self) -> None:
        for obj, matrix in self.start.items():
            obj.matrix_world = matrix
        self.context.view_layer.update()

    def caption(self) -> placement.Caption:
        if self.mode == "slide":
            return placement.move_caption(self.height, self.turned, level=self.level)
        return placement.placement_caption(
            self.surface,
            self.surface_name,
            self.follows,
            board_front=self.pointer_hit is not None,
            board_mode=False,
            flipped=self.align_flip,
            rotation=self.turned,
            offset=self.z_offset,
            above_ground=self.settings.ground_place,
        )


def _ray(context, event) -> tuple[Vector, Vector, Vector]:
    region, rv3d = context.region, context.region_data
    coord = (event.mouse_region_x, event.mouse_region_y)
    return (
        region_2d_to_origin_3d(region, rv3d, coord),
        region_2d_to_vector_3d(region, rv3d, coord),
        rv3d.view_rotation @ Vector((0.0, 0.0, -1.0)),
    )


def _view3d_poll(context) -> bool:
    return (
        context.mode == "OBJECT"
        and context.area is not None
        and context.area.type == "VIEW_3D"
        and context.object is not None
        and context.object.select_get()
    )


class _DuplicateFirst:
    """Shift or Alt duplicates the selection before a drag; cancelling removes the copies."""

    def duplicate_first(self, context, event) -> None:
        self.copies = {}
        self.copy_sources = (tuple(context.selected_objects), context.object)
        if event.shift or event.alt:
            self.copies = scene.duplicate(
                context, list(context.selected_objects), context.scene.mrelay_place.duplicate
            )
            scene.swap_selection_to_copies(context, self.copies)
            context.view_layer.update()

    def remove_copies(self, context) -> bool:
        if not self.copies:
            return False
        sources, active = self.copy_sources
        for copy in self.copies.values():
            bpy.data.objects.remove(copy, do_unlink=True)
        for obj in sources:
            obj.select_set(True)
        context.view_layer.objects.active = active
        return True


def _overlay_points(points) -> list[tuple[Vector, Vector]]:
    return [(Vector(a), Vector(b)) for a, b in handles.box_edges([tuple(p) for p in points])]


def draw_drag(op) -> None:
    """The dragged selection's faint box, and for a move the contact ring and its guides."""
    context = bpy.context
    drag = getattr(op, "drag", None)
    region, rv3d = context.region, context.region_data
    if drag is None or region is None or rv3d is None:
        return
    try:
        settings = context.scene.mrelay_place
        color = tuple(settings.box_color)
        width = settings.box_width
        points = getattr(drag, "box_points", None)
        if not points:
            return
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        fill = gpu.shader.from_builtin("UNIFORM_COLOR")

        def project(point):
            p = location_3d_to_region_2d(region, rv3d, point)
            return None if p is None else (p.x, p.y)

        def lines(pts, rgba, line_width):
            pts = [p for p in pts if p is not None]
            if len(pts) < 2:
                return
            shader.bind()
            shader.uniform_float("viewportSize", (region.width, region.height))
            shader.uniform_float("color", rgba)
            shader.uniform_float("lineWidth", line_width)
            batch_for_shader(shader, "LINES", {"pos": [(x, y, 0.0) for x, y in pts]}).draw(shader)

        def loop(pts, rgba, line_width):
            lines([p for i, a in enumerate(pts) for p in (a, pts[(i + 1) % len(pts)])], rgba, line_width)

        def disc(center, pts, rgba):
            fill.bind()
            fill.uniform_float("color", rgba)
            tris = [p for i, a in enumerate(pts) for p in (center, a, pts[(i + 1) % len(pts)])]
            batch_for_shader(fill, "TRIS", {"pos": tris}).draw(fill)

        old = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")
        try:
            alert = bool(getattr(drag, "overlap", "")) and settings.box_alert
            flat = [project(p) for edge in _overlay_points(points) for p in edge]
            if None not in flat:
                box = (1.0, 0.0, 0.0, 1.0) if alert else (*color[:3], color[3] * 0.35)
                lines(flat, box, max(1.0, width * 0.6))
            contact = getattr(drag, "contact", None)
            if contact is None:
                return
            normal = drag.contact_normal
            radius = handles.footprint_radius([tuple(p) for p in points], tuple(normal))
            ring = [project(Vector(p)) for p in handles.ring_points(tuple(contact), tuple(normal), radius)]
            center = project(contact)
            if None in ring or center is None:
                return
            if drag.contact_shadow:
                disc(center, ring, (1.0, 1.0, 1.0, 0.09))
                loop(ring, (1.0, 1.0, 1.0, 0.6), max(1.0, width * 0.75))
                if drag.drop_from is not None:
                    top = project(drag.drop_from)
                    if top is not None:
                        lines(handles.dash_segments(top, center), (1.0, 1.0, 1.0, 0.7), 1.2)
                return
            disc(center, ring, (*color[:3], 0.18))
            loop(ring, (*color[:3], 0.95), width)
            if drag.follows:
                tip = project(contact + normal.normalized() * radius * 1.6)
                if tip is not None:
                    lines(handles.dash_segments(center, tip), (*color[:3], 0.9), 1.5)
            if drag.pointer_hit is not None:
                point = project(drag.pointer_hit)
                if point is not None:
                    mark = [
                        (
                            point[0] + 4 * math.cos(a * math.tau / 16),
                            point[1] + 4 * math.sin(a * math.tau / 16),
                        )
                        for a in range(16)
                    ]
                    loop(mark, (*color[:3], 0.95), 1.5)
                    lines(handles.dash_segments(point, center), (*color[:3], 0.8), 1.2)
        finally:
            gpu.state.blend_set(old)
    except ReferenceError:
        pass


class _Overlay:
    def add_overlay(self, context, cursor: str) -> None:
        space = context.space_data
        self._outline = space.overlay.show_outline_selected
        space.overlay.show_outline_selected = False
        self._draw = bpy.types.SpaceView3D.draw_handler_add(draw_drag, (self,), "WINDOW", "POST_PIXEL")
        context.window.cursor_modal_set(cursor)
        context.window_manager.modal_handler_add(self)

    def remove_overlay(self, context) -> None:
        if getattr(self, "_draw", None) is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._draw, "WINDOW")
            self._draw = None
        with contextlib.suppress(AttributeError, ReferenceError):
            context.space_data.overlay.show_outline_selected = self._outline
        context.window.cursor_modal_restore()
        hud_clear(context)


class MRELAY_OT_tool_move(_DuplicateFirst, _Overlay, bpy.types.Operator):
    """移动：保持当前高度滑动；按住 Ctrl 放到光标下的表面上"""

    bl_idname = "mrelay.tool_move"
    bl_label = "移动"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _view3d_poll(context)

    def invoke(self, context, event):
        self.duplicate_first(context, event)
        settings = context.scene.mrelay_place
        self.drag = MoveDrag(context, magnet=settings.snap_surface)
        self.drag.enter(self.drag.wanted(event.ctrl), *_ray(context, event))
        self.add_overlay(context, "SCROLL_XY")
        self.publish(context, event)
        return {"RUNNING_MODAL"}

    def publish(self, context, event) -> None:
        caption = self.drag.caption()
        keys = placement.move_keys(place=self.drag.mode == "place", magnet=self.drag.magnet)
        tone = "accent" if self.drag.follows else "neutral"
        hud_show(
            context, event, caption.title, badge=caption.badge, detail=caption.detail, keys=keys, tone=tone
        )

    def modal(self, context, event):
        drag = self.drag
        if any(not _alive(obj) for obj in drag.start):
            self.remove_overlay(context)
            return {"FINISHED"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            if not self.remove_copies(context):
                drag.cancel()
            self.remove_overlay(context)
            return {"CANCELLED"}
        ctrl = event.value != "RELEASE" if event.type in {"LEFT_CTRL", "RIGHT_CTRL"} else event.ctrl
        mode = drag.wanted(ctrl)
        if mode != drag.mode:
            drag.enter(mode, *_ray(context, event))
        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            drag.wheel(event.type == "WHEELUPMOUSE", event.shift, event.alt)
        elif event.type == "D":
            drag.raise_mode = event.value != "RELEASE"
        if event.value == "RELEASE":
            if event.type == "C":
                drag.align_flip = not drag.align_flip
            elif event.type == "G":
                context.scene.mrelay_place.ground_place = not context.scene.mrelay_place.ground_place
            elif event.type == "R" and drag.mode == "place":
                drag.reset()
            elif event.type == "Z":
                drag.z_offset = 0.0
        if (
            event.type
            in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "R", "Z", "D", "C", "G"}
            | _MODIFIER_KEYS
        ):
            origin, direction, _view = _ray(context, event)
            if drag.mode == "place":
                drag.place_at(origin, direction)
            else:
                drag.slide_to(origin, direction)
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.remove_overlay(context)
            return {"FINISHED"}
        self.publish(context, event)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self.remove_overlay(context)


def _alive(obj) -> bool:
    try:
        return bool(obj.name)
    except ReferenceError:
        return False


class _Amount(_DuplicateFirst, _Overlay):
    """A rotate or scale drag: the selection's box shows, the amount follows the pointer."""

    def start(self, context, event) -> None:
        self.duplicate_first(context, event)
        self.movers = scene.rigid_movers(context)
        self.starts = {obj: obj.matrix_world.copy() for obj in self.movers}
        boxes = [scene.AlignObject(o) for o in context.selected_objects if o.type in scene.HAS_BBOX]
        corners = (
            (boxes[0].corners() if len(boxes) == 1 else scene.AlignObjects(boxes).corners()) if boxes else []
        )
        self.drag = SimpleNamespace(box_points=corners, contact=None, overlap="")
        self.settings = context.scene.mrelay_place
        self.axis, self.invert = scene.resolve_axis(context)

    def refresh_box(self, context) -> None:
        boxes = [scene.AlignObject(o) for o in context.selected_objects if o.type in scene.HAS_BBOX]
        if boxes:
            self.drag.box_points = (
                boxes[0].corners() if len(boxes) == 1 else scene.AlignObjects(boxes).corners()
            )

    def stop_on_overlap(self, context, before) -> bool:
        if not self.settings.coll_stop:
            return False
        self.drag.overlap = scene.overlaps(
            list(context.selected_objects),
            context,
            self.settings.other_bbox_calc_mode,
            self.settings.build_other_inst,
        )
        if self.drag.overlap:
            for obj, matrix in before.items():
                obj.matrix_world = matrix
            return True
        return False

    def finish_or_cancel(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            if not self.remove_copies(context):
                for obj, matrix in self.starts.items():
                    obj.matrix_world = matrix
            context.view_layer.update()
            self.remove_overlay(context)
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.remove_overlay(context)
            return {"FINISHED"}
        return None


class MRELAY_OT_tool_rotate(_Amount, bpy.types.Operator):
    """旋转\nShift：先复制\nCtrl：按角度吸附"""

    bl_idname = "mrelay.tool_rotate"
    bl_label = "旋转"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _view3d_poll(context)

    def invoke(self, context, event):
        self.start(context, event)
        self.pivot, self.direction = transform_ops.rotate_pivot(context, self.axis, self.invert)
        self.snapper = placement.Snapper(0.0)
        self.last_x = event.mouse_x
        self.add_overlay(context, "SCROLL_X")
        self.publish(context, event)
        return {"RUNNING_MODAL"}

    def publish(self, context, event) -> None:
        keys = "Shift 微调  ·  Ctrl 吸附  ·  Alt 加快  ·  Esc 取消"
        hud_show(context, event, placement.turn_caption(self.snapper.amount), keys=keys)

    def modal(self, context, event):
        done = self.finish_or_cancel(context, event)
        if done is not None:
            return done
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} | _MODIFIER_KEYS:
            offset = (event.mouse_x - self.last_x) * (0.0025 if event.shift else 0.01)
            self.last_x = event.mouse_x
            if event.alt:
                offset *= 4
            step = radians(self.settings.angle_step)
            angle = self.snapper.step(-offset, snap=event.ctrl, step=step, scale=False)
            before = {obj: obj.matrix_world.copy() for obj in self.movers}
            transform_ops.apply_turn(self.movers, self.pivot, self.direction, angle)
            context.view_layer.update()
            if self.stop_on_overlap(context, before):
                self.snapper.amount -= angle
                self.snapper.raw -= angle
            self.refresh_box(context)
        self.publish(context, event)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self.remove_overlay(context)


class MRELAY_OT_tool_scale(_Amount, bpy.types.Operator):
    """缩放：远离底部中心放大，靠近缩小\nShift：先复制\nCtrl：吸附到 0.1"""

    bl_idname = "mrelay.tool_scale"
    bl_label = "缩放"
    bl_options = {"REGISTER", "UNDO"}
    min_reach = 12.0

    @classmethod
    def poll(cls, context):
        return _view3d_poll(context)

    def invoke(self, context, event):
        self.start(context, event)
        self.pivot = transform_ops.scale_pivot(context, self.axis, self.invert)
        projected = location_3d_to_region_2d(context.region, context.region_data, self.pivot)
        self.pivot_2d = Vector((projected.x, projected.y)) if projected is not None else None
        self.reach = self.distance(context, event)
        self.snapper = placement.Snapper(1.0)
        self.add_overlay(context, "SCROLL_XY")
        self.publish(context, event)
        return {"RUNNING_MODAL"}

    def distance(self, context, event) -> float:
        floor = self.min_reach * context.preferences.system.ui_scale
        if self.pivot_2d is None:
            return floor
        return max(floor, (Vector((event.mouse_region_x, event.mouse_region_y)) - self.pivot_2d).length)

    def publish(self, context, event) -> None:
        hud_show(
            context,
            event,
            placement.scale_caption(self.snapper.amount),
            keys="Shift 微调  ·  Ctrl 吸附  ·  Esc 取消",
        )

    def modal(self, context, event):
        done = self.finish_or_cancel(context, event)
        if done is not None:
            return done
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            reach = self.distance(context, event)
            change = placement.radial_change(self.reach, reach, fine=event.shift)
            self.reach = reach
            factor = self.snapper.step(change, snap=event.ctrl, step=0.1, scale=True)
            before = {obj: obj.matrix_world.copy() for obj in self.movers}
            transform_ops.apply_scale(self.movers, self.pivot, factor)
            context.view_layer.update()
            if self.stop_on_overlap(context, before):
                self.snapper.amount /= factor
                self.snapper.raw /= factor
            self.refresh_box(context)
        self.publish(context, event)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self.remove_overlay(context)


# ---------------------------------------------------------------------------
# Stretch from a corner, an edge or a face (stretch.py)
# ---------------------------------------------------------------------------

DRAGGING = {"stretch": False}


class StretchDrag:
    """``sides`` picks the handle; ``screen_axes`` are the pixels one world unit along each axis moves it."""

    def __init__(self, context, sides):
        self.context = context
        self.objects = transform_ops.stretchable(context)
        self.box = transform_ops.selection_box(self.objects)
        flat = self.box.flat if self.box is not None else (True, True, True)
        self.flat = flat
        self.sides = tuple(0 if flat[a] else int(s) for a, s in enumerate(sides))
        handle = handles.StretchHandle("face", self.sides)
        self.anchor = self.box.anchor(handle) if self.box else None
        self.centre = self.box.point((0.5, 0.5, 0.5)) if self.box else None
        self.even_default = context.scene.mrelay_place.corner_drag != "FREE"
        self.starts = {obj: obj.matrix_world.copy() for obj in self.objects}
        self.factors = (1.0, 1.0, 1.0)
        self.even = self.centred = False

    @property
    def valid(self) -> bool:
        return self.box is not None and any(self.sides)

    def apply(self, drag, screen_axes, *, shift: bool, alt: bool, ctrl: bool) -> None:
        self.even = handles.keeps_ratio(self.sides, shift, corners_even=self.even_default, flat=self.flat)
        self.centred = alt
        factors = handles.stretch_factors(
            screen_axes, self.box.extents, self.sides, drag, snap=ctrl, centred=alt
        )
        self.factors = handles.even_factors(factors, self.sides, self.flat) if self.even else factors
        stretch = handles.stretch_matrix(self.box, self.centre if alt else self.anchor, self.factors)
        transform_ops.apply_stretch(self.starts, stretch)
        self.context.view_layer.update()

    def cancel(self) -> None:
        for obj, matrix in self.starts.items():
            obj.matrix_world = matrix
        self.context.view_layer.update()

    def keys(self, shift, alt, ctrl) -> str:
        corner = handles.is_corner(self.sides, self.flat)
        shift_label = "自由拉伸" if corner and self.even_default else "保持比例"
        return f"Shift {shift_label}  ·  Alt 以中心缩放  ·  Ctrl 吸附  ·  Esc 取消"


class MRELAY_OT_tool_stretch(bpy.types.Operator):
    """从这个角、边或面沿边界框缩放；按住 Shift 切换等比和自由，按住 Alt 以中心缩放"""

    bl_idname = "mrelay.tool_stretch"
    bl_label = "拉伸"
    bl_options = {"REGISTER", "UNDO"}

    sides: bpy.props.IntVectorProperty(size=3, default=(0, 0, 1), min=-1, max=1, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(transform_ops.stretchable(context))

    def invoke(self, context, event):
        self.drag = StretchDrag(context, tuple(self.sides))
        if not self.drag.valid or context.region_data is None:
            return {"CANCELLED"}
        box, region, rv3d = self.drag.box, context.region, context.region_data
        grab = Vector(box.handle_point(handles.StretchHandle("face", self.drag.sides)))
        here = location_3d_to_region_2d(region, rv3d, grab)
        self.screen_axes = []
        for axis in range(3):
            there = (
                location_3d_to_region_2d(region, rv3d, grab + Vector(box.axes[axis]) * 0.01)
                if self.drag.sides[axis] and here is not None
                else None
            )
            self.screen_axes.append(
                ((there.x - here.x) / 0.01, (there.y - here.y) / 0.01) if there is not None else None
            )
        self.press = (event.mouse_region_x, event.mouse_region_y)
        DRAGGING["stretch"] = True
        context.window_manager.modal_handler_add(self)
        self.apply(context, event)
        return {"RUNNING_MODAL"}

    def apply(self, context, event) -> None:
        drag = (event.mouse_region_x - self.press[0], event.mouse_region_y - self.press[1])
        self.drag.apply(drag, self.screen_axes, shift=event.shift, alt=event.alt, ctrl=event.ctrl)
        title, detail = handles.stretch_caption(
            self.drag.factors, self.drag.sides, even=self.drag.even, centred=self.drag.centred
        )
        hud_show(
            context, event, title, detail=detail, keys=self.drag.keys(event.shift, event.alt, event.ctrl)
        )

    def end(self, context) -> None:
        DRAGGING["stretch"] = False
        hud_clear(context)

    def modal(self, context, event):
        if not all(_alive(obj) for obj in self.drag.starts):
            self.end(context)
            return {"FINISHED"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self.drag.cancel()
            self.end(context)
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.end(context)
            return {"FINISHED"}
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} | _MODIFIER_KEYS:
            self.apply(context, event)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self.end(context)


# ---------------------------------------------------------------------------
# The translate handles (transform_tool/op.py)
# ---------------------------------------------------------------------------


class MRELAY_OT_tool_translate(bpy.types.Operator):
    """拖动沿轴、平面或视图平移；Shift 或 Alt 先复制；单击即点选"""

    bl_idname = "mrelay.tool_translate"
    bl_label = "平移"

    axis: bpy.props.EnumProperty(
        name="轴",
        items=[("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", ""), ("VIEW", "视图", "")],
        default="VIEW",
    )
    plane: bpy.props.BoolProperty(name="锁定此轴（平面移动）", default=False)
    along_up: bpy.props.BoolProperty(name="沿上轴", default=False, options={"HIDDEN", "SKIP_SAVE"})

    def constraint(self) -> tuple[bool, bool, bool]:
        axes = {
            "X": (True, False, False),
            "Y": (False, True, False),
            "Z": (False, False, True),
            "VIEW": (False,) * 3,
        }
        chosen = axes[self.axis]
        if self.plane and self.axis != "VIEW":
            chosen = tuple(not c for c in chosen)
        return chosen

    def arguments(self, context) -> dict:
        args = {"release_confirm": True, "constraint_axis": self.constraint()}
        orientation = context.scene.transform_orientation_slots[0].type
        if (
            context.scene.tool_settings.transform_pivot_point != "INDIVIDUAL_ORIGINS"
            and orientation == "NORMAL"
        ):
            if self.axis != "VIEW":
                args["orient_axis"] = self.axis
            args["orient_type"] = "NORMAL"
        if self.along_up and context.object is not None:
            args.update(
                orient_type="GLOBAL",
                orient_matrix_type="GLOBAL",
                orient_matrix=up_rotation(context, context.object).to_matrix(),
                constraint_axis=(False, False, True),
            )
        return args

    def invoke(self, context, event):
        self.moves = 0
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            bpy.ops.view3d.select("INVOKE_DEFAULT", extend=event.shift, enumerate=event.alt)
            return {"FINISHED"}
        if event.type == "MOUSEMOVE":
            self.moves += 1
            if self.moves > context.scene.mrelay_place.move_event_count:
                args = self.arguments(context)
                if context.mode == "OBJECT" and (event.shift or event.alt):
                    bpy.ops.object.duplicate_move(
                        "INVOKE_DEFAULT",
                        OBJECT_OT_duplicate={
                            "linked": context.scene.mrelay_place.duplicate == "INSTANCE",
                            "mode": "TRANSLATION",
                        },
                        TRANSFORM_OT_translate=args,
                    )
                elif context.mode == "EDIT_MESH" and event.shift:
                    bpy.ops.mesh.extrude_context_move(
                        "INVOKE_DEFAULT",
                        MESH_OT_extrude_context={"use_normal_flip": False, "mirror": False},
                        TRANSFORM_OT_translate={
                            "constraint_axis": self.constraint(),
                            "release_confirm": True,
                        },
                    )
                else:
                    bpy.ops.transform.transform("INVOKE_DEFAULT", mode="TRANSLATION", **args)
                return {"FINISHED"}
        return {"RUNNING_MODAL"}


# ---------------------------------------------------------------------------
# The up axis (tool.py): Alt+click shows six arrows; clicking one sets the axis
# ---------------------------------------------------------------------------


class MRELAY_OT_tool_axis(bpy.types.Operator):
    """选择放置时朝上的轴：点一个箭头；右键或 Esc 取消"""

    bl_idname = "mrelay.tool_axis"
    bl_label = "设置放置轴"

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        settings = context.scene.mrelay_place
        settings.setting_axis = not settings.setting_axis
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set("点击箭头选择朝上的轴  ·  右键或 Esc 取消")
        context.area.header_text_set("点击箭头选择朝上的轴")
        return {"RUNNING_MODAL"}

    def clear(self, context) -> None:
        context.workspace.status_text_set(None)
        if context.area is not None:
            context.area.header_text_set(None)
            context.area.tag_redraw()

    def modal(self, context, event):
        settings = context.scene.mrelay_place
        if not settings.setting_axis:
            self.clear(context)
            return {"FINISHED"}
        if event.type in {"RIGHTMOUSE", "ESC"}:
            settings.setting_axis = False
            self.clear(context)
            return {"CANCELLED"}
        return {"PASS_THROUGH"}


# ---------------------------------------------------------------------------
# Clicks and drags of the transform tool (transform_tool/mouse_modal.py)
# ---------------------------------------------------------------------------


def _entered_for(context, obj):
    """The entered group, left behind once a click lands outside it (or on nothing)."""
    entered = grouping.entered_group(context.view_layer.objects)
    if entered is not None and (obj is None or (obj is not entered and not grouping.inside(obj, entered))):
        grouping.leave_group()
        return None
    return entered


def pick(context, event, *, at_press: bool = False):
    """The first selectable object under the pointer (or where the button went down), locked ones let through."""
    region = context.region
    x, y = (
        (event.mouse_prev_press_x - region.x, event.mouse_prev_press_y - region.y)
        if at_press
        else (event.mouse_region_x, event.mouse_region_y)
    )
    origin, direction = scene.mouse_ray(context, (x, y))
    return scene.sweep(context, origin, direction)


def _tool_poll(context) -> bool:
    if context.mode != "OBJECT" or context.area is None or context.area.type != "VIEW_3D":
        return False
    tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
    return tool is not None and tool.idname == TOOL


class MRELAY_OT_tool_click(bpy.types.Operator):
    """点选：单击选中物体及其整组；Shift 加选或减选整组"""

    bl_idname = "mrelay.tool_click"
    bl_label = "点选"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _tool_poll(context)

    def invoke(self, context, event):
        before = set(context.selected_objects)
        if event.shift:
            bpy.ops.view3d.select("INVOKE_DEFAULT", toggle=True)
        else:
            bpy.ops.view3d.select("INVOKE_DEFAULT", deselect_all=True)
        after = set(context.selected_objects)
        if not event.shift:
            entered = _entered_for(context, next(iter(after)) if len(after) == 1 else None)
            grouping.expand_selection(after, entered)
            return {"FINISHED"}
        for obj in after - before:
            grouping.select_unit(grouping.selection_unit(obj, _entered_for(context, obj)))
        for obj in before - after:
            unit = grouping.selection_unit(obj, grouping.entered_group(context.view_layer.objects))
            if grouping.is_group(unit):
                grouping.select_unit(unit, False)
        return {"FINISHED"}


class MRELAY_OT_tool_drag(bpy.types.Operator):
    """拖动物体即移动（Ctrl 放到表面，Shift/Alt 先复制）；在空白处拖动即框选"""

    bl_idname = "mrelay.tool_drag"
    bl_label = "拖动"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return _tool_poll(context)

    def invoke(self, context, event):
        _first, obj = pick(context, event, at_press=True)
        emulate = context.preferences.inputs.use_mouse_emulate_3_button
        if obj is None and event.alt and emulate:
            return {"PASS_THROUGH"}
        if obj is not None:
            unit = grouping.selection_unit(obj, _entered_for(context, obj))
            if event.shift:
                grouping.select_unit(unit)
            elif not obj.select_get():
                bpy.ops.object.select_all(action="DESELECT")
                grouping.select_unit(unit)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            if not bpy.ops.mrelay.tool_move.poll():
                return {"PASS_THROUGH"}
            # The move runs as its own modal (and undo step); this drag only starts it.
            bpy.ops.mrelay.tool_move("INVOKE_DEFAULT")
            return {"FINISHED"}
        mode = (
            "AND" if event.shift and event.ctrl else "ADD" if event.shift else "SUB" if event.ctrl else "SET"
        )
        result = bpy.ops.view3d.select_box("INVOKE_DEFAULT", mode=mode)
        if "RUNNING_MODAL" in result:
            _expand_after_box(context.window)
            return {"FINISHED"}
        return result


_BOX_POLL = 0.05


def _expand_after_box(window) -> None:
    """Once the box selection ends, every part it caught brings its whole group."""
    pointer = window.as_pointer()
    state = {"seen": False, "polls": 0}

    def running(target) -> bool:
        for operator in getattr(target, "modal_operators", ()):
            if operator.bl_idname.lower().replace("_ot_", ".", 1) == "view3d.select_box":
                return True
        return False

    def wait():
        context = bpy.context
        target = next((w for w in context.window_manager.windows if w.as_pointer() == pointer), None)
        if target is None:
            return None
        if running(target):
            state["seen"] = True
            return _BOX_POLL
        state["polls"] += 1
        if not state["seen"] and state["polls"] < 10:
            return _BOX_POLL
        view_layer = target.view_layer
        try:
            selected = [obj for obj in view_layer.objects if obj.select_get(view_layer=view_layer)]
            entered = grouping.entered_group(view_layer.objects)
            if entered is not None and any(
                obj is not entered and not grouping.inside(obj, entered) for obj in selected
            ):
                grouping.leave_group()
                entered = None
            grouping.expand_selection(selected, entered)
        except (AttributeError, ReferenceError, RuntimeError):
            pass
        return None

    bpy.app.timers.register(wait, first_interval=_BOX_POLL)


_WATCHING = {"on": False}


class MRELAY_OT_tool_double(bpy.types.Operator):
    """双击：进组；在组内最里层时进入编辑模式（Ctrl 纹理绘制，Shift 雕刻）；图片平面进纹理绘制"""

    bl_idname = "mrelay.tool_double"
    bl_label = "双击"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return _tool_poll(context)

    def invoke(self, context, event):
        if event.ctrl and event.shift:
            return {"CANCELLED"}
        _first, obj = pick(context, event)
        if obj is not None and not event.ctrl and not event.shift and self.enter_group(context, obj):
            return {"FINISHED"}
        if obj is None or obj.type != "MESH":
            return {"CANCELLED"}
        target = "TEXTURE_PAINT" if event.ctrl else "SCULPT" if event.shift else "EDIT"
        context.view_layer.objects.active = obj
        obj.select_set(True)
        if not event.ctrl and not event.shift and scene.is_board(obj):
            target = "TEXTURE_PAINT"
            material = obj.active_material
            if material is not None and material.node_tree is not None:
                for node in material.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        material.node_tree.nodes.active = node
                        break
        bpy.ops.object.mode_set(mode=target)
        bpy.ops.mrelay.tool_mode_watcher("INVOKE_DEFAULT")
        return {"FINISHED"}

    @staticmethod
    def enter_group(context, obj) -> bool:
        entered = _entered_for(context, obj)
        chain = grouping.group_chain(obj)
        if entered is None:
            target = chain[0] if chain else None
        else:
            index = chain.index(entered) if entered in chain else -1
            target = chain[index + 1] if 0 <= index < len(chain) - 1 else None
        if target is None or target is obj:
            return False
        grouping.enter_group(target)
        for selected in context.selected_objects:
            selected.select_set(False)
        grouping.select_unit(grouping.selection_unit(obj, target))
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return True


class MRELAY_OT_tool_mode_watcher(bpy.types.Operator):
    """双击空白处回到物体模式"""

    bl_idname = "mrelay.tool_mode_watcher"
    bl_label = "模式监视"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        if _WATCHING["on"]:
            return {"CANCELLED"}
        _WATCHING["on"] = True
        self.last = (0.0, None)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if context.mode == "OBJECT":
            _WATCHING["on"] = False
            return {"FINISHED"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and not event.ctrl and not event.shift:
            now = time.monotonic()
            xy = (event.mouse_x, event.mouse_y)
            last_time, last_xy = self.last
            self.last = (now, xy)
            double = (
                now - last_time <= 0.35
                and last_xy is not None
                and (xy[0] - last_xy[0]) ** 2 + (xy[1] - last_xy[1]) ** 2 <= 64
            )
            in_view = (
                context.area is not None and context.area.type == "VIEW_3D" and context.region is not None
            )
            if double and in_view and context.region.type == "WINDOW" and pick(context, event)[1] is None:
                bpy.ops.object.mode_set(mode="OBJECT")
                _WATCHING["on"] = False
                return {"FINISHED"}
        return {"PASS_THROUGH"}

    def cancel(self, context):
        _WATCHING["on"] = False


# ---------------------------------------------------------------------------
# Right-click lock probe (transform_tool/object_lock.py)
# ---------------------------------------------------------------------------

PROBE: dict = {"time": -1e9, "area": 0, "first": "", "under": ""}


class MRELAY_OT_lock_probe(bpy.types.Operator):
    """记住右键下方的物体，再照常打开右键菜单"""

    bl_idname = "mrelay.lock_probe"
    bl_label = "锁定探针"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        try:
            first, under = pick(context, event)
        except (ReferenceError, RuntimeError):
            first = under = None
        PROBE.update(
            time=time.monotonic(),
            area=context.area.as_pointer(),
            first=first.name if first is not None else "",
            under=under.name if under is not None else "",
        )
        return {"PASS_THROUGH"}


def probed(context):
    """The locked object and the pickable one under the right-click that opened the menu, if fresh."""
    area = context.area
    if area is None or PROBE["area"] != area.as_pointer() or time.monotonic() - PROBE["time"] > 20.0:
        return None, None
    objects = context.view_layer.objects
    first = objects.get(PROBE["first"]) if PROBE["first"] else None
    under = objects.get(PROBE["under"]) if PROBE["under"] else None
    return (grouping.locked_top(first) if first is not None and grouping.is_locked(first) else None), under


classes = (
    MRELAY_OT_tool_move,
    MRELAY_OT_tool_rotate,
    MRELAY_OT_tool_scale,
    MRELAY_OT_tool_stretch,
    MRELAY_OT_tool_translate,
    MRELAY_OT_tool_axis,
    MRELAY_OT_tool_click,
    MRELAY_OT_tool_drag,
    MRELAY_OT_tool_double,
    MRELAY_OT_tool_mode_watcher,
    MRELAY_OT_lock_probe,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    global _hud_handle
    if _hud_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_hud_handle, "WINDOW")
        _hud_handle = None
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


# ---------------------------------------------------------------------------
# Rename a group on F2, and arrangements that ease into place (arrangement_motion.py)
# ---------------------------------------------------------------------------


class MRELAY_OT_tool_group_rename(bpy.types.Operator):
    """重命名选中的组；在组里面时 F2 照旧改部件名"""

    bl_idname = "mrelay.tool_group_rename"
    bl_label = "重命名组"
    bl_options = {"REGISTER", "UNDO"}

    name: bpy.props.StringProperty(name="名称", options={"SKIP_SAVE"}, maxlen=255)

    @classmethod
    def poll(cls, context):
        from . import group_ops

        return group_ops.renameable(context) is not None

    def invoke(self, context, event):
        from . import group_ops

        self.name = group_ops.renameable(context).name
        return context.window_manager.invoke_props_dialog(self, width=320, title="重命名组")

    def draw(self, context):
        self.layout.activate_init = True
        self.layout.prop(self, "name", text="")

    def execute(self, context):
        return bpy.ops.mrelay.geometry_group_rename(name=self.name)


_MOTION: dict = {"tracks": (), "started": 0.0}


def motion_begin(moves) -> bool:
    """Put each object back where it was; its current location is where it lands. False if nothing moves."""
    tracks = tuple(
        (obj, start.copy(), obj.location.copy())
        for obj, start in moves
        if (obj.location - start).length > 1e-6
    )
    if not tracks:
        return False
    for obj, start, _end in tracks:
        obj.location = start
    _MOTION.update(tracks=tracks, started=time.monotonic())
    return True


def motion_step() -> bool:
    """Advance the motion; True once every object has landed."""
    from . import arrange

    tracks = _MOTION["tracks"]
    if not tracks:
        return True
    t = (time.monotonic() - _MOTION["started"]) / arrange.DURATION
    if t >= 1.0:
        motion_land()
        return True
    factor = arrange.ease(t)
    try:
        for obj, start, end in tracks:
            obj.location = start.lerp(end, factor)
    except (ReferenceError, RuntimeError):
        motion_land()
        return True
    return False


def motion_land() -> None:
    tracks, _MOTION["tracks"] = _MOTION["tracks"], ()
    for obj, _start, end in tracks:
        with contextlib.suppress(ReferenceError, RuntimeError):
            obj.location = end


_NAVIGATION = {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM", "NDOF_MOTION"}


class MRELAY_OT_arrange(bpy.types.Operator):
    """排列选中资产：网格、行或列，地面或正面；结果以缓出曲线动画到位，任意点击或按键立即落定"""

    bl_idname = "mrelay.arrange"
    bl_label = "排列选中资产"
    # One undo step; Adjust Last Operation re-runs the layout (the original's adjust-arrangement).
    bl_options = {"REGISTER", "UNDO"}

    mode: bpy.props.EnumProperty(
        name="排列", items=[("GRID", "网格", ""), ("ROW", "行", ""), ("COLUMN", "列", "")], default="GRID"
    )
    plane: bpy.props.EnumProperty(
        name="平面", items=[("GROUND", "地面", ""), ("WALL", "正面", "")], default="GROUND"
    )

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and len(context.selected_objects) >= 2 and not _MOTION["tracks"]

    def invoke(self, context, event):
        movers = scene.rigid_movers(context)
        before = [(obj, obj.location.copy()) for obj in movers]
        result = self.layout_once()
        if result != {"FINISHED"} or not motion_begin(before) or context.window is None:
            return result
        self.timer = context.window_manager.event_timer_add(1.0 / 60.0, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def layout_once(self):
        return bpy.ops.mrelay.geometry_layout(
            mode=self.mode, plane=self.plane, columns=self.columns, gap=self.gap
        )

    def execute(self, context):
        return self.layout_once()

    def modal(self, context, event):
        if event.type == "TIMER":
            if motion_step():
                return self.stop(context)
            if context.area is not None:
                context.area.tag_redraw()
            return {"PASS_THROUGH"}
        if event.value in {"PRESS", "DOUBLE_CLICK"} and event.type not in _NAVIGATION:
            motion_land()
            return self.stop(context) | {"PASS_THROUGH"}
        return {"PASS_THROUGH"}

    def stop(self, context):
        with contextlib.suppress(ReferenceError, RuntimeError):
            context.window_manager.event_timer_remove(self.timer)
        context.view_layer.update()
        return {"FINISHED"}

    def cancel(self, context):
        motion_land()
        self.stop(context)


classes = (*classes, MRELAY_OT_tool_group_rename, MRELAY_OT_arrange)
