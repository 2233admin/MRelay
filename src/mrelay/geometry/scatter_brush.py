# Ported from InfHeartOS src/scatter_tool/op.py
# SPDX-License-Identifier: GPL-3.0-only
"""The scatter brush: drag on a surface to scatter the selected sources, Ctrl+drag to erase.

Alt+click an object to scatter it instead (Shift+Alt+click adds or removes a source); Alt+drag over
scattered copies replaces them with the sources; a drag on empty space box-selects sources. The wheel
while painting, Alt+wheel while hovering, or [ ] change the radius. Every stroke is one undo step.
"""

from __future__ import annotations

import contextlib
import random
import time

import blf
import bpy
import gpu
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader

from . import brush, modal, scatter_ops, scene

# One brush at a time: the tool's keymap starts it on every pointer move.
_RUNNING = {"on": False}
_DRAW: dict = {
    "active": False,
    "center": None,
    "normal": None,
    "radius": 1.0,
    "color": (0.2, 0.7, 1.0, 0.9),
    "pressure": 1.0,
    "show_pressure": False,
}
_handles: list = []


def _draw_ring():
    if not _DRAW["active"] or _DRAW["center"] is None or _DRAW["normal"] is None:
        return
    points = brush.circle_points(tuple(_DRAW["center"]), tuple(_DRAW["normal"]), _DRAW["radius"])
    gpu.state.line_width_set(2.0)
    gpu.state.blend_set("ALPHA")
    try:
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        shader.bind()
        shader.uniform_float("color", _DRAW["color"])
        batch_for_shader(shader, "LINES", {"pos": points}).draw(shader)
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")


def _draw_pressure():
    if not _DRAW["active"] or not _DRAW["show_pressure"] or _DRAW["center"] is None:
        return
    context = bpy.context
    if context.region is None or context.region_data is None:
        return
    co = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, _DRAW["center"])
    if co is None:
        return
    ui = max(context.preferences.system.ui_scale, 0.5)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0.0, 0.0, 0.0, 0.85)
    blf.shadow_offset(0, 1, -1)
    blf.size(0, round(13 * ui))
    blf.color(0, 1.0, 0.85, 0.2, 0.95)
    blf.position(0, co.x + round(14 * ui), co.y + round(14 * ui), 0.0)
    blf.draw(0, f"压感 {round(_DRAW['pressure'] * 100)}%")
    blf.disable(0, blf.SHADOW)


def _add_draw() -> None:
    if not _handles:
        _handles.append(bpy.types.SpaceView3D.draw_handler_add(_draw_ring, (), "WINDOW", "POST_VIEW"))
        _handles.append(bpy.types.SpaceView3D.draw_handler_add(_draw_pressure, (), "WINDOW", "POST_PIXEL"))


def _remove_draw() -> None:
    while _handles:
        with contextlib.suppress(ValueError):
            bpy.types.SpaceView3D.draw_handler_remove(_handles.pop(), "WINDOW")
    _DRAW.update(active=False, center=None)


def _push_undo(message: str):
    def push():
        with contextlib.suppress(RuntimeError):
            bpy.ops.ed.undo_push(message=message)

    bpy.app.timers.register(push, first_interval=0.0)


def active_tool_is_scatter(context) -> bool:
    tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
    return tool is not None and tool.idname == modal.SCATTER_TOOL


_UI_REGIONS = {
    "HEADER",
    "TOOL_HEADER",
    "UI",
    "TOOLS",
    "HUD",
    "NAV_BAR",
    "EXECUTE",
    "FOOTER",
    "ASSET_SHELF",
    "ASSET_SHELF_HEADER",
}
_PICK_EVENTS = {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFT_ALT", "RIGHT_ALT", "LEFT_SHIFT", "RIGHT_SHIFT"}


class MRELAY_OT_scatter_brush(bpy.types.Operator):
    """散布笔刷
    在表面拖动散布，Ctrl+拖动擦除
    Alt+点击物体改为散布它，Shift+Alt+点击追加或移除源
    Alt+拖过已散布的物体，把它们替换为散布源
    在空白处拖动框选源物体
    Alt+滚轮（悬停）、滚轮（绘制中）或 [ ]：调整半径"""

    bl_idname = "mrelay.scatter_brush"
    bl_label = "散布笔刷"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        if _RUNNING["on"]:
            return {"CANCELLED"}
        self.painting = self.erasing = self.replacing = self.picking = False
        self.alt_press = None
        self.pick_name = ""
        self.pressure = 1.0
        self.center = self.normal = None
        self.last_stamp = None
        self.stamper = None
        self.area = context.area
        self.notice = ("", 0.0)
        self.ctrl = event.ctrl
        self.replaced: set = set()
        self.rng = random.Random()
        _RUNNING["on"] = True
        _add_draw()
        context.window_manager.modal_handler_add(self)
        self.hover(context, event)
        self.publish(context, event)
        self.tag(context)
        return {"RUNNING_MODAL"}

    @property
    def props(self):
        return bpy.context.scene.mrelay_scatter

    def settings(self) -> brush.BrushSettings:
        return brush.BrushSettings.from_object(self.props)

    def modal(self, context, event):
        try:
            return self.process(context, event)
        except (ReferenceError, RuntimeError, AttributeError):
            self.finish(context)
            return {"FINISHED"}

    def alt_picks(self, context) -> bool:
        return not context.preferences.inputs.use_mouse_emulate_3_button

    def process(self, context, event):
        if not active_tool_is_scatter(context):
            self.finish(context)
            return {"FINISHED"}
        props = self.props
        self.ctrl = event.ctrl
        if self.settings().uses_pressure and event.is_tablet:
            self.pressure = max(0.0, min(1.0, event.pressure))
        if self.picking or (event.alt and self.alt_picks(context)):
            if event.type in _PICK_EVENTS or not self.pick_name:
                self.pick_name = self.pick_under(context, event)
        else:
            self.pick_name = ""
        if event.type in {"LEFT_BRACKET", "RIGHT_BRACKET"} and event.value == "PRESS":
            props.radius = brush.radius_after_key(props.radius, event.type)
            self.tag(context)
            return {"RUNNING_MODAL"}
        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            if self.painting or event.alt:
                props.radius = brush.radius_after_wheel(props.radius, event.type == "WHEELUPMOUSE")
                self.tag(context)
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        self.publish(context, event)
        if event.type in {"MIDDLEMOUSE"} or event.type.startswith("NUMPAD_"):
            return {"PASS_THROUGH"}
        if event.type == "ESC" and event.value == "PRESS":
            if self.picking:
                self.picking = False
                return {"RUNNING_MODAL"}
            self.finish(context)
            bpy.ops.wm.tool_set_by_id(name=modal.TOOL)
            return {"FINISHED"}
        if event.type == "P" and event.value == "PRESS" and not self.painting:
            self.picking = not self.picking
            return {"RUNNING_MODAL"}
        inside = self.in_view(context, event)
        if not self.painting and not inside:
            if self.center is not None:
                self.center = None
                self.tag(context)
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                if not event.ctrl and self.picking:
                    if self.pick_name:
                        self.apply_pick(context, self.pick_name, extend=event.shift)
                    return {"RUNNING_MODAL"}
                if not event.ctrl and event.alt and self.alt_picks(context):
                    self.alt_press = (event.mouse_x, event.mouse_y, self.pick_name, event.shift)
                    return {"RUNNING_MODAL"}
                if not event.ctrl and self.center is None:
                    # Empty space: box-select source objects instead.
                    self.finish(context)
                    bpy.ops.view3d.select_box("INVOKE_DEFAULT")
                    return {"FINISHED"}
                self.begin_stroke(context, event)
                self.tag(context)
                return {"RUNNING_MODAL"}
            if event.value == "RELEASE":
                if self.alt_press is not None:
                    _x, _y, picked, extend = self.alt_press
                    self.alt_press = None
                    if self.replacing:
                        self.replacing = False
                        if self.replaced:
                            _push_undo("替换已散布的物体")
                    elif picked:
                        self.apply_pick(context, picked, extend=extend)
                    self.tag(context)
                    return {"RUNNING_MODAL"}
                self.end_stroke()
                self.tag(context)
                return {"RUNNING_MODAL"}
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            self.hover(context, event)
            if self.alt_press is not None:
                x, y, _p, _e = self.alt_press
                threshold = (
                    context.preferences.inputs.drag_threshold_mouse * context.preferences.system.ui_scale
                )
                if not self.replacing and (event.mouse_x - x) ** 2 + (event.mouse_y - y) ** 2 > threshold**2:
                    self.replacing = bool(scatter_ops.sources_of(context))
                    self.replaced = set()
                if self.replacing and self.center is not None:
                    sources = scatter_ops.sources_of(context)
                    scatter_ops.replace(
                        context, self.center, props.radius, self.settings(), sources, self.rng, self.replaced
                    )
            elif self.painting:
                if self.erasing:
                    if self.center is not None and scatter_ops.erase(self.center, props.radius):
                        self.changed = True
                else:
                    self.paint(context, event)
            self.tag(context)
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}

    def in_view(self, context, event) -> bool:
        area = context.area
        if area is None or area.type != "VIEW_3D":
            return False
        x, y = event.mouse_x, event.mouse_y
        window = None
        for region in area.regions:
            if region.type == "WINDOW":
                window = region
                continue
            covers = region.x <= x < region.x + region.width and region.y <= y < region.y + region.height
            if region.type in _UI_REGIONS and region.width > 1 and region.height > 1 and covers:
                return False
        return (
            window is not None
            and window.x <= x < window.x + window.width
            and window.y <= y < window.y + window.height
        )

    def ray(self, context, event):
        return scene.mouse_ray(context, (event.mouse_region_x, event.mouse_region_y))

    def skip_names(self, context) -> set:
        names = {o.name for o in scatter_ops.sources_of(context)}
        coll = scatter_ops.find_scatter_collection()
        if coll is not None and not self.props.use_stacking:
            names |= {o.name for o in coll.objects}
        return names

    def hover(self, context, event) -> None:
        origin, direction = self.ray(context, event)
        found = scene.cast(context, origin, direction, self.skip_names(context))
        self.center, self.normal = (found[0], found[1]) if found else (None, None)

    def pick_under(self, context, event) -> str:
        if not self.in_view(context, event):
            return ""
        origin, direction = self.ray(context, event)
        found = scene.cast(context, origin, direction)
        return (
            found[2].name
            if found and found[2] is not None and found[2].name in context.view_layer.objects
            else ""
        )

    def apply_pick(self, context, name: str, *, extend: bool) -> None:
        """Make ``name`` the scatter source, or toggle it among the sources with Shift."""
        obj = context.view_layer.objects.get(name)
        self.picking = False
        if obj is None:
            return
        if extend:
            obj.select_set(not obj.select_get())
        else:
            for other in tuple(context.selected_objects):
                other.select_set(False)
            obj.select_set(True)
        if obj.select_get():
            context.view_layer.objects.active = obj
        _push_undo("拾取散布源")

    def begin_stroke(self, context, event) -> None:
        self.last_stamp = None
        self.changed = False
        if event.ctrl:
            self.erasing = self.painting = True
            if self.center is not None and scatter_ops.erase(self.center, self.props.radius):
                self.changed = True
            return
        self.erasing = False
        sources = scatter_ops.sources_of(context)
        if not sources:
            text = (
                "没有散布源：先按住 Alt 点一个物体" if self.alt_picks(context) else "没有散布源：先按 P 拾取"
            )
            self.report({"WARNING"}, text)
            self.notice = (text, time.monotonic() + 2.0)
            self.painting = False
            return
        origin, direction = self.ray(context, event)
        found = scene.cast(context, origin, direction, self.skip_names(context))
        if found is None or found[2] is None:
            self.report({"INFO"}, "光标下没有表面")
            self.painting = False
            return
        self.stamper = scatter_ops.Stamper(
            context, self.settings(), sources, self.rng, mask=scatter_ops.read_mask(self.props)
        )
        self.stamper.setup_target(found[2])
        self.painting = True
        self.paint(context, event)

    def paint(self, context, event) -> None:
        if self.stamper is None:
            return
        origin, direction = self.ray(context, event)
        found = self.stamper.cast(origin, direction.normalized())
        if found is None:
            return
        center, normal = found[0], found[1]
        self.center, self.normal = center, normal
        pressure = self.pressure if (self.stamper.s.uses_pressure and event.is_tablet) else 1.0
        radius = brush.effective_radius(self.stamper.s, pressure, self.rng)
        if self.last_stamp is not None and (center - self.last_stamp).length < brush.stroke_step(radius):
            return
        self.last_stamp = center
        if self.stamper.stamp(center, normal, pressure):
            self.changed = True

    def end_stroke(self) -> None:
        was = self.painting
        self.painting = self.erasing = False
        if self.stamper is not None:
            self.stamper.release()
            self.stamper = None
        if was and getattr(self, "changed", False):
            _push_undo("散布笔刷")

    def publish(self, context, event) -> None:
        names = tuple(o.name for o in scatter_ops.sources_of(context))
        keys = brush.hud_keys(alt_picks=self.alt_picks(context)) if self.props.show_help else ""
        if self.props.show_help:
            sources = "散布源：" + ("、".join(names) if names else "无")
            context.workspace.status_text_set(f"{keys}    {sources}")
        notice = self.notice[0] if time.monotonic() < self.notice[1] else ""
        area = self.area or context.area
        if notice:
            modal.hud_show(context, event, notice, tone="danger")
        elif self.replacing:
            title = f"替换为「{names[0]}」" if len(names) == 1 else f"替换为 {len(names)} 个散布源"
            modal.hud_show(context, event, title, badge="替换", tone="danger")
        elif self.picking or (event.alt and self.alt_picks(context)):
            modal.hud_show(
                context,
                event,
                brush.pick_caption(self.pick_name, names, extend=event.shift),
                badge="拾取" if self.picking else "",
            )
        elif not names:
            hint = (
                "还没有散布源：按住 Alt 点一个物体，或在空白处框选"
                if self.alt_picks(context)
                else "还没有散布源：按 P 拾取，或在空白处框选"
            )
            modal.hud_show(context, event, hint)
        else:
            modal.HUD.update(title="")
        if area is not None:
            area.tag_redraw()

    def tag(self, context) -> None:
        props = self.props
        _DRAW["color"] = tuple(
            props.ring_color_erase if (self.erasing or getattr(self, "ctrl", False)) else props.ring_color
        )
        settings = self.settings()
        _DRAW["radius"] = (
            brush.effective_radius(settings, self.pressure, random.Random(0))
            if (self.painting and props.use_pressure_radius)
            else props.radius
        )
        _DRAW["center"], _DRAW["normal"] = self.center, self.normal
        _DRAW["active"] = True
        _DRAW["pressure"] = self.pressure
        _DRAW["show_pressure"] = settings.uses_pressure and self.painting
        area = self.area or context.area
        with contextlib.suppress(ReferenceError, AttributeError):
            area.tag_redraw()

    def finish(self, context) -> None:
        if self.stamper is not None:
            with contextlib.suppress(ReferenceError, RuntimeError):
                self.stamper.release()
            self.stamper = None
        self.painting = self.erasing = False
        _RUNNING["on"] = False
        _remove_draw()
        modal.hud_clear(context)

    def cancel(self, context):
        self.finish(context)


@bpy.app.handlers.persistent
def _reset(_dummy):
    """Opening a file ends the brush without ``finish``: clear its state and drawing."""
    _RUNNING["on"] = False
    _remove_draw()


classes = (MRELAY_OT_scatter_brush,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_post.append(_reset)


def unregister():
    if _reset in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_reset)
    _remove_draw()
    _RUNNING["on"] = False
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
