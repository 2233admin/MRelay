from __future__ import annotations

import time
from types import SimpleNamespace

import bpy

from ._compat import poll_bas_transform_pro_mouse
from .board_drag import board_drag_applies
from .pick import pick_object_under_cursor
from ..utils.ime_event import is_ime_event
from ..utils.object_group import (enter_group, entered_group, expand_selection, group_chain, inside, is_group,
                                  leave_group, select_unit, selection_unit)

MODE_MESH_ONLY = {"MESH"}


def _entered_for(context: bpy.types.Context, obj: bpy.types.Object | None) -> bpy.types.Object | None:
    """The entered group, left behind once a click lands outside it (or on nothing)."""
    entered = entered_group(context.view_layer.objects)
    if entered is not None and (obj is None or obj is not entered and not inside(obj, entered)):
        leave_group()
        return None
    return entered


def _apply_click_select(context: bpy.types.Context, event: bpy.types.Event) -> None:
    before = set(context.selected_objects)
    if event.shift:
        # As Blender's own Shift-click: adds what is not selected, drops the active object.
        bpy.ops.view3d.select("INVOKE_DEFAULT", toggle=True)
    else:
        bpy.ops.view3d.select("INVOKE_DEFAULT", deselect_all=True)
    after = set(context.selected_objects)
    if not event.shift:
        # A click selects what it hit with its whole group (or, inside an entered group, the part's level).
        entered = _entered_for(context, next(iter(after)) if len(after) == 1 else None)
        expand_selection(after, entered)
        return
    # Shift toggles whole groups: the part the click added brings its group, the part it dropped takes it along.
    for obj in after - before:
        select_unit(selection_unit(obj, _entered_for(context, obj)))
    for obj in before - after:
        unit = selection_unit(obj, entered_group(context.view_layer.objects))
        if is_group(unit):
            select_unit(unit, False)


def _refresh_transform_pro_gizmo(context: bpy.types.Context) -> None:
    try:
        from . import gzg as _gzg

        _gzg.update_gzg_pref(None, context)
    except Exception:
        pass
    try:
        bpy.ops.wm.redraw_timer(type="DRAW", iterations=1)
    except Exception:
        pass


def _invoke_builtin_select_box(context: bpy.types.Context, event: bpy.types.Event):
    shift = bool(event.shift)
    trials: list[dict] = []
    if shift:
        trials.extend(({"mode": "EXTEND"}, {"mode": "ADD"}, {"extend": True}))
    trials.append({})
    for kw in trials:
        try:
            return bpy.ops.view3d.select_box("INVOKE_DEFAULT", **kw)
        except TypeError:
            continue
    return {"CANCELLED"}


def _invoke_object_drag_transform(context: bpy.types.Context, event: bpy.types.Event):
    if board_drag_applies(context):
        # Board mode: boards snap to each other while dragging (Ctrl holds snapping off).
        return bpy.ops.bas.board_snap_move("INVOKE_DEFAULT", True, duplicate=bool(event.shift or event.alt))
    # Models, boards and lights slide at their height; holding Ctrl places them on the surface under the
    # pointer (``place_tool/op.py``). Shift or Alt duplicates first.
    if not bpy.ops.bas.move_object.poll():
        # Nothing the move can carry (the pick already skips locked objects): let the box select run instead.
        return {"PASS_THROUGH"}
    return bpy.ops.bas.move_object("INVOKE_DEFAULT")


def _target_mode_for(event: bpy.types.Event) -> str | None:
    if event.ctrl and event.shift:
        return None
    if event.ctrl:
        return "TEXTURE_PAINT"
    if event.shift:
        return "SCULPT"
    return "EDIT"


def _activate_canvas_paint_target(obj: bpy.types.Object) -> None:
    """把画板材质中的图像纹理节点设为活动节点, 使纹理绘制直接以画板贴图为画布。"""
    material = getattr(obj, "active_material", None)
    if material is None or not material.use_nodes or material.node_tree is None:
        return
    for node in material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            material.node_tree.nodes.active = node
            return


class BAS_OT_transform_pro_lmb_click(bpy.types.Operator):
    bl_idname = "bas.transform_pro_lmb_click"
    bl_label = "Transform Pro Click"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return poll_bas_transform_pro_mouse(context)

    def invoke(self, context, event):
        _apply_click_select(context, event)
        return {"FINISHED"}


class BAS_OT_transform_pro_lmb_drag(bpy.types.Operator):
    bl_idname = "bas.transform_pro_lmb_drag"
    bl_label = "Transform Pro Drag"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return poll_bas_transform_pro_mouse(context)

    def invoke(self, context, event):
        emulate_3btn = bool(
            getattr(getattr(context.preferences, "inputs", None), "use_mouse_emulate_3_button", False)
        )
        # Pick where the button went down: a quick flick can leave the object before the drag is recognised.
        region = context.region
        press = SimpleNamespace(mouse_x=event.mouse_prev_press_x, mouse_y=event.mouse_prev_press_y,
                                mouse_region_x=event.mouse_prev_press_x - region.x,
                                mouse_region_y=event.mouse_prev_press_y - region.y)
        obj = pick_object_under_cursor(context, press)

        if obj is None and event.alt and emulate_3btn:
            return {"PASS_THROUGH"}

        if obj is not None:
            # A drag carries the part's whole group (inside an entered group, the part's level).
            unit = selection_unit(obj, _entered_for(context, obj))
            if event.shift:
                select_unit(unit)
            else:
                if not obj.select_get():
                    bpy.ops.object.select_all(action="DESELECT")
                    select_unit(unit)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            res = _invoke_object_drag_transform(context, event)
            self._schedule_gizmo_refresh()
            return res if isinstance(res, set) else {"FINISHED"}

        result = _invoke_builtin_select_box(context, event)
        if "RUNNING_MODAL" in result:
            _expand_after_box(context.window)
        return result

    @staticmethod
    def _schedule_gizmo_refresh() -> None:
        def _do():
            _refresh_transform_pro_gizmo(bpy.context)
            return None

        try:
            bpy.app.timers.register(_do, first_interval=0.05)
        except Exception:
            pass


_BOX_SELECT = "view3d.select_box"
_BOX_POLL = 0.05
# A box selection that has not shown up among the window's modals after this many polls never started.
_BOX_START_POLLS = 10


def _box_running(window: bpy.types.Window) -> bool:
    for operator in getattr(window, "modal_operators", ()):
        try:
            identifier = str(getattr(operator, "bl_idname", "") or operator.bl_rna.identifier)
        except (AttributeError, ReferenceError):
            continue
        if identifier.lower().replace("_ot_", ".", 1) == _BOX_SELECT:
            return True
    return False


def _expand_after_box(window: bpy.types.Window) -> None:
    """Once the box selection ends, every part it caught brings its whole group."""
    pointer = window.as_pointer()
    state = {"seen": False, "polls": 0}

    def wait():
        context = bpy.context
        target = next((win for win in context.window_manager.windows if win.as_pointer() == pointer), None)
        if target is None:
            return None
        if _box_running(target):
            state["seen"] = True
            return _BOX_POLL
        state["polls"] += 1
        if not state["seen"] and state["polls"] < _BOX_START_POLLS:
            # The gesture registers its modal handler after this invoke returns.
            return _BOX_POLL
        view_layer = target.view_layer
        if target.scene is None or view_layer is None:
            return None
        try:
            selected = [obj for obj in view_layer.objects if obj.select_get(view_layer=view_layer)]
            entered = entered_group(view_layer.objects)
            if entered is not None and any(obj is not entered and not inside(obj, entered) for obj in selected):
                leave_group()
                entered = None
            expand_selection(selected, entered)
        except (AttributeError, ReferenceError, RuntimeError):
            return None
        return None

    try:
        bpy.app.timers.register(wait, first_interval=_BOX_POLL)
    except (TypeError, ValueError):
        pass


_MODE_MODAL_RUNNING = {"on": False}
_DOUBLE_CLICK_MS = 350
_DOUBLE_CLICK_DIST2 = 64


def _find_view3d_area_at(window: bpy.types.Window, x: int, y: int):
    if window is None:
        return None, None
    screen = window.screen
    if screen is None:
        return None, None
    for area in screen.areas:
        if area.type != "VIEW_3D":
            continue
        if not (area.x <= x < area.x + area.width and area.y <= y < area.y + area.height):
            continue
        for region in area.regions:
            if region.type != "WINDOW":
                continue
            if region.x <= x < region.x + region.width and region.y <= y < region.y + region.height:
                return area, region
    return None, None


def _is_blank_for_exit_override(window: bpy.types.Window, area, region, event: bpy.types.Event) -> bool:
    if area is None or region is None:
        return False
    try:
        with bpy.context.temp_override(window=window, area=area, region=region):
            return pick_object_under_cursor(bpy.context, event) is None
    except Exception:
        return False


class BAS_OT_transform_pro_mode_watcher(bpy.types.Operator):
    bl_idname = "bas.transform_pro_mode_watcher"
    bl_label = "Transform Pro Mode Watcher"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        if _MODE_MODAL_RUNNING["on"]:
            return {"CANCELLED"}
        _MODE_MODAL_RUNNING["on"] = True
        self._window = context.window
        self._last_click_ms = 0
        self._last_click_xy = None
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if context.mode == "OBJECT":
            _MODE_MODAL_RUNNING["on"] = False
            _refresh_transform_pro_gizmo(context)
            return {"FINISHED"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS" and not event.ctrl and not event.shift:
            now_ms = int(time.time() * 1000)
            last_ms = int(getattr(self, "_last_click_ms", 0) or 0)
            last_xy = getattr(self, "_last_click_xy", None)
            cur_xy = (int(getattr(event, "mouse_x", 0)), int(getattr(event, "mouse_y", 0)))
            dist2 = ((cur_xy[0] - last_xy[0]) ** 2 + (cur_xy[1] - last_xy[1]) ** 2) if last_xy else 10**9
            is_double = (now_ms - last_ms) <= _DOUBLE_CLICK_MS and dist2 <= _DOUBLE_CLICK_DIST2
            self._last_click_ms = now_ms
            self._last_click_xy = cur_xy

            if is_double:
                window = getattr(self, "_window", None) or context.window
                area, region = _find_view3d_area_at(window, event.mouse_x, event.mouse_y)
                is_blank = area is not None and _is_blank_for_exit_override(window, area, region, event)
                if is_blank:
                    self._exit_to_object(context, window, area, region)
                    return {"FINISHED"}
        return {"PASS_THROUGH"}

    def _exit_to_object(self, context: bpy.types.Context, window=None, area=None, region=None) -> None:
        try:
            if window is not None and area is not None and region is not None:
                with bpy.context.temp_override(window=window, area=area, region=region):
                    if bpy.context.mode != "OBJECT":
                        bpy.ops.object.mode_set(mode="OBJECT")
            elif context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass
        _MODE_MODAL_RUNNING["on"] = False
        _refresh_transform_pro_gizmo(context)


class BAS_OT_transform_pro_mode_doubleclick(bpy.types.Operator):
    bl_idname = "bas.transform_pro_mode_doubleclick"
    bl_label = "Transform Pro Mode"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return poll_bas_transform_pro_mouse(context)

    def invoke(self, context, event):
        if event.type != "LEFTMOUSE" or event.value != "DOUBLE_CLICK":
            return {"CANCELLED"}
        if event.ctrl and event.shift:
            return {"CANCELLED"}

        target = _target_mode_for(event)
        if target is None:
            return {"CANCELLED"}

        obj = pick_object_under_cursor(context, event)
        if obj is not None and not event.ctrl and not event.shift and _enter_group_at(context, obj):
            return {"FINISHED"}
        if obj is None or obj.type not in MODE_MESH_ONLY:
            return {"CANCELLED"}

        context.view_layer.objects.active = obj
        if not obj.select_get():
            obj.select_set(True)

        # 画板类对象的双击行为: 视频画板进视频编辑, 图像画板/白板进纹理绘制
        if not event.ctrl and not event.shift:
            from ..utils.canvas_type import is_canvas_object, is_video_canvas_object

            if is_video_canvas_object(obj):
                try:
                    bpy.ops.bas.send_video_canvas_to_track(
                        "EXEC_DEFAULT", open_editor=True, skip_existing=True
                    )
                except Exception:
                    return {"CANCELLED"}
                return {"FINISHED"}
            if is_canvas_object(obj):
                target = "TEXTURE_PAINT"
                _activate_canvas_paint_target(obj)

        try:
            bpy.ops.object.mode_set(mode=target)
        except Exception:
            return {"CANCELLED"}

        _refresh_transform_pro_gizmo(context)
        bpy.ops.bas.transform_pro_mode_watcher("INVOKE_DEFAULT")
        return {"FINISHED"}


def _enter_group_at(context: bpy.types.Context, obj: bpy.types.Object) -> bool:
    """Double-click on a group's part: enter the next group level and select what was hit there.

    Inside the innermost group a double-click goes on to edit mode or painting, as before.
    """
    entered = _entered_for(context, obj)
    chain = group_chain(obj)
    if entered is None:
        target = chain[0] if chain else None
    else:
        index = chain.index(entered) if entered in chain else -1
        target = chain[index + 1] if 0 <= index < len(chain) - 1 else None
    if target is None or target is obj:
        return False
    enter_group(target)
    for selected in context.selected_objects:
        selected.select_set(False)
    unit = selection_unit(obj, target)
    select_unit(unit)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    _refresh_transform_pro_gizmo(context)
    return True


classes = (
    BAS_OT_transform_pro_lmb_click,
    BAS_OT_transform_pro_lmb_drag,
    BAS_OT_transform_pro_mode_watcher,
    BAS_OT_transform_pro_mode_doubleclick,
)

register_cls, unregister_cls = bpy.utils.register_classes_factory(classes)
