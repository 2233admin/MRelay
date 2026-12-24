# Ported from InfHeartOS src/transform_tool/tool.py, src/transform_tool/keymap_merge.py, src/transform_tool/object_lock.py, src/transform_tool/object_group.py, src/place_tool/tool.py, src/scatter_tool/tool.py, src/align_object/align_menu.py, src/studio/component/viewport_display.py
# SPDX-License-Identifier: GPL-3.0-only
"""The viewport tools in the left toolbar, their header settings, popovers and menus.

MRelay 变换: a drag slides the selection at its height, Ctrl places it on the surface under the
pointer; the ring turns it, the arrow raises it, the box handles stretch it. MRelay 散布: a brush
that scatters the selected sources over the surface. Registry operations are drawn through
``common.op`` so the catalog contract covers them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy

from ..geometry import arrange, group_ops, grouping, modal, scatter_ops
from .common import Sidebar, op, pending, result_line

ICONS = Path(__file__).resolve().parents[1] / "geometry" / "icons"
_TYPE_ICONS = {
    "MESH": "OUTLINER_OB_MESH",
    "EMPTY": "OUTLINER_OB_EMPTY",
    "LIGHT": "OUTLINER_OB_LIGHT",
    "CAMERA": "OUTLINER_OB_CAMERA",
    "CURVE": "OUTLINER_OB_CURVE",
    "FONT": "OUTLINER_OB_FONT",
}
_LIST_LIMIT = 30

# ---------------------------------------------------------------------------
# Keymap of the transform tool (keymap_merge.py): our clicks first, then Blender's box select
# ---------------------------------------------------------------------------

_PREFIX = (
    ("mrelay.tool_click", {"type": "LEFTMOUSE", "value": "CLICK"}, {"properties": []}),
    ("mrelay.tool_click", {"type": "LEFTMOUSE", "value": "CLICK", "shift": True}, {"properties": []}),
    # Alt+click picks which axis of the object points up when it is placed.
    ("mrelay.tool_axis", {"type": "LEFTMOUSE", "value": "CLICK", "alt": True}, {"properties": []}),
    ("mrelay.tool_drag", {"type": "LEFTMOUSE", "value": "CLICK_DRAG", "shift": True}, {"properties": []}),
    ("mrelay.tool_drag", {"type": "LEFTMOUSE", "value": "CLICK_DRAG", "any": True}, {"properties": []}),
    ("mrelay.tool_double", {"type": "LEFTMOUSE", "value": "DOUBLE_CLICK"}, {"properties": []}),
    ("mrelay.tool_double", {"type": "LEFTMOUSE", "value": "DOUBLE_CLICK", "ctrl": True}, {"properties": []}),
    ("mrelay.tool_double", {"type": "LEFTMOUSE", "value": "DOUBLE_CLICK", "shift": True}, {"properties": []}),
    # Esc leaves an entered group (it passes on otherwise); Ctrl+G groups, Ctrl+Shift+G ungroups; F2 renames a group.
    ("mrelay.geometry_group_exit", {"type": "ESC", "value": "PRESS"}, {"properties": []}),
    *(
        item
        for modifier in ("ctrl", *(("oskey",) if sys.platform == "darwin" else ()))
        for item in (
            ("mrelay.geometry_group", {"type": "G", "value": "PRESS", modifier: True}, {"properties": []}),
            (
                "mrelay.geometry_ungroup",
                {"type": "G", "value": "PRESS", modifier: True, "shift": True},
                {"properties": []},
            ),
        )
    ),
    ("mrelay.tool_group_rename", {"type": "F2", "value": "PRESS"}, {"properties": []}),
    # A right-click remembers what lies under it, then passes on: the context menu offers to unlock it.
    ("mrelay.lock_probe", {"type": "RIGHTMOUSE", "value": "PRESS", "any": True}, {"properties": []}),
)
_SKIP_LMB = {"CLICK", "CLICK_DRAG", "DOUBLE_CLICK", "PRESS"}


def _item(kmi) -> tuple:
    event: dict = {"type": kmi.type, "value": kmi.value}
    if kmi.repeat:
        event["repeat"] = True
    if kmi.any:
        event["any"] = True
    for name in ("shift", "ctrl", "alt", "oskey"):
        if getattr(kmi, name, False):
            event[name] = True
    if kmi.key_modifier and kmi.key_modifier != "NONE":
        event["key_modifier"] = kmi.key_modifier
    if getattr(kmi, "direction", "ANY") not in ("ANY", "AUTO", ""):
        event["direction"] = kmi.direction
    props = []
    if kmi.properties is not None:
        for key in kmi.properties.keys():  # noqa: SIM118  RNA properties iterate as values
            try:
                props.append((key, kmi.properties[key]))
            except (KeyError, TypeError):
                continue
    return (kmi.idname, event, {"properties": props})


def transform_keymap() -> tuple:
    """Our click, drag and group keys first, then Blender's "3D View Tool: Select Box" without its left clicks."""
    entries = list(_PREFIX)
    wm = getattr(bpy.context, "window_manager", None)
    keyconfig = wm.keyconfigs.default if wm is not None else None
    keymap = keyconfig.keymaps.get("3D View Tool: Select Box") if keyconfig is not None else None
    for kmi in keymap.keymap_items if keymap is not None else ():
        if kmi.active and not (kmi.type == "LEFTMOUSE" and kmi.value in _SKIP_LMB):
            entries.append(_item(kmi))
    return tuple(entries)


# ---------------------------------------------------------------------------
# Header settings
# ---------------------------------------------------------------------------


def locked_count(context) -> int:
    view_layer = context.view_layer
    return len(grouping.locked_roots(view_layer.objects, view_layer)) if view_layer is not None else 0


def draw_transform_settings(context, layout) -> None:
    settings = context.scene.mrelay_place
    row = layout.row(align=True)
    row.prop(settings, "snap_surface", icon="SNAP_ON" if settings.snap_surface else "SNAP_OFF")
    layout.prop(settings, "corner_drag", text="")
    layout.prop(settings, "align_mode", text="")
    row = layout.row(align=True)
    row.prop(settings, "duplicate", text="")
    row.prop(settings, "gizmo_alpha_vary", text="", icon="NODE_MATERIAL")
    row.prop(settings, "gizmo_show", text="", icon="OBJECT_ORIGIN")
    layout.popover(panel="MRELAY_PT_place_settings", text="", icon="PREFERENCES")
    layout.popover(panel="MRELAY_PT_locked", text=str(locked_count(context)), icon="LOCKED")
    layout.menu("MRELAY_MT_align", text="", icon="ALIGN_CENTER")


def _random_toggle(row, props, name: str) -> None:
    row.prop(props, name, text="", icon="SORTBYEXT", toggle=True)


def draw_scatter_settings(context, layout) -> None:
    props = context.scene.mrelay_scatter
    layout.prop(props, "show_help", text="", icon="QUESTION", toggle=True)
    row = layout.row(align=True)
    row.prop(props, "radius")
    row.prop(props, "use_pressure_radius", text="", icon="STYLUS_PRESSURE", toggle=True)
    if props.use_pressure_radius:
        row.popover(panel="MRELAY_PT_scatter_pressure_radius", text="")
    _random_toggle(row, props, "use_random_radius")
    if props.use_random_radius:
        row.popover(panel="MRELAY_PT_scatter_random_radius", text="")
    row = layout.row(align=True)
    row.prop(props, "density")
    row.prop(props, "use_pressure_density", text="", icon="STYLUS_PRESSURE", toggle=True)
    if props.use_pressure_density:
        row.popover(panel="MRELAY_PT_scatter_pressure_density", text="")
    _random_toggle(row, props, "use_random_density")
    if props.use_random_density:
        row.popover(panel="MRELAY_PT_scatter_random_density", text="")
    row = layout.row(align=True)
    row.prop(props, "min_dist")
    _random_toggle(row, props, "use_random_min_dist")
    if props.use_random_min_dist:
        row.popover(panel="MRELAY_PT_scatter_random_spacing", text="")
    row = layout.row(align=True)
    row.prop(props, "scale_min", text="缩放")
    row.prop(props, "use_pressure_scale", text="", icon="STYLUS_PRESSURE", toggle=True)
    _random_toggle(row, props, "use_random_scale")
    if props.use_random_scale or props.use_pressure_scale:
        row.popover(panel="MRELAY_PT_scatter_scale", text="")
    row = layout.row(align=True)
    row.prop(props, "use_stacking", text="", icon="MOD_ARRAY", toggle=True)
    row.popover(panel="MRELAY_PT_scatter_sources", text="", icon="OBJECT_DATA")
    row.popover(panel="MRELAY_PT_scatter_settings", text="", icon="PREFERENCES")
    op(row, "geometry.scatter_apply", text="", icon="CHECKMARK")
    op(row, "geometry.scatter_clear", text="", icon="TRASH")


class MRELAY_TL_transform(bpy.types.WorkSpaceTool):
    """拖动即移动；按住 Ctrl 放到光标下的表面上"""

    bl_idname = modal.TOOL
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_label = "MRelay 变换"
    bl_description = "拖动即移动；按住 Ctrl 放到光标下的表面上。拖动圆环旋转、箭头升降、边界框手柄拉伸；Alt+点击选择朝上的轴"
    bl_widget = "MRELAY_GGT_transform"
    bl_icon = (ICONS / "mrelay.transform").as_posix()
    bl_keymap = _PREFIX

    @staticmethod
    def draw_settings(context, layout, tool):
        draw_transform_settings(context, layout)


class MRELAY_TL_scatter(bpy.types.WorkSpaceTool):
    """散布笔刷：在表面拖动散布选中的物体"""

    bl_idname = modal.SCATTER_TOOL
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_label = "MRelay 散布"
    bl_description = "在表面拖动散布选中的物体，Ctrl+拖动擦除；Alt+点击换源，Alt+拖动替换；[ ] 调整半径"
    bl_icon = (ICONS / "mrelay.scatter").as_posix()
    bl_keymap = (
        ("mrelay.scatter_brush", {"type": "MOUSEMOVE", "value": "ANY"}, {"properties": []}),
        ("mrelay.scatter_brush", {"type": "LEFTMOUSE", "value": "PRESS"}, {"properties": []}),
        ("wm.tool_set_by_id", {"type": "ESC", "value": "PRESS"}, {"properties": [("name", modal.TOOL)]}),
    )

    @staticmethod
    def draw_settings(context, layout, tool):
        draw_scatter_settings(context, layout)


# ---------------------------------------------------------------------------
# Popovers
# ---------------------------------------------------------------------------


class _Popover:
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"


class MRELAY_PT_place_settings(_Popover, bpy.types.Panel):
    """放置：按住 Ctrl 拖动时的设置"""

    bl_label = "放置"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.mrelay_place
        layout.prop(settings, "orient")
        if settings.orient == "NORMAL":
            layout.prop(settings, "use_object_axis")
            obj = context.object
            if settings.use_object_axis and obj is not None:
                layout.prop(obj, "mrelay_place_axis", text="上轴")
                layout.prop(obj, "mrelay_place_invert_axis")
            else:
                layout.prop(settings, "axis")
                layout.prop(settings, "invert_axis")
        layout.prop(settings, "ground_place")
        layout.separator()
        layout.label(text="吸附步长")
        col = layout.column(align=True)
        col.prop(settings, "angle_step")
        col.prop(settings, "angle_step_shift")
        col.prop(settings, "angle_step_alt")
        col = layout.column(align=True)
        col.prop(settings, "offset_step")
        col.prop(settings, "offset_step_shift")
        col.prop(settings, "offset_step_alt")
        layout.separator()
        layout.label(text="性能")
        layout.prop(settings, "other_bbox_calc_mode")
        layout.prop(settings, "build_other_inst")
        layout.separator()
        layout.label(text="碰撞")
        layout.prop(settings, "coll_stop")
        layout.prop(settings, "box_alert")
        layout.separator()
        layout.label(text="手柄")
        layout.prop(settings, "gizmo_color")
        layout.prop(settings, "gizmo_alpha")
        layout.prop(settings, "gizmo_scale")
        layout.prop(settings, "move_event_count")


class MRELAY_PT_locked(_Popover, bpy.types.Panel):
    """所有看得到的锁定物体"""

    bl_label = "锁定的物体"
    bl_ui_units_x = 13

    def draw(self, context):
        layout = self.layout
        view_layer = context.view_layer
        rows = grouping.locked_roots(view_layer.objects, view_layer)
        layout.label(text=f"已锁定（{len(rows)}）", icon="LOCKED")
        if rows:
            column = layout.column(align=True)
            for obj in rows[:_LIST_LIMIT]:
                row = column.row(align=True)
                row.label(text=obj.name, icon=_TYPE_ICONS.get(obj.type, "OBJECT_DATA"))
                op(row, "geometry.lock#unlock", text="解锁", names=obj.name)
            if len(rows) > _LIST_LIMIT:
                column.label(text=f"还有 {len(rows) - _LIST_LIMIT} 个")
        else:
            layout.label(text="锁定的物体点不中、拖不动；拖入仍会落在它上面")
        layout.separator()
        row = layout.row(align=True)
        targets = grouping.lock_targets(context.selected_objects, None)
        part = row.row(align=True)
        part.enabled = bool(targets)
        op(part, "geometry.lock#lock", text="锁定选中", names="\n".join(o.name for o in targets))
        part = row.row(align=True)
        part.enabled = bool(rows)
        op(part, "geometry.lock#unlock_all")


class MRELAY_PT_scatter_pressure_radius(_Popover, bpy.types.Panel):
    bl_label = "压感半径"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.scene.mrelay_scatter
        col = layout.column(align=True)
        col.prop(props, "pressure_radius_min", text="最小")
        col.prop(props, "pressure_radius_max", text="最大")
        layout.label(text="笔刷处显示实时压感", icon="INFO")


class MRELAY_PT_scatter_random_radius(_Popover, bpy.types.Panel):
    bl_label = "随机半径"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.scene.mrelay_scatter
        col = layout.column(align=True)
        col.prop(props, "radius", text="最小")
        col.prop(props, "radius_max", text="最大")


class MRELAY_PT_scatter_pressure_density(_Popover, bpy.types.Panel):
    bl_label = "压感密度"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.scene.mrelay_scatter
        col = layout.column(align=True)
        col.prop(props, "pressure_density_min", text="最小")
        col.prop(props, "pressure_density_max", text="最大")
        layout.label(text="笔刷处显示实时压感", icon="INFO")


class MRELAY_PT_scatter_random_density(_Popover, bpy.types.Panel):
    bl_label = "随机密度"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.scene.mrelay_scatter
        col = layout.column(align=True)
        col.prop(props, "density", text="最小")
        col.prop(props, "density_max", text="最大")


class MRELAY_PT_scatter_scale(_Popover, bpy.types.Panel):
    bl_label = "缩放"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.scene.mrelay_scatter
        col = layout.column(align=True)
        col.prop(props, "scale_min", text="最小")
        col.prop(props, "scale_max", text="最大")
        layout.prop(props, "random_scale_axis")


class MRELAY_PT_scatter_random_spacing(_Popover, bpy.types.Panel):
    bl_label = "随机间距"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.scene.mrelay_scatter
        col = layout.column(align=True)
        col.prop(props, "min_dist", text="最小")
        col.prop(props, "min_dist_max", text="最大")


class MRELAY_PT_scatter_random_height(_Popover, bpy.types.Panel):
    bl_label = "随机高度"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.scene.mrelay_scatter
        col = layout.column(align=True)
        col.prop(props, "z_offset", text="最小")
        col.prop(props, "z_offset_max", text="最大")


def draw_sources(context, layout) -> None:
    sources = scatter_ops.sources_of(context)
    layout.label(text="散布源概率", icon="OBJECT_DATA")
    if not sources:
        layout.label(text="选中物体作为散布源，再设置概率", icon="INFO")
        return
    col = layout.column(align=True)
    for obj in sources:
        row = col.row(align=True)
        row.label(text=obj.name)
        row.prop(obj, "mrelay_scatter_weight", text="")
    op(layout, "geometry.scatter_weights")


class MRELAY_PT_scatter_sources(_Popover, bpy.types.Panel):
    bl_label = "散布源"

    def draw(self, context):
        draw_sources(context, self.layout)


class MRELAY_PT_scatter_settings(_Popover, bpy.types.Panel):
    bl_label = "MRelay 散布"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        props = context.scene.mrelay_scatter
        layout.label(text="笔刷", icon="BRUSH_DATA")
        layout.prop(props, "radius")
        layout.prop(props, "use_pressure_radius")
        if props.use_pressure_radius:
            col = layout.column(align=True)
            col.prop(props, "pressure_radius_min", text="压感最小")
            col.prop(props, "pressure_radius_max", text="最大")
        layout.prop(props, "use_random_radius")
        if props.use_random_radius:
            layout.prop(props, "radius_max")
        layout.prop(props, "density")
        layout.prop(props, "use_pressure_density")
        if props.use_pressure_density:
            col = layout.column(align=True)
            col.prop(props, "pressure_density_min", text="压感最小")
            col.prop(props, "pressure_density_max", text="最大")
        layout.prop(props, "use_random_density")
        if props.use_random_density:
            layout.prop(props, "density_max")
        layout.prop(props, "min_dist")
        layout.prop(props, "use_random_min_dist")
        if props.use_random_min_dist:
            layout.prop(props, "min_dist_max")
        layout.prop(props, "avoid_overlap")
        if props.avoid_overlap:
            layout.prop(props, "overlap_factor")
        layout.prop(props, "use_stacking")
        layout.separator()
        layout.label(text="变换", icon="ORIENTATION_GLOBAL")
        layout.prop(props, "use_pressure_scale")
        layout.prop(props, "use_random_scale")
        col = layout.column(align=True)
        if props.use_random_scale or props.use_pressure_scale:
            col.prop(props, "scale_min")
            col.prop(props, "scale_max")
            if props.use_random_scale:
                layout.prop(props, "random_scale_axis")
        else:
            col.prop(props, "scale_min", text="缩放")
        layout.prop(props, "z_offset")
        layout.prop(props, "use_random_height")
        if props.use_random_height:
            layout.prop(props, "z_offset_max")
        layout.prop(props, "align_normal")
        layout.prop(props, "random_rotation")
        layout.prop(props, "tilt_max")
        layout.separator()
        layout.label(text="过滤", icon="FILTER")
        layout.prop(props, "limit_to_surface")
        layout.prop(props, "use_slope_limit")
        if props.use_slope_limit:
            layout.prop(props, "slope_limit")
        layout.prop(props, "use_height_limit")
        if props.use_height_limit:
            col = layout.column(align=True)
            col.prop(props, "height_min")
            col.prop(props, "height_max")
        layout.separator()
        layout.label(text="密度蒙版", icon="TEXTURE")
        layout.prop(props, "use_mask")
        if props.use_mask:
            layout.template_ID(props, "mask_image", open="image.open")
            layout.prop(props, "mask_invert")
        layout.separator()
        draw_sources(context, layout)
        layout.separator()
        layout.prop(props, "duplicate")
        layout.prop(props, "ring_color")
        layout.prop(props, "ring_color_erase")


class MRELAY_PT_viewport_display(_Popover, bpy.types.Panel):
    """视口可见性：空物体、关系线、图片平面标注、变换手柄"""

    bl_label = "视口显示"

    def draw(self, context):
        layout = self.layout
        space = context.space_data
        overlay = getattr(space, "overlay", None)
        if overlay is not None:
            layout.prop(overlay, "show_relationship_lines", text="关系线")
            layout.prop(overlay, "show_extras", text="空物体与辅助物体")
            layout.prop(overlay, "show_bones", text="骨骼")
            layout.prop(overlay, "show_outline_selected", text="选中轮廓")
        settings = context.scene.mrelay_place
        layout.prop(settings, "show_image_hud")
        layout.prop(settings, "gizmo_show")


# ---------------------------------------------------------------------------
# Menus
# ---------------------------------------------------------------------------


class MRELAY_MT_align(bpy.types.Menu):
    """物体对齐的更多入口"""

    bl_idname = "MRELAY_MT_align"
    bl_label = "物体对齐"

    def draw(self, context):
        layout = self.layout
        layout.operator_context = "INVOKE_DEFAULT"
        layout.label(text="视图对齐")
        for mode in arrange.VIEW_ALIGN_MODES:
            op(layout, "geometry.align_view#" + mode)
        layout.separator()
        op(layout, "geometry.center_view#horizontal")
        op(layout, "geometry.center_view#vertical")
        row = layout.row()
        row.enabled = len(context.selected_objects) >= 2
        op(row, "geometry.distribute_view#horizontal")
        row = layout.row()
        row.enabled = len(context.selected_objects) >= 2
        op(row, "geometry.distribute_view#vertical")
        layout.separator()
        op(layout, "geometry.align#align")
        row = layout.row()
        row.enabled = len(context.selected_objects) >= 2
        op(row, "geometry.align#distribute")
        op(layout, "geometry.align#world")
        op(layout, "geometry.align#active")
        op(layout, "geometry.align#cursor")
        layout.separator()
        for mode in ("row", "column", "grid"):
            op(layout, "geometry.pack#" + mode)
        layout.separator()
        for axis in ("length", "width", "overall"):
            op(layout, "geometry.match_size#" + axis)


def draw_context_menu(self, context) -> None:
    """Lock, unlock and group entries at the top of the object context menu while the transform tool is on."""
    layout = self.layout
    view_layer = context.view_layer
    if context.mode != "OBJECT" or view_layer is None:
        return
    tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
    if tool is None or tool.idname != modal.TOOL:
        return
    at, under = modal.probed(context)
    if at is not None:
        op(layout, "geometry.lock#unlock", text=f"解锁「{at.name}」", names=at.name)
    targets = grouping.lock_targets(context.selected_objects, under)
    if len(targets) == 1:
        text = f"锁定「{targets[0].name}」"
    elif targets:
        text = f"锁定 {len(targets)} 个物体"
    else:
        text = "锁定"
    if targets or at is None:
        row = layout.row()
        row.enabled = bool(targets)
        op(row, "geometry.lock#lock", text=text, names="\n".join(o.name for o in targets))
    others = [o for o in grouping.locked_roots(view_layer.objects, view_layer) if o != at]
    if others:
        op(
            layout,
            "geometry.lock#unlock_all",
            text=f"全部解锁（{len(others) + (1 if at is not None else 0)}）",
        )
    if group_ops.groupable(context):
        op(layout, "geometry.group")
    if group_ops.ungroupable(context):
        op(layout, "geometry.ungroup")
    if group_ops.renameable(context) is not None:
        layout.operator("mrelay.tool_group_rename", text="重命名组", icon="SORTALPHA")
    layout.separator()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


class MRELAY_PT_production_viewport(Sidebar, bpy.types.Panel):
    bl_label = "视口工具"
    bl_parent_id = "MRELAY_PT_production"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.operator("wm.tool_set_by_id", text="变换", icon="OBJECT_ORIGIN").name = modal.TOOL
        row.operator("wm.tool_set_by_id", text="散布", icon="PARTICLEMODE").name = modal.SCATTER_TOOL
        row.popover(panel="MRELAY_PT_viewport_display", text="", icon="HIDE_OFF")
        if pending(layout, "viewport"):
            return
        op(layout, "geometry.place_on_surface")
        layout.label(text="对齐与排布")
        grid = layout.grid_flow(columns=3, even_columns=True, align=True)
        for mode in arrange.VIEW_ALIGN_MODES:
            op(grid, "geometry.align_view#" + mode)
        row = layout.row(align=True)
        op(row, "geometry.align#distribute")
        op(row, "geometry.pack#row")
        op(row, "geometry.pack#grid")
        row = layout.row(align=True)
        op(row, "geometry.match_size#overall")
        layout.operator("mrelay.arrange", text="排列成网格（缓动）", icon="SNAP_GRID").mode = "GRID"
        layout.menu("MRELAY_MT_align", text="更多对齐…", icon="ALIGN_CENTER")
        layout.label(text="组与锁定")
        row = layout.row(align=True)
        op(row, "geometry.group")
        op(row, "geometry.ungroup")
        op(row, "geometry.group_exit")
        row = layout.row(align=True)
        op(row, "geometry.lock#lock")
        op(row, "geometry.lock#unlock_all")
        layout.label(text="散布")
        row = layout.row(align=True)
        op(row, "geometry.scatter_apply")
        op(row, "geometry.scatter_clear")
        layout.label(text="白板")
        grid = layout.grid_flow(columns=3, even_columns=True, align=True)
        for key in group_ops.WHITEBOARD_PRESETS:
            op(grid, "geometry.add_whiteboard#" + key)
        result_line(layout, "viewport")


popovers = (
    MRELAY_PT_place_settings,
    MRELAY_PT_locked,
    MRELAY_PT_scatter_pressure_radius,
    MRELAY_PT_scatter_random_radius,
    MRELAY_PT_scatter_pressure_density,
    MRELAY_PT_scatter_random_density,
    MRELAY_PT_scatter_scale,
    MRELAY_PT_scatter_random_spacing,
    MRELAY_PT_scatter_random_height,
    MRELAY_PT_scatter_sources,
    MRELAY_PT_scatter_settings,
    MRELAY_PT_viewport_display,
)
classes = (*popovers, MRELAY_PT_production_viewport)


def register():
    bpy.utils.register_class(MRELAY_MT_align)
    MRELAY_TL_transform.bl_keymap = transform_keymap()
    bpy.utils.register_tool(MRELAY_TL_transform, separator=True)
    bpy.utils.register_tool(MRELAY_TL_scatter, after={modal.TOOL})
    bpy.types.VIEW3D_MT_object_context_menu.prepend(draw_context_menu)


def unregister():
    bpy.types.VIEW3D_MT_object_context_menu.remove(draw_context_menu)
    bpy.utils.unregister_tool(MRELAY_TL_scatter)
    bpy.utils.unregister_tool(MRELAY_TL_transform)
    bpy.utils.unregister_class(MRELAY_MT_align)
