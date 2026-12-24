# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/transform_tool/object_group.py
# MRelay 2026-12-14: ported selection, controls, display and module names for the native workspace.
"""Group and ungroup objects, enter and leave groups: the operators behind the toolbar, menu and keys.

A group is an Empty marked ``mrelay_group`` holding its parts (``utils/object_group.py``).
Grouping places the Empty at the parts' bottom centre and keeps every part where it
stands; ungrouping hangs the parts back on the group's parent and removes the Empty.
"""
from __future__ import annotations

import bpy
from mathutils import Matrix, Vector

from ..support import DEFAULT_TCTX, OPS_TCTX, _T
from ..utils.group_display import settle_group_empty
from ..utils.object_group import (GROUP_PROP, entered_group, enter_group, expand_selection, group_chain, inside,
                                  is_group, leave_group, select_unit, selection_units, unit_members)

# A new group's Empty is called "组" in the interface language; Blender numbers repeats ("组.001").
_GEOMETRY = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME", "GPENCIL",
                       "GREASEPENCIL"})


def _bottom_centre(objects) -> tuple[Vector, float]:
    """The bottom centre of the objects' world box, and the box's largest side."""
    parts = [obj for unit in objects for obj in unit_members(unit) if obj.type in _GEOMETRY]
    if parts:
        points = [obj.matrix_world @ Vector(corner) for obj in parts for corner in obj.bound_box]
    else:
        points = [obj.matrix_world.translation for obj in objects]
    low = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    high = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    return Vector(((low.x + high.x) * .5, (low.y + high.y) * .5, low.z)), max((high - low).to_tuple())


def _reparent(obj: bpy.types.Object, parent: bpy.types.Object | None) -> None:
    """Hang ``obj`` on ``parent`` where it stands in the world."""
    world = obj.matrix_world.copy()
    obj.parent = parent
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_world = world


def group_objects(context: bpy.types.Context, units: list[bpy.types.Object], name: str = "") -> bpy.types.Object:
    """Put ``units`` under a new group Empty (named ``name``, else 组 in the interface language) and return it."""
    parents = {unit.parent for unit in units}
    parent = parents.pop() if len(parents) == 1 else None
    anchor = context.view_layer.objects.active
    if anchor is None or anchor not in units and not any(inside(anchor, unit) for unit in units):
        anchor = units[0]
    collection = anchor.users_collection[0] if anchor.users_collection else context.collection
    location, size = _bottom_centre(units)
    group = bpy.data.objects.new(name or _T("组"), None)
    group.empty_display_type = "PLAIN_AXES"
    group.empty_display_size = max(0.1, size * .1)
    group[GROUP_PROP] = 1
    collection.objects.link(group)
    if parent is not None:
        group.parent = parent
    group.matrix_world = Matrix.Translation(location)
    context.view_layer.update()
    for unit in units:
        _reparent(unit, group)
    settle_group_empty(group)
    context.view_layer.update()
    return group


def adopt_group(context: bpy.types.Context, root: bpy.types.Object) -> bpy.types.Object:
    """Make an Empty that already holds parts a group, as Ctrl+G would have made it: marked, standing at its parts'
    bottom centre (its turn kept), every part where it stands, its cross settled like a new group's."""
    parts = list(root.children)
    kept = [part.matrix_world.copy() for part in parts]
    location, size = _bottom_centre(parts)
    world = root.matrix_world.copy()
    world.translation = location
    root.matrix_world = world
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = max(0.1, size * .1)
    root[GROUP_PROP] = 1
    context.view_layer.update()
    for part, where in zip(parts, kept):
        part.matrix_parent_inverse = Matrix.Identity(4)
        part.matrix_world = where
    settle_group_empty(root)
    context.view_layer.update()
    return root


def ungroup(context: bpy.types.Context, group: bpy.types.Object) -> list[bpy.types.Object]:
    """Hang a group's parts on its parent, remove the group's Empty and return the parts."""
    parts = list(group.children)
    for part in parts:
        _reparent(part, group.parent)
    bpy.data.objects.remove(group, do_unlink=True)
    context.view_layer.update()
    return parts


def groupable(context: bpy.types.Context) -> list[bpy.types.Object]:
    """The selection units a Group would gather: two or more, or one object that is not a group yet."""
    if context.mode != "OBJECT" or context.view_layer is None:
        return []
    units = selection_units(context.selected_objects)
    if len(units) >= 2 or len(units) == 1 and not is_group(units[0]):
        return units
    return []


def ungroupable(context: bpy.types.Context) -> list[bpy.types.Object]:
    """The selected groups an Ungroup would dissolve."""
    if context.mode != "OBJECT" or context.view_layer is None:
        return []
    return [unit for unit in selection_units(context.selected_objects) if is_group(unit)]


def renameable(context: bpy.types.Context) -> bpy.types.Object | None:
    """The group a Rename would name: the selection is exactly one group."""
    if context.mode != "OBJECT" or context.view_layer is None:
        return None
    units = selection_units(context.selected_objects)
    return units[0] if len(units) == 1 and is_group(units[0]) else None


def _in_object_mode(context: bpy.types.Context) -> bool:
    return context.mode == "OBJECT" and context.view_layer is not None


class MRELAY_OT_group_objects(bpy.types.Operator):
    bl_idname = "mrelay.group_objects"
    bl_label = "编组"
    bl_description = "保留世界位置，把选中物体组合到同一父级"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    # Available throughout Object Mode, so Ctrl+G never falls through to Blender's New Collection: with
    # nothing to group it says why. The menu and toolbar show the entry only when it applies.
    @classmethod
    def poll(cls, context):
        return _in_object_mode(context)

    def execute(self, context):
        units = groupable(context)
        if not units:
            selected = selection_units(context.selected_objects)
            self.report({"WARNING"}, _T("已成组") if selected
                        else _T("请选择要编组的物体"))
            return {"CANCELLED"}
        active = context.view_layer.objects.active
        if any(not unit.is_editable or unit.library or unit.animation_data or unit.constraints or unit.parent_type!='OBJECT' for unit in units):
            self.report({'WARNING'},'请选择可编辑、无动画及约束的普通物体')
            return {'CANCELLED'}
        context.view_layer.update()
        group = group_objects(context, units)
        select_unit(group)
        if active is None or not active.select_get():
            context.view_layer.objects.active = group
        self.report({"INFO"}, _T("已编组 {count} 个对象").format(count=len(units)))
        return {"FINISHED"}


class MRELAY_OT_ungroup_objects(bpy.types.Operator):
    bl_idname = "mrelay.ungroup_objects"
    bl_label = "解组"
    bl_description = "解组并选择组内各部件"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    # Like Group, it takes Ctrl+Shift+G throughout Object Mode and says when there is no group to dissolve.
    @classmethod
    def poll(cls, context):
        return _in_object_mode(context)

    @classmethod
    def description(cls, context, properties):
        groups = ungroupable(context) if context is not None else []
        if any(group.get("mrelay_assembly_id") for group in groups):
            return bpy.app.translations.pgettext_tip(
                "解组后保留部件的世界位置",
                OPS_TCTX)
        return bpy.app.translations.pgettext_tip(cls.bl_description, OPS_TCTX)

    def execute(self, context):
        groups = ungroupable(context)
        if not groups:
            self.report({"WARNING"}, _T("请先选择组"))
            return {"CANCELLED"}
        entered = entered_group(context.view_layer.objects)
        if entered is not None and entered in groups:
            leave_group()
        active = context.view_layer.objects.active
        if any(group.type!='EMPTY' or not group.is_editable or group.library or
               len(group.users_scene)>1 or group.animation_data or group.constraints or
               any(not part.is_editable or part.library or part.constraints or part.animation_data for part in group.children)
               for group in groups):
            self.report({'WARNING'},'请选择独立且可编辑的静态组')
            return {'CANCELLED'}
        if active in groups:active=None
        for group in groups:
            for part in ungroup(context, group):
                select_unit(part)
        if active is None or active.name not in context.view_layer.objects:
            selected = context.selected_objects
            context.view_layer.objects.active = selected[0] if selected else None
        self.report({"INFO"}, _T("已解散 {count} 个组").format(count=len(groups)))
        return {"FINISHED"}


class MRELAY_OT_group_exit(bpy.types.Operator):
    """Leave the group being edited: the whole group is selected again"""
    bl_idname = "mrelay.group_exit"
    bl_label = "退出组"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return (context.mode == "OBJECT" and context.view_layer is not None
                and entered_group(context.view_layer.objects) is not None)

    def execute(self, context):
        entered = entered_group(context.view_layer.objects)
        if entered is None:
            return {"CANCELLED"}
        chain = group_chain(entered)
        outer = chain[-2] if len(chain) > 1 else None
        enter_group(outer)
        for obj in context.selected_objects:
            obj.select_set(False)
        select_unit(entered)
        expand_selection((entered,), outer)
        return {"FINISHED"}


class MRELAY_OT_group_rename(bpy.types.Operator):
    bl_idname = "mrelay.group_rename"
    bl_label = "重命名组"
    bl_description = "重命名选中的组"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    name: bpy.props.StringProperty(name="Name", options={"SKIP_SAVE"}, maxlen=255, translation_context=DEFAULT_TCTX)

    @classmethod
    def poll(cls, context):
        return renameable(context) is not None

    def invoke(self, context, event):
        group = renameable(context)
        if group is None:
            return {"CANCELLED"}
        self.name = group.name
        options = {"title": _text("重命名组")} if bpy.app.version >= (4, 1, 0) else {}
        return context.window_manager.invoke_props_dialog(self, width=320, **options)

    def draw(self, context):
        layout = self.layout
        layout.activate_init = True
        layout.prop(self, "name", text="")

    def execute(self, context):
        group = renameable(context)
        name = self.name.strip()
        if group is None or not name:
            return {"CANCELLED"}
        group.name = name
        return {"FINISHED"}


def draw_context_menu(layout: bpy.types.UILayout, context: bpy.types.Context) -> None:
    """Group, Ungroup and Rename Group in the object context menu, when they apply."""
    if groupable(context):
        layout.operator(MRELAY_OT_group_objects.bl_idname, text=_text("编组"), icon="GROUP", translate=False)
    if ungroupable(context):
        layout.operator(MRELAY_OT_ungroup_objects.bl_idname, text=_text("解组"), icon="X", translate=False)
    if renameable(context) is not None:
        layout.operator(MRELAY_OT_group_rename.bl_idname, text=_text("重命名组"), icon="SORTALPHA", translate=False)


def _text(msgid: str) -> str:
    return bpy.app.translations.pgettext_iface(msgid, OPS_TCTX)


classes = (MRELAY_OT_group_objects, MRELAY_OT_ungroup_objects, MRELAY_OT_group_exit, MRELAY_OT_group_rename)
register, unregister = bpy.utils.register_classes_factory(classes)
