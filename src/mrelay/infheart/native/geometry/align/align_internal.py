# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/align_object/align_internal.py
# MRelay 2026-12-14: ported selection, controls, display and module names for the native workspace.
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty
from mathutils import Matrix

from .align_props_constants import (
    ALIGN_METHOD_PROPERTY,
    AXIS_ENUM_PROPERTY,
    DEFAULT_XYZ_ENUM,
    ENUM_DISTRIBUTION_MODE,
    ENUM_DISTRIBUTION_SORTED_AXIS,
)
from .to_align import ToAlign
from .to_distribution import ToDistribution
from .to_matrix_get import get_matrix
from ..support import PROP_TCTX, DEFAULT_TCTX
from ..utils.object_group import containing_unit, selection_units



class MRELAY_OT_align_object(bpy.types.Operator):
    """物体对齐：包围盒对齐、等距分布、对齐到世界原点/活动物体/游标。"""

    bl_idname = "mrelay.align_object"
    bl_label = "物体对齐"
    bl_options = {"REGISTER", "UNDO"}

    align_mode: EnumProperty(
        name="Mode",
        items=[
            ("ALIGN", "对齐", "Align bounding boxes"),
            ("DISTRIBUTION", "Distribute", "Even spacing along an axis"),
            ("ORIGINAL", "World", "Align to world origin"),
            ("ACTIVE", "Active", "Align to active object"),
            ("CURSOR", "Cursor", "Align to 3D cursor"),
        ],
        default="ALIGN",
        translation_context=DEFAULT_TCTX,
    )

    align_location: BoolProperty(name="位置", default=True, translation_context=DEFAULT_TCTX)
    align_rotation: BoolProperty(name="旋转", default=True, translation_context=DEFAULT_TCTX)
    align_scale: BoolProperty(name="缩放", default=False, translation_context=DEFAULT_TCTX)

    align_location_axis: EnumProperty(**AXIS_ENUM_PROPERTY, default={"X", "Y", "Z"}, translation_context=PROP_TCTX)
    align_rotation_axis: EnumProperty(**AXIS_ENUM_PROPERTY, default={"X", "Y", "Z"}, translation_context=PROP_TCTX)
    align_scale_axis: EnumProperty(**AXIS_ENUM_PROPERTY, default={"X", "Y", "Z"}, translation_context=PROP_TCTX)

    align_x_method: EnumProperty(name="X", **ALIGN_METHOD_PROPERTY, translation_context=DEFAULT_TCTX)
    align_y_method: EnumProperty(name="Y", **ALIGN_METHOD_PROPERTY, translation_context=DEFAULT_TCTX)
    align_z_method: EnumProperty(name="Z", **ALIGN_METHOD_PROPERTY, translation_context=DEFAULT_TCTX)

    distribution_sorted_axis: EnumProperty(
        name="排序轴",
        items=ENUM_DISTRIBUTION_SORTED_AXIS,
        default="0",
        translation_context=PROP_TCTX,
    )
    distribution_mode: EnumProperty(
        name="分布",
        items=ENUM_DISTRIBUTION_MODE,
        default="FIXED",
        translation_context=PROP_TCTX,
    )
    distribution_adjustment_value: FloatProperty(
        name="间距",
        description="Interval for adjustment mode",
        default=1.0,
        min=0.0001,
        translation_context=PROP_TCTX,
    )

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and len(context.selected_objects) > 0

    def invoke(self, context, event):
        del event
        if self.align_mode == "DISTRIBUTION" and len(selection_units(context.selected_objects)) < 2:
            self.report({"WARNING"}, "分布需要至少选择两个物体")
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        del context
        layout = self.layout
        if self.align_mode == "DISTRIBUTION":
            col = layout.column(align=True)
            col.label(text="排序轴")
            col.prop(self, "distribution_sorted_axis", expand=True)
            layout.separator()
            row = col.row()
            row.label(text="位置轴")
            row.prop(self, "align_location_axis")
            if self.distribution_mode == "ADJUSTMENT":
                layout.prop(self, "distribution_adjustment_value")
            layout.row().prop(self, "distribution_mode", expand=True)
        elif self.align_mode == "ALIGN":
            col = layout.column()
            row = col.row()
            row.label(text="X")
            row.active = "X" in self.align_location_axis
            row.prop(self, "align_x_method", expand=True)
            row = col.row()
            row.label(text="Y")
            row.active = "Y" in self.align_location_axis
            row.prop(self, "align_y_method", expand=True)
            row = col.row()
            row.label(text="Z")
            row.active = "Z" in self.align_location_axis
            row.prop(self, "align_z_method", expand=True)
            layout.separator()
            layout.row().prop(self, "align_location_axis")
        else:
            row = layout.row()
            row.prop(self, "align_location")
            rr = row.row()
            rr.active = self.align_location
            rr.prop(self, "align_location_axis")
            row = layout.row()
            row.prop(self, "align_rotation")
            rr = row.row()
            rr.active = self.align_rotation
            rr.prop(self, "align_rotation_axis")
            row = layout.row()
            row.prop(self, "align_scale")
            rr = row.row()
            rr.active = self.align_scale
            rr.prop(self, "align_scale_axis")

    def execute(self, context):
        context.view_layer.update()
        if self.align_mode == "ALIGN":
            ToAlign.align_to_align(self, context)
        elif self.align_mode == "DISTRIBUTION":
            if len(selection_units(context.selected_objects)) < 2:
                self.report({"WARNING"}, "分布需要至少选择两个物体")
                return {"CANCELLED"}
            ToDistribution.align_to_distribution(self, context)
        elif self.align_mode == "ORIGINAL":
            self._align_to_original(context)
        elif self.align_mode == "ACTIVE":
            self._align_to_active(context)
        elif self.align_mode == "CURSOR":
            self._align_to_cursor(context)
        else:
            self.report({"ERROR"}, f"未知模式: {self.align_mode}")
            return {"CANCELLED"}
        context.view_layer.update()
        return {"FINISHED"}

    def _align_to_original(self, context):
        for obj in selection_units(context.selected_objects):
            mat = get_matrix(self, obj.matrix_world, Matrix())
            context.view_layer.update()
            obj.matrix_world = mat
            context.view_layer.update()

    def _align_to_active(self, context):
        units = selection_units(context.selected_objects)
        active = containing_unit(units, context.active_object) or units[0]
        for obj in selection_units(context.selected_objects):
            mat = get_matrix(self, obj.matrix_world, active.matrix_world)
            context.view_layer.update()
            obj.matrix_world = mat
            context.view_layer.update()

    def _align_to_cursor(self, context):
        for obj in selection_units(context.selected_objects):
            mat = get_matrix(self, obj.matrix_world, context.scene.cursor.matrix)
            context.view_layer.update()
            obj.matrix_world = mat
            context.view_layer.update()
