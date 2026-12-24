# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/align_object/align_menu.py
# MRelay 2026-12-14: ported selection, controls, display and module names for the native workspace.
import bpy

from .align_internal import MRELAY_OT_align_object
from .align_object_by_view import MRELAY_OT_object_align_by_view


class MRELAY_MT_object_align_more(bpy.types.Menu):
    bl_label = "物体对齐"
    bl_idname = "MRELAY_MT_object_align_more"

    def draw(self, context):
        layout = self.layout
        layout.operator_context = "INVOKE_DEFAULT"

        layout.label(text="视图对齐")
        layout.operator_enum(MRELAY_OT_object_align_by_view.bl_idname, "align_mode")
        layout.separator()

        row = layout.row()
        row.enabled = len(context.selected_objects) >= 2
        op = row.operator(MRELAY_OT_align_object.bl_idname, text="物体分布…")
        op.align_mode = "DISTRIBUTION"

        op = layout.operator(MRELAY_OT_align_object.bl_idname, text="对齐到世界原点…")
        op.align_mode = "ORIGINAL"

        op = layout.operator(MRELAY_OT_align_object.bl_idname, text="对齐到活动物体…")
        op.align_mode = "ACTIVE"

        op = layout.operator(MRELAY_OT_align_object.bl_idname, text="对齐到游标…")
        op.align_mode = "CURSOR"
