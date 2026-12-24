# SPDX-License-Identifier: GPL-3.0-only
"""神之一手: the 3D viewport object context menu. Lists registry operations that run without input,
and hands the selection to the planner. Only registry operations are called from here."""

from __future__ import annotations

import bpy

from ..blender import operators, prefs
from ..core.ops import REGISTRY
from . import logic as ui_logic


class MRELAY_MT_selection(bpy.types.Menu):
    bl_idname = "MRELAY_MT_selection"
    bl_label = "MRelay"

    def draw(self, context):
        layout = self.layout
        for op in ui_logic.menu_ops(REGISTRY.all()):
            layout.operator(operators.idname(op), text=op.label)
        layout.separator()
        layout.operator(MRELAY_OT_agent_from_selection.bl_idname, text="交给 Agent…", icon="COMMUNITY")


class MRELAY_OT_agent_from_selection(bpy.types.Operator):
    bl_idname = "mrelay.agent_from_selection"
    bl_label = "交给 Agent"
    bl_description = "以当前选区为上下文，打开规划对话框"
    bl_options = {"REGISTER"}

    brief: bpy.props.StringProperty(name="需求", maxlen=8192)
    team: bpy.props.BoolProperty(name="团队协作", default=False)
    demo: bpy.props.BoolProperty(name="演示回放", default=False)

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        items = [(obj.name, obj.type) for obj in context.selected_objects]
        active = context.active_object.name if context.active_object else ""
        self.brief = "围绕选区规划：" + ui_logic.selection_brief(items, active)
        return context.window_manager.invoke_props_dialog(self, title="交给 Agent")

    def execute(self, context):
        raw = {"brief": self.brief, "team": self.team, "demo": self.demo, "skill": ""}
        result = REGISTRY.invoke(
            "plan.draft", raw, context, actor="human", log_path=prefs.log_dir() / "runs.jsonl"
        )
        self.report({"INFO"} if result.ok else {"ERROR"}, result.message)
        for hook in operators.after_run:
            hook(context)
        return {"FINISHED"} if result.ok else {"CANCELLED"}


def _draw(self, context):
    self.layout.separator()
    self.layout.menu(MRELAY_MT_selection.bl_idname)


classes = (MRELAY_MT_selection, MRELAY_OT_agent_from_selection)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_MT_object_context_menu.append(_draw)


def unregister():
    bpy.types.VIEW3D_MT_object_context_menu.remove(_draw)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
