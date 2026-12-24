"""Host side of the native backend: finds the open Studio and shows its controls in Blender's own UI."""

import bpy

from ..utils import get_pref

SETTINGS = ("mr_show_chat", "mr_show_input", "mr_show_hint", "mr_assets_first")


def current(context, include_hidden=False):
    """The Studio running in this viewport; a hidden one only when asked for."""
    from ..studio.ops import AIStudioEntry

    if context.area is None:
        return None
    pool = AIStudioEntry.entry_pool
    own = pool.get(AIStudioEntry._rna_pointer(context.area))
    for app in [own] if own is not None else list(pool.values()):
        if app.is_closed() or (app is not own and not app.is_owned_context(context)):
            continue
        if include_hidden or app.interface_visible:
            return app
    return None


class MRELAY_STUDIO_OT_workspace(bpy.types.Operator):
    bl_idname = "mrelay_studio.workspace"
    bl_label = "MRelay 工作台"
    bl_description = "打开或隐藏工作台，或切换场景专注"
    action: bpy.props.EnumProperty(items=[("window", "工作台", ""), ("focus", "场景专注", "")])

    def execute(self, context):
        if self.action == "window":
            return bpy.ops.bas.open_ai_studio("INVOKE_DEFAULT")
        app = current(context)
        if app is None:
            self.report({"WARNING"}, "请先打开工作台")
            return {"CANCELLED"}
        app.toggle_scene_mode()
        context.area.tag_redraw()
        return {"FINISHED"}


class _Viewport:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"


class MRELAY_PT_studio(_Viewport, bpy.types.Panel):
    bl_label = "制作工具"
    bl_order = 10
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        row = self.layout.row(align=True)
        row.operator("mrelay_studio.workspace", text="工作台", icon="WINDOW").action = "window"
        row.popover(panel="MRELAY_PT_plan", text="制作计划", icon="PRESET")
        self.layout.prop(context.window_manager.mrelay, "root")


class MRELAY_PT_plan(bpy.types.Panel):
    bl_label = "制作计划"
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_ui_units_x = 20

    def draw(self, context):
        from ...native.production.studio import MR_PT_workspace

        MR_PT_workspace.draw(self, context)

    def draw_plan(self, context):
        from ...native.production.studio import MR_PT_workspace

        MR_PT_workspace.draw_plan(self, context)


class MRELAY_PT_studio_view(bpy.types.Panel):
    bl_label = "工作台显示"
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"

    def draw(self, context):
        pref = get_pref()
        for key in SETTINGS:
            self.layout.prop(pref, key)
        self.layout.prop(pref, "mr_external")
        self.layout.operator("mrelay.restore_studio", icon="FILE_REFRESH")


def draw_header(self, context):
    row = self.layout.row(align=True)
    app = current(context)
    if app is not None:
        row.operator("mrelay_studio.workspace", text="", icon="FULLSCREEN_ENTER",
                     depress=app.scene_mode).action = "focus"
    row.popover(panel="MRELAY_PT_studio_view", text="", icon="DOWNARROW_HLT")


classes = (MRELAY_STUDIO_OT_workspace, MRELAY_PT_studio, MRELAY_PT_plan, MRELAY_PT_studio_view)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_HT_header.append(draw_header)


def unregister():
    bpy.types.VIEW3D_HT_header.remove(draw_header)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
