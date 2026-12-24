from __future__ import annotations

import bpy

from ..blender import prefs
from ..scene.ops import origin_of
from .common import Sidebar, draw_log, op, pending, result_line


class MRELAY_PT_project(Sidebar, bpy.types.Panel):
    bl_label = "项目与场景"
    bl_order = 0

    def draw_header(self, context):
        self.layout.label(icon="FILE_FOLDER")

    def draw(self, context):
        layout = self.layout
        root = prefs.get().project_root
        row = layout.row(align=True)
        row.label(text=root or "未设置项目目录", icon="NONE" if root else "ERROR")
        op(row, "project.set_root", text="")
        if root:
            row.operator("wm.path_open", text="", icon="FILEBROWSER").filepath = bpy.path.abspath(root)
        if context.window:
            layout.template_ID(context.window, "scene")


class MRELAY_PT_project_scene(Sidebar, bpy.types.Panel):
    bl_label = "场景"
    bl_parent_id = "MRELAY_PT_project"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "scene"):
            return
        row = layout.row(align=True)
        op(row, "scene.new")
        op(row, "scene.duplicate")
        row = layout.row(align=True)
        op(row, "scene.rename")
        op(row, "scene.link_origin")
        op(layout, "scene.link_selected")
        row = layout.row(align=True)
        op(row, "scene.open_map")
        op(row, "scene.sync_map")
        origin = origin_of(context.scene)
        if origin is not None:
            op(layout, "scene.switch", text=f"返回 {origin.name}", scene=origin.name)
        result_line(layout, "scene")


class MRELAY_PT_project_assets(Sidebar, bpy.types.Panel):
    bl_label = "资产与历史"
    bl_parent_id = "MRELAY_PT_project"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "assets"):
            return
        row = layout.row(align=True)
        op(row, "project.ingest_inbox")
        op(row, "project.import_file")
        row = layout.row(align=True)
        op(row, "project.snapshot#glb")
        op(row, "project.snapshot#render")
        draw_log(layout, context, "jobs", "JOBS", "还没有任务记录")
        state = context.window_manager.mrelay_ui
        if 0 <= state.jobs_index < len(state.jobs) and state.jobs[state.jobs_index].ok:
            job = state.jobs[state.jobs_index].key
            row = layout.row(align=True)
            op(row, "project.import_result", job=job)
            op(row, "project.import_result#separate", job=job)
        result_line(layout, "assets")


class MRELAY_PT_project_board(Sidebar, bpy.types.Panel):
    bl_label = "参考画板"
    bl_parent_id = "MRELAY_PT_project"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        if pending(layout, "board"):
            return
        row = layout.row(align=True)
        op(row, "sheet.new")
        op(row, "sheet.add_image")
        op(layout, "sheet.arrange")
        result_line(layout, "board")


classes = (MRELAY_PT_project, MRELAY_PT_project_scene, MRELAY_PT_project_assets, MRELAY_PT_project_board)
