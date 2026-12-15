from __future__ import annotations

import bpy

from ..agent import mcp_ops
from ..blender import prefs
from .common import Sidebar, draw_log, log_dir, op, result_line


class MRELAY_PT_services_settings(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_label = "服务与白名单"
    bl_ui_units_x = 16

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        p = prefs.get()
        for name in ("loopback_ports", "remote_hosts", "programs"):
            layout.prop(p, name)


class MRELAY_PT_services(Sidebar, bpy.types.Panel):
    bl_label = "本机服务与出网"
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        self.layout.label(icon="INTERNET" if bpy.app.online_access else "INTERNET_OFFLINE")

    def draw(self, context):
        layout = self.layout
        p = prefs.get()
        online = bpy.app.online_access
        col = layout.column(align=True)
        col.label(
            text="联网：已开启" if online else "联网：已关闭（系统偏好设置）",
            icon="INTERNET" if online else "INTERNET_OFFLINE",
        )
        col.label(text=f"本机端口：{p.loopback_ports or '无'}", icon="LINKED")
        col.label(text=f"外网白名单：{p.remote_hosts or '无'}", icon="WORLD")
        op(layout, "generation.check_services")
        op(layout, "generation.test_connection")
        row = layout.row(align=True)
        row.popover("MRELAY_PT_services_settings", text="端口与白名单", icon="PREFERENCES")
        row.operator("wm.path_open", text="", icon="FILEBROWSER").filepath = str(log_dir())


class Child(Sidebar):
    bl_parent_id = "MRELAY_PT_services"
    bl_options = {"DEFAULT_CLOSED"}


class MRELAY_PT_services_access(Child, bpy.types.Panel):
    bl_label = "Agent 接入"
    bl_options = set()

    def draw(self, context):
        layout = self.layout
        p = prefs.get()
        status = mcp_ops.status()
        col = layout.column(align=True)
        col.prop(p, "permission_tier")
        col.prop(p, "mcp_enabled")
        if status["running"]:
            col.label(text=f"运行中：{status['url']}", icon="LINKED")
        else:
            col.label(text="MCP 服务未运行", icon="UNLINKED")
        row = layout.row(align=True)
        op(row, "mcp.start")
        op(row, "mcp.stop")
        layout.operator("mrelay.copy_client_config", icon="COPYDOWN")
        result_line(layout, "access")


class MRELAY_PT_services_egress(Child, bpy.types.Panel):
    bl_label = "出网记录"
    bl_options = set()

    def draw(self, context):
        draw_log(self.layout, context, "egress", "EGRESS", "还没有出网记录")


class MRELAY_PT_services_procs(Child, bpy.types.Panel):
    bl_label = "进程记录"

    def draw(self, context):
        draw_log(self.layout, context, "procs", "PROCS", "还没有启动过外部程序")


class MRELAY_PT_services_runs(Child, bpy.types.Panel):
    bl_label = "运行记录"

    def draw(self, context):
        draw_log(self.layout, context, "runs", "RUNS", "还没有运行记录")


classes = (
    MRELAY_PT_services_settings,
    MRELAY_PT_services,
    MRELAY_PT_services_access,
    MRELAY_PT_services_egress,
    MRELAY_PT_services_procs,
    MRELAY_PT_services_runs,
)
