from __future__ import annotations

import bpy

from . import logic
from .common import Sidebar, op, pending, result_line, runs


class MRELAY_PT_production(Sidebar, bpy.types.Panel):
    bl_label = "制作"
    bl_order = 1

    def draw_header(self, context):
        self.layout.label(icon="TOOL_SETTINGS")

    def draw(self, context):
        active = context.active_object
        text = f"已选 {len(context.selected_objects)} 个"
        if active:
            text += f" · 活动：{active.name}"
        self.layout.label(text=text)


class Child(Sidebar):
    bl_parent_id = "MRELAY_PT_production"
    bl_options = {"DEFAULT_CLOSED"}


class MRELAY_PT_production_model(Child, bpy.types.Panel):
    bl_label = "建模"
    bl_options = set()

    def draw(self, context):
        layout = self.layout
        if pending(layout, "model"):
            return
        op(layout, "geometry.add_primitive")
        layout.label(text="添加修改器 · 活动网格")
        grid = layout.grid_flow(columns=2, even_columns=True, align=True)
        for kind in ("mirror", "bevel", "solidify", "array"):
            op(grid, "geometry.add_modifier#" + kind)
        op(layout, "geometry.add_modifier#boolean")
        result_line(layout, "model")


class MRELAY_PT_production_shots(Child, bpy.types.Panel):
    bl_label = "镜头"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        ready = not pending(layout, "shots")
        if ready:
            layout.label(text="以选区新建镜头")
            grid = layout.grid_flow(columns=2, even_columns=True, align=True)
            for mode in ("static", "orbit", "dolly", "truck"):
                op(grid, "shots.create_shot#" + mode)
        camera = scene.camera
        if camera is None or camera.type != "CAMERA":
            layout.label(text="场景没有活动相机", icon="INFO")
        else:
            col = layout.column()
            col.use_property_split = True
            col.use_property_decorate = False
            data = camera.data
            col.prop(data, "ortho_scale" if data.type == "ORTHO" else "lens")
            col.prop(data.dof, "use_dof", text="景深")
            sub = col.column()
            sub.active = data.dof.use_dof
            sub.prop(data.dof, "focus_object", text="焦点物体")
            if not data.dof.focus_object:
                sub.prop(data.dof, "focus_distance")
            sub.prop(data.dof, "aperture_fstop")
            if ready:
                row = layout.row(align=True)
                op(row, "shots.preview_range", camera=camera.name)
                op(row, "shots.cut", camera=camera.name)
        if not ready:
            return
        cameras = [o for o in scene.objects if o.type == "CAMERA"]
        if cameras:
            header, body = layout.panel("mrelay_shots_cameras", default_closed=True)
            header.label(text=f"相机 · {len(cameras)}")
            if body:
                col = body.column(align=True)
                for cam in cameras:
                    icon = "RADIOBUT_ON" if cam == scene.camera else "RADIOBUT_OFF"
                    op(col, "shots.activate_camera", text=cam.name, icon=icon, camera=cam.name)
        result_line(layout, "shots")


class MRELAY_PT_production_lighting(Child, bpy.types.Panel):
    bl_label = "灯光"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "lighting"):
            return
        op(layout, "lighting.three_point")
        layout.label(text="添加灯光")
        grid = layout.grid_flow(columns=2, even_columns=True, align=True)
        for kind in ("point", "sun", "spot", "area"):
            op(grid, "lighting.add_light#" + kind)
        op(layout, "lighting.set_world_strength")
        result_line(layout, "lighting")


class MRELAY_PT_production_media(Child, bpy.types.Panel):
    bl_label = "图像与视频"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "media"):
            return
        row = layout.row(align=True)
        op(row, "shots.still")
        op(row, "shots.render_mp4")
        row = layout.row(align=True)
        op(row, "lookdev.grade_image")
        op(row, "lookdev.relief_mesh")
        op(layout, "lookdev.replace_region")
        records = runs()
        header, body = layout.panel("mrelay_media_local", default_closed=True)
        header.label(text="本机生成 · ComfyUI")
        if body:
            op(body, "generation.list_models")
            grid = body.grid_flow(columns=2, even_columns=True, align=True)
            for key in ("generation.image", "generation.inpaint", "generation.image_to_video"):
                op(grid, key)
            op(grid, "generation.image_to_glb")
            op(body, "generation.custom")
            last = logic.last_outputs(records, LOCAL_JOBS)
            task = (last or {}).get("outputs", {}).get("task")
            if task:
                op(body, "generation.fetch", text=f"查询并入库 · {task}", task=task)
            else:
                op(body, "generation.fetch")
        header, body = layout.panel("mrelay_media_cloud", default_closed=True)
        header.label(text="云端 3D · Tripo")
        if body:
            op(body, "generation.cloud_preview")
            preview = logic.last_outputs(records, {"generation.cloud_preview"})
            if preview:
                draw_preview(body, preview)
            last = logic.last_outputs(records, {"generation.cloud_send"})
            task = (last or {}).get("outputs", {}).get("task")
            if task:
                op(body, "generation.cloud_fetch", text=f"查询云端任务 · {task}", task=task)
        result_line(layout, "media")


LOCAL_JOBS = frozenset(
    {
        "generation.image",
        "generation.inpaint",
        "generation.image_to_video",
        "generation.image_to_glb",
        "generation.custom",
    }
)


def draw_preview(layout, preview: dict):
    """What will leave the machine, from the last preview; sending repeats exactly these values."""
    params, out = preview["params"], preview["outputs"]
    col = layout.column(align=True)
    col.label(text=f"{out.get('method', 'POST')} {out.get('host', '?')}{out.get('path', '')}", icon="WORLD")
    for f in out.get("files") or []:
        col.label(text=f"{f.get('name')} · {f.get('bytes')} 字节", icon="FILE")
    if out.get("text"):
        col.label_multiline(text=str(out["text"]), max_lines=3)
    if not out.get("allowed"):
        col.label(text="联网未开启或主机不在白名单", icon="ERROR")
        return
    op(
        layout,
        "generation.cloud_send",
        kind=params.get("kind", "image3d"),
        region=params.get("region", "global"),
        prompt=params.get("prompt", ""),
        source=params.get("source", ""),
        host=out.get("host", ""),
        path=out.get("path", ""),
        sha256=out.get("sha256", ""),
    )


class MRELAY_PT_production_texture(Child, bpy.types.Panel):
    bl_label = "贴图与环境"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "texture"):
            return
        col = layout.column(align=True)
        for key in ("lookdev.make_texture#tile", "lookdev.make_texture#pbr", "lookdev.make_environment"):
            op(col, key)
        result_line(layout, "texture")


class MRELAY_PT_production_toon(Child, bpy.types.Panel):
    bl_label = "卡通渲染"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "toon"):
            return
        for keys in (
            (
                "lookdev.toon_character",
                "lookdev.toon_film",
                "lookdev.picture_camera",
                "lookdev.picture_flatten",
                "lookdev.picture_compare",
                "lookdev.toon_quality",
                "lookdev.toon_apply",
                "lookdev.toon_light",
                "lookdev.toon_outline",
                "lookdev.toon_lines",
                "lookdev.cel_paint",
                "lookdev.cel_surface",
                "lookdev.pencil_material",
                "lookdev.pencil_elements",
                "lookdev.material_post",
                "lookdev.cel_stand",
                "lookdev.cel_timing",
                "lookdev.pencil_lines",
                "lookdev.pencil_pen",
                "lookdev.pencil_hand",
                "lookdev.pencil_zones",
                "lookdev.pencil_paint",
                "lookdev.painted_surface",
                "lookdev.painted_meadow",
                "scene.match_camera",
                "scene.picture_points",
                "lookdev.toon_through",
                "lookdev.toon_fur",
                "lookdev.toon_post",
                "lookdev.toon_face_sdf",
                "lookdev.toon_maps",
                "lookdev.toon_pack",
                "lookdev.toon_ramp",
                "lookdev.toon_metal",
                "lookdev.toon_metal_kind",
                "lookdev.toon_shadows",
                "lookdev.toon_light_group",
                "lookdev.toon_ambient",
                "lookdev.toon_head",
                "lookdev.toon_color",
                "lookdev.toon_tool",
                "lookdev.shader_nodes",
            ),
            ("lookdev.toon_store", "lookdev.toon_take"),
            (
                "lookdev.toon_balls",
                "lookdev.cel_layers",
                "lookdev.pencil_render",
                "lookdev.toon_export",
                "lookdev.toon_import",
                "lookdev.pencil_remove",
                "lookdev.toon_remove",
            ),
        ):
            col = layout.column(align=True)
            for key in keys:
                op(col, key)
        result_line(layout, "toon")


class MRELAY_PT_production_delivery(Child, bpy.types.Panel):
    bl_label = "交付"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "delivery"):
            return
        header, body = layout.panel("mrelay_delivery_usd")
        header.label(text="USD")
        if body:
            row = body.row(align=True)
            op(row, "delivery.usd_export#selection")
            op(row, "delivery.usd_export#all")
            row = body.row(align=True)
            op(row, "delivery.usd_import")
            op(row, "delivery.usd_describe")
            row = body.row(align=True)
            op(row, "delivery.usd_compose")
            op(row, "delivery.usd_variant")
        header, body = layout.panel("mrelay_delivery_layers")
        header.label(text="分层输出")
        if body:
            col = body.column(align=True)
            op(col, "delivery.psd_export")
            op(col, "delivery.exr_export")
        header, body = layout.panel("mrelay_delivery_exchange", default_closed=True)
        header.label(text="跨软件交换 · 所选对象")
        if body:
            grid = body.grid_flow(columns=2, even_columns=True, align=True)
            for key in ("ue", "maya", "houdini", "live2d"):
                op(grid, "delivery.exchange_export#" + key)
        result_line(layout, "delivery")


classes = (
    MRELAY_PT_production,
    MRELAY_PT_production_model,
    MRELAY_PT_production_shots,
    MRELAY_PT_production_lighting,
    MRELAY_PT_production_media,
    MRELAY_PT_production_texture,
    MRELAY_PT_production_toon,
    MRELAY_PT_production_delivery,
)
