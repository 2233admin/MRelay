# SPDX-License-Identifier: GPL-3.0-only
# MRelay, 2026-12-14. New local Blender interface for the InfHeartOS
# algorithms in tiling.py and panorama.py. See the notices in both modules.
"""Local 8-bit texture processing. The input is never overwritten."""

from datetime import datetime
from pathlib import Path
import struct
from uuid import uuid4
import zlib

import bpy
import numpy as np

from . import panorama, tiling


def _read(path):
    if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("请选择本机 PNG 或 JPEG 图片")
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = image.size
        if min(w, h) < 16 or w * h > 4096 * 4096:
            raise ValueError("短边至少 16 像素，总像素不能超过 4096 × 4096")
        if image.is_float or image.channels != 4:
            raise ValueError("请先转换成 8 位 RGB 或 RGBA 图像")
        pixels = np.empty(w * h * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        # Blender stores byte-image rows bottom-up. The normal generator
        # expects texture v to increase in the opposite direction to row index.
        return pixels.reshape(h, w, 4)[::-1, :, :3].copy()
    finally:
        bpy.data.images.remove(image)


def _chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data)))


def _png(path, data, color=False):
    # Encode scalar data and OpenGL normals without Blender view transforms.
    h, w = data.shape[:2]
    samples = np.rint(np.clip(data, 0, 1) * 255).astype(np.uint8)
    header = struct.pack(">IIBBBBB", w, h, 8, 0 if data.ndim == 2 else 2, 0, 0, 0)
    with path.open("xb") as stream:
        stream.write(b"\x89PNG\r\n\x1a\n")
        stream.write(_chunk(b"IHDR", header))
        if color:
            stream.write(_chunk(b"sRGB", b"\x00"))
        encoder = zlib.compressobj(3)
        for row in samples:
            part = encoder.compress(b"\x00" + row.tobytes())
            if part:
                stream.write(_chunk(b"IDAT", part))
        stream.write(_chunk(b"IDAT", encoder.flush()))
        stream.write(_chunk(b"IEND", b""))


def generate(source, root, mode):
    rgb = _read(source)
    if mode == "WORLD":
        if rgb.shape[1] != 2 * rgb.shape[0]:
            raise ValueError("环境图需要宽高比 2∶1 的等距柱状全景图")
        result = panorama.soften_poles(panorama.dissolve_wrap_step(panorama.blend_wrap(rgb)))
    else:
        result = tiling.close_seams(rgb)
    folder = root / "textures" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    folder.mkdir(parents=True)
    if mode == "WORLD":
        _png(folder / "Environment.png", result, True)
    else:
        _png(folder / "BaseColor.png", result, True)
        if mode == "PBR":
            height = tiling.height_map(result)
            _png(folder / "Height.png", height)
            _png(folder / "NormalGL.png", tiling.normal_map(height))
            _png(folder / "Roughness.png", tiling.roughness_map(result, height))
            _png(folder / "AO.png", tiling.occlusion_map(height))
    return folder


def _world(scene, path):
    image = bpy.data.images.load(str(path), check_existing=False)
    world = bpy.data.worlds.new("MRelay · 全景")
    try:
        if not world.node_tree:
            world.use_nodes = True
        tree = world.node_tree
        tree.nodes.clear()
        env = tree.nodes.new("ShaderNodeTexEnvironment")
        env.image = image
        bg = tree.nodes.new("ShaderNodeBackground")
        out = tree.nodes.new("ShaderNodeOutputWorld")
        env.location = (-600, 0)
        bg.location = (-240, 0)
        tree.links.new(env.outputs["Color"], bg.inputs["Color"])
        tree.links.new(bg.outputs["Background"], out.inputs["Surface"])
        scene.world = world
    except Exception:
        bpy.data.worlds.remove(world)
        bpy.data.images.remove(image)
        raise


class MR_OT_texture(bpy.types.Operator):
    bl_idname = "mrelay.texture"
    bl_label = "处理本地贴图"
    bl_description = "在项目 textures 下另存 RGB 贴图，忽略透明通道。设置环境时新建世界，可撤销场景更改"
    bl_options = {"REGISTER", "UNDO"}
    mode: bpy.props.EnumProperty(items=[
        ("TILE", "无缝化", ""), ("PBR", "估算 PBR", ""), ("WORLD", "设置全景", "")
    ])

    def execute(self, context):
        wm = context.window_manager
        try:
            project = getattr(wm, "mrelay", None)
            raw = getattr(project, "root", "~/MRelayProjects/default").strip()
            filename = wm.mrelay_texture_input.strip()
            if not raw or not filename:
                raise ValueError("请先选择项目和输入图像")
            if not bpy.data.filepath and (raw.startswith("//") or filename.startswith("//")):
                raise ValueError("未保存的工程请使用绝对路径")
            source = Path(bpy.path.abspath(filename)).expanduser().resolve()
            root = Path(bpy.path.abspath(raw)).expanduser().resolve()
            folder = generate(source, root, self.mode)
            if self.mode == "WORLD":
                _world(context.scene, folder / "Environment.png")
            wm.mrelay_texture_output = str(folder)
            self.report({"INFO"}, "贴图已写入 " + str(folder))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class MR_OT_apply_pbr(bpy.types.Operator):
    bl_idname="mrelay.apply_pbr"
    bl_label="将上次 PBR 应用到活动材质槽"
    bl_description="自动选择 UV 或盒式投射。保留原始材质节点，不改动共享网格上的其他对象"
    bl_options={"REGISTER","UNDO"}

    @classmethod
    def poll(cls,ctx):
        ob=ctx.active_object
        return bool(ctx.mode=="OBJECT" and ob and ob.type=="MESH" and ob.is_editable and ob.select_get())

    def execute(self,ctx):
        from . import material
        ob=ctx.active_object
        folder=ctx.window_manager.mrelay_texture_output
        if not folder:
            self.report({"WARNING"},"请先导出 PBR 贴图")
            return {"CANCELLED"}
        before=set(bpy.data.materials)
        images=set(bpy.data.images)
        old_data=ob.data
        slot=ob.material_slots[ob.active_material_index] if ob.material_slots else None
        old_link,old_mat=(slot.link,slot.material) if slot else (None,None)
        try:
            use_uv=bool(ob.data.uv_layers.active)
            mat=material.build_material(str(Path(folder)/"BaseColor.png"),"MRelay · 无缝",use_uv=use_uv)
            if slot:
                slot.link="OBJECT"
                slot.material=mat
            else:
                if ob.data.users>1 or not ob.data.is_editable:
                    ob.data=ob.data.copy()
                ob.data.materials.append(mat)
            self.report({"INFO"},"已使用 UV 法线" if use_uv else "无 UV，已使用盒式投射和高度凹凸")
            return {"FINISHED"}
        except Exception as exc:
            if ob.data!=old_data:
                duplicate=ob.data
                ob.data=old_data
                bpy.data.meshes.remove(duplicate)
            elif slot and slot.link!=old_link:
                slot.link=old_link
            elif slot and old_link=="OBJECT" and slot.material!=old_mat:
                slot.material=old_mat
            for mat in set(bpy.data.materials)-before:
                if mat.users==0:
                    bpy.data.materials.remove(mat)
            for img in set(bpy.data.images)-images:
                if img.users==0:
                    bpy.data.images.remove(img)
            self.report({"WARNING"},str(exc))
            return {"CANCELLED"}


class MR_PT_texture(bpy.types.Panel):
    bl_label = "贴图与环境"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        ui = self.layout
        wm = context.window_manager
        ui.prop(wm, "mrelay_texture_input", text="图片")
        ui.label(text="8 位 PNG / JPEG · 忽略透明通道")
        col = ui.column(align=True)
        col.enabled = bool(wm.mrelay_texture_input.strip())
        col.operator("mrelay.texture", text="导出无缝底色").mode = "TILE"
        col.operator("mrelay.texture", text="导出无缝 PBR 五张图（估算）").mode = "PBR"
        col.operator("mrelay.texture", text="修复接缝并设为环境（2∶1）").mode = "WORLD"
        if wm.mrelay_texture_output:
            if (Path(wm.mrelay_texture_output)/"Roughness.png").is_file():
                ui.operator("mrelay.apply_pbr",icon="MATERIAL")
            ui.operator("wm.path_open", text="打开上次输出目录", icon="FILE_FOLDER").filepath = wm.mrelay_texture_output


def register():
    bpy.types.WindowManager.mrelay_texture_input = bpy.props.StringProperty(subtype="FILE_PATH")
    bpy.types.WindowManager.mrelay_texture_output = bpy.props.StringProperty(options={"SKIP_SAVE"})
    bpy.utils.register_class(MR_OT_texture)
    bpy.utils.register_class(MR_OT_apply_pbr)
    bpy.utils.register_class(MR_PT_texture)


def unregister():
    bpy.utils.unregister_class(MR_PT_texture)
    bpy.utils.unregister_class(MR_OT_apply_pbr)
    bpy.utils.unregister_class(MR_OT_texture)
    del bpy.types.WindowManager.mrelay_texture_output
    del bpy.types.WindowManager.mrelay_texture_input
