# SPDX-License-Identifier: GPL-3.0-only
"""Blender 5.3 isolated still exports for object layers and render passes."""
from datetime import datetime
import json
from pathlib import Path
import struct
from uuid import uuid4

import bpy
from . import exchange


def _batch(context, name):
    label = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8]
    return exchange._project(context) / "passes" / name / label


def export_psd(context, directory=None):
    """Write Artwork.psd, transparent PNGs and a layer index in a fresh folder."""
    objects = sorted(context.selected_objects, key=lambda o: o.name.casefold())
    if context.mode != "OBJECT" or not objects:
        raise ValueError("请在物体模式选择要分层的对象")
    if len(objects) > 8000:
        raise ValueError("对象过多，请分批导出")
    folder = Path(directory).resolve() if directory is not None else _batch(context, "PSD")
    if folder.exists():
        raise FileExistsError(f"请选择新目录，避免覆盖现有文件：{folder}")
    stage = folder.with_name(folder.name + ".partial")
    stage.mkdir(parents=True)
    # exchange._artwork creates its own isolated render scene. The extra copy
    # is needed only when the original is configured for video or multilayer.
    original = context.scene
    scene = original if original.render.image_settings.media_type == "IMAGE" else original.copy()
    try:
        if scene != original:
            scene.render.image_settings.media_type = "IMAGE"
        layers = exchange._artwork(scene, objects, stage)
    finally:
        if scene != original:
            bpy.data.scenes.remove(scene)
    meta = {"scene": original.name, "frame": original.frame_current,
            "file": "Artwork.psd", "layers_bottom_first": layers}
    (stage / "layers.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
    stage.rename(folder)
    return folder / "Artwork.psd"


def exr_channels(path):
    """Inspect each part of a single- or multipart OpenEXR without decoding pixels."""
    def string(stream):
        result = bytearray()
        for _ in range(256):
            byte = stream.read(1)
            if not byte:
                break
            if byte == b"\x00":
                return result.decode("utf8")
            result.extend(byte)
        raise ValueError("EXR 属性名无效")

    with Path(path).open("rb") as stream:
        if stream.read(4) != b"\x76\x2f\x31\x01":
            raise ValueError("文件不是 OpenEXR")
        version, = struct.unpack("<I", stream.read(4))
        result = {}
        while True:
            name = string(stream)
            if not name:
                break
            while name:
                kind = string(stream)
                size, = struct.unpack("<I", stream.read(4))
                end = stream.tell() + size
                if name == "channels" and kind == "chlist":
                    while stream.tell() < end:
                        channel = string(stream)
                        if not channel:
                            break
                        pixel_type, = struct.unpack("<I12x", stream.read(16))
                        result[channel] = {0: "UINT", 1: "HALF", 2: "FLOAT"}[pixel_type]
                stream.seek(end)
                name = string(stream)
            if not (version & 0x1000):
                break
        if result:
            return result
    raise ValueError("未找到 EXR 通道清单")


def export_exr(context, destination=None, depth=16):
    """Render the current view layer to a new multilayer ZIP-compressed OpenEXR."""
    if str(depth) not in {"16", "32"}:
        raise ValueError("EXR 仅支持 16 或 32 位浮点")
    source = context.scene
    if source.camera is None:
        raise ValueError("请先设置场景相机")
    if source.render.engine not in {"CYCLES", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"}:
        raise ValueError("请先选择 Cycles 或 EEVEE 渲染器")
    path = Path(destination).resolve() if destination else _batch(context, "EXR") / "Render.exr"
    if path.suffix.lower() != ".exr" or path.exists():
        raise ValueError("请指定未占用的 .exr 文件路径")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{uuid4().hex}.partial.exr")
    name = context.view_layer.name
    scene = source.copy()
    try:
        settings = scene.render
        settings.use_compositing = settings.use_sequencer = False
        settings.use_multiview = settings.use_stamp = settings.use_border = False
        settings.use_single_layer = False
        settings.filepath = str(pending)
        fmt = settings.image_settings
        fmt.media_type = "MULTI_LAYER_IMAGE"
        fmt.file_format = "OPEN_EXR_MULTILAYER"
        fmt.color_mode = "RGBA"
        fmt.color_depth = str(depth)
        fmt.exr_codec = "ZIP"
        fmt.use_preview = False
        for layer in scene.view_layers:
            layer.use = layer.name == name
        layer = scene.view_layers[name]
        layer.use_pass_combined = layer.use_pass_z = True
        layer.use_pass_normal = layer.use_pass_diffuse_color = True
        if bpy.ops.render.render(scene=scene.name, write_still=True) != {"FINISHED"}:
            raise ValueError("多通道渲染中断")
        channels = exr_channels(pending)
        expected = ("Combined.", "Depth.", "Normal.", "Diffuse Color.")
        missing = [key for key in expected if not any(("." + key) in c for c in channels)]
        if missing:
            raise ValueError("渲染缺失通道：" + "、".join(missing))
        if path.exists():
            raise FileExistsError(path)
        pending.rename(path)
    finally:
        bpy.data.scenes.remove(scene)
        pending.unlink(missing_ok=True)
    return path


class MR_OT_passes(bpy.types.Operator):
    bl_idname = "mrelay.passes"
    bl_label = "分层输出"
    bl_description = "PSD 按对象名称从底到顶逐层渲染；EXR 输出当前视图层完整画幅"
    kind: bpy.props.EnumProperty(items=[("PSD", "分层 PSD", ""), ("EXR", "多通道 EXR", "")])

    def execute(self, context):
        wm = context.window_manager
        try:
            path = export_psd(context) if self.kind == "PSD" else export_exr(
                context, depth=wm.mrelay_pass_depth)
            wm.mrelay_pass_dir = str(path.parent)
            self.report({"INFO"}, f"已输出 {path}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class MR_PT_passes(bpy.types.Panel):
    bl_label = "分层输出 · PSD / EXR"
    bl_category = "MRelay"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        ui, wm = self.layout, context.window_manager
        ui.label(text=f"按名称从底到顶 · {len(context.selected_objects)} 个对象")
        row = ui.row()
        row.enabled = bool(context.selected_objects) and context.mode == "OBJECT"
        row.operator("mrelay.passes", text="导出分层 PSD + 透明 PNG").kind = "PSD"
        ui.separator()
        ui.label(text="当前视图层 · 合成 / 深度 / 法线 / 漫反射色")
        ui.prop(wm, "mrelay_pass_depth", expand=True)
        ui.operator("mrelay.passes", text="导出多通道 OpenEXR").kind = "EXR"
        if wm.mrelay_pass_dir:
            ui.operator("wm.path_open", text="上次输出目录", icon="FILE_FOLDER").filepath = wm.mrelay_pass_dir


def register():
    bpy.types.WindowManager.mrelay_pass_dir = bpy.props.StringProperty(options={"SKIP_SAVE"})
    bpy.types.WindowManager.mrelay_pass_depth = bpy.props.EnumProperty(
        items=[("16", "16 位半精度", ""), ("32", "32 位浮点", "")], default="16")
    bpy.utils.register_class(MR_OT_passes)
    bpy.utils.register_class(MR_PT_passes)


def unregister():
    bpy.utils.unregister_class(MR_PT_passes)
    bpy.utils.unregister_class(MR_OT_passes)
    del bpy.types.WindowManager.mrelay_pass_depth
    del bpy.types.WindowManager.mrelay_pass_dir
