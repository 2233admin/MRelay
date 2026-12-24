# SPDX-License-Identifier: GPL-3.0-only
"""MRelay static asset exchange and per-object artwork export for Blender 5.3."""
from datetime import datetime
import json
from pathlib import Path
import struct
from uuid import uuid4

import bpy
import numpy as np


def _project(context):
    settings = getattr(context.window_manager, "mrelay", None)
    raw = getattr(settings, "root", "~/MRelayProjects/default").strip()
    if not raw or (raw.startswith("//") and not bpy.data.filepath):
        raise ValueError("请先选择项目目录，未保存工程请使用绝对路径")
    return Path(bpy.path.abspath(raw)).expanduser().resolve()


def _plane(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = image.size
        if image.channels != 4 or image.is_float:
            raise ValueError("需要 8 位 RGBA 图像")
        data = np.empty(w * h * 4, dtype=np.float32)
        image.pixels.foreach_get(data)
        return np.rint(data.reshape(h, w, 4)[::-1] * 255).astype(np.uint8)
    finally:
        bpy.data.images.remove(image)


def _record(name, bounds):
    # PSD v1 layer structure adapted 2026-12-14 from Tripo InfHeartOS
    # src/studio/image_edit/psd.py (GPL-3.0). Unicode names use UTF-16 units.
    y0, x0, y1, x1 = bounds
    size = (y1 - y0) * (x1 - x0)
    pascal = name.encode("mac_roman", "replace")[:255]
    meta = bytes([len(pascal)]) + pascal
    meta += bytes(-len(meta) % 4)
    text = name.encode("utf-16-be")
    unicode_name = struct.pack(">I", len(text) // 2) + text
    unicode_name += bytes(-len(unicode_name) % 4)
    extra = bytes(8) + meta + b"8BIMluni" + struct.pack(">I", len(unicode_name)) + unicode_name
    return (struct.pack(">iiiiH", *bounds, 4)
            + b"".join(struct.pack(">hI", c, size + 2) for c in (-1, 0, 1, 2))
            + b"8BIMnorm" + struct.pack(">BBBBI", 255, 0, 8, 0, len(extra)) + extra)


def _psd(folder, layers):
    """Stream cropped RGBA layer planes bottom first and compute the merged preview."""
    records = []
    total = 2
    for layer in layers:
        y0, x0, y1, x1 = layer["bounds"]
        row = _record(layer["name"], layer["bounds"])
        records.append(row)
        total += len(row) + 4 * ((y1 - y0) * (x1 - x0) + 2)
    w, h = layers[0]["canvas"]
    if total + w * h * 4 + 128 >= 2**31:
        raise ValueError("PSD 超过 2 GiB，请降低分辨率或分批导出。各层 PNG 已保留")
    composite = np.zeros((h, w, 4), dtype=np.float32)
    with (folder / "Artwork.psd").open("xb") as out:
        out.write(struct.pack(">4sH6xHIIHH", b"8BPS", 1, 4, h, w, 8, 3))
        out.write(struct.pack(">IIIIh", 0, 0, total + 8, total, -len(layers)))
        out.writelines(records)
        for layer in layers:
            y0, x0, y1, x1 = layer["bounds"]
            rgba = _plane(folder / layer["file"])[y0:y1, x0:x1]
            for channel in (3, 0, 1, 2):
                out.write(b"\0\0")
                out.write(rgba[..., channel].tobytes())
            src = rgba.astype(np.float32) / 255.0
            dst = composite[y0:y1, x0:x1]
            dst *= 1 - src[..., 3:4]
            dst[..., :3] += src[..., :3] * src[..., 3:4]
            dst[..., 3] += src[..., 3]
        out.write(bytes(6))  # Empty global mask and raw merged data.
        alpha = composite[..., 3:4]
        composite[..., :3] /= np.maximum(alpha, 1e-8)
        for c in range(4):
            out.write(np.rint(np.clip(composite[..., c], 0, 1) * 255).astype(np.uint8).tobytes())


def _artwork(scene, objects, folder):
    if not scene.camera:
        raise ValueError("请先设置场景相机")
    if any(o.type not in {"MESH", "CURVE", "FONT", "SURFACE", "GREASEPENCIL"} for o in objects):
        raise ValueError("请只选取要分层的网格、曲线、文字、曲面或蜡笔对象")
    width = scene.render.resolution_x * scene.render.resolution_percentage // 100
    height = scene.render.resolution_y * scene.render.resolution_percentage // 100
    if max(width, height) > 30000 or width * height > 4096 ** 2:
        raise ValueError("请降低相机输出尺寸，总像素上限为 4096 × 4096")
    layers = []
    temp = scene.copy()
    saved = [(o, o.hide_render) for o in temp.objects if o.type not in {"CAMERA", "LIGHT"}]
    try:
        render = temp.render
        render.use_sequencer = render.use_compositing = render.use_border = False
        render.use_multiview = render.use_stamp = False
        render.film_transparent = True
        render.image_settings.file_format = "PNG"
        render.image_settings.color_mode = "RGBA"
        render.image_settings.color_depth = "8"
        for i, obj in enumerate(objects, 1):
            for other, _ in saved:
                other.hide_render = other != obj
            path = folder / f"layer_{i:03d}.png"
            render.filepath = str(path)
            if bpy.ops.render.render(scene=temp.name, write_still=True) != {"FINISHED"}:
                raise ValueError(f"渲染中断，已保存此前的图层：{folder}")
            image = _plane(path)
            alpha = image[..., 3]
            rows = np.flatnonzero(alpha.any(axis=1))
            cols = np.flatnonzero(alpha.any(axis=0))
            if not rows.size:
                raise ValueError(f"{obj.name} 图层全透明，请检查相机和集合可见性")
            bounds = list(map(int, (rows[0], cols[0], rows[-1] + 1, cols[-1] + 1)))
            layers.append(dict(name=obj.name, file=path.name, bounds=bounds,
                               canvas=[image.shape[1], image.shape[0]]))
    finally:
        for obj, hidden in saved:
            obj.hide_render = hidden
        bpy.data.scenes.remove(temp)
    _psd(folder, layers)
    return layers


def export(context, target):
    if context.mode != "OBJECT":
        raise ValueError("请切回物体模式")
    objects = sorted(context.selected_objects, key=lambda o: o.name.casefold())
    if not objects:
        raise ValueError("请先选择对象")
    if target != "Live2D" and any(o.type != "MESH" for o in objects):
        raise ValueError("静态交换仅支持网格，请取消选择灯光、骨架等非网格对象")
    suffix = {"UE": "fbx", "Maya": "fbx", "Houdini": "obj", "Live2D": "psd"}[target]
    batch = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8]
    parent = _project(context) / "exchange" / target
    folder = parent / (batch + ".partial")
    folder.mkdir(parents=True)
    path = folder / ("Artwork.psd" if target == "Live2D" else "MRelay_" + batch + "." + suffix)
    scene = context.scene
    info = dict(version=1, target=target, scene=scene.name, frame=scene.frame_current,
                objects=[o.name for o in objects], file=path.name,
                unit_scale=scene.unit_settings.scale_length)
    if target == "Live2D":
        info["layers_bottom_first"] = _artwork(scene, objects, folder)
    elif target == "Houdini":
        info.update(up="Y", forward="-Z", units="metres")
        bpy.ops.wm.obj_export(filepath=str(path), export_selected_objects=True,
                              export_materials=False, apply_modifiers=True,
                              forward_axis="NEGATIVE_Z", up_axis="Y",
                              global_scale=scene.unit_settings.scale_length)
    else:
        up, forward = ("Z", "-Y") if target == "UE" else ("Y", "-Z")
        info.update(up=up, forward=forward, units="FBX metadata")
        bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={"MESH"},
                                 bake_anim=False, use_mesh_modifiers=True,
                                 axis_forward=forward, axis_up=up,
                                 apply_unit_scale=True, apply_scale_options="FBX_SCALE_UNITS",
                                 path_mode="STRIP", use_triangles=(target == "UE"))
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("未导出文件，请检查选择和导出组件")
    (folder / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
    folder.rename(parent / batch)
    return parent / batch


class MR_OT_exchange(bpy.types.Operator):
    bl_idname = "mrelay.exchange"
    bl_label = "导出所选对象"
    bl_description = "写入项目 exchange 下的新批次。Live2D 将按名称从下到上逐物体渲染当前帧"
    target: bpy.props.EnumProperty(items=[(n, n, "") for n in ("UE", "Maya", "Houdini", "Live2D")])

    def execute(self, context):
        try:
            folder = export(context, self.target)
            context.window_manager.mrelay_exchange_dir = str(folder)
            self.report({"INFO"}, "已导出至 " + str(folder))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class MR_PT_exchange(bpy.types.Panel):
    bl_label = "跨软件交换"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        ui = self.layout
        ui.label(text="所选静态网格 · 当前帧")
        row = ui.row(align=True)
        for host in ("UE", "Maya"):
            row.operator("mrelay.exchange", text=host + " · FBX").target = host
        ui.operator("mrelay.exchange", text="Houdini · OBJ").target = "Houdini"
        ui.separator()
        ui.label(text=f"相机分层 · {len(context.selected_objects)} 个对象")
        ui.label(text="按名称从底到顶，逐层渲染")
        ui.operator("mrelay.exchange", text="Live2D · PSD + PNG").target = "Live2D"
        path = context.window_manager.mrelay_exchange_dir
        if path:
            ui.operator("wm.path_open", text="打开上次导出目录", icon="FILE_FOLDER").filepath = path


def register():
    bpy.types.WindowManager.mrelay_exchange_dir = bpy.props.StringProperty(options={"SKIP_SAVE"})
    bpy.utils.register_class(MR_OT_exchange)
    bpy.utils.register_class(MR_PT_exchange)


def unregister():
    bpy.utils.unregister_class(MR_PT_exchange)
    bpy.utils.unregister_class(MR_OT_exchange)
    del bpy.types.WindowManager.mrelay_exchange_dir
