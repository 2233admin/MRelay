# SPDX-License-Identifier: GPL-3.0-only
"""Delivery operations for Blender: USD, layered PSD, multichannel EXR and cross-application exchange."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from . import logic


def _root() -> Path:
    return prefs.project_root()


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8]


def _destination(raw: str | None, area: str) -> Path:
    """Every write lands inside the project, whichever actor asked for it."""
    if not raw:
        return _root() / area / _stamp()
    return inside(bpy.path.abspath(raw), _root())


def _source(raw: str) -> Path:
    return Path(bpy.path.abspath(raw)).expanduser().resolve()


def _usd_export(context: Any, v: dict[str, Any]) -> Result:
    fmt = v["format"]
    selected = v["selection"]
    if context.mode != "OBJECT":
        raise ValueError("请在物体模式导出")
    if selected and not context.selected_objects:
        raise ValueError("请先选择要导出的对象")
    final = _destination(v.get("directory"), "exchange/USD")
    if final.exists():
        raise FileExistsError(f"请指定新目录，原目录将保留：{final}")
    stage = final.with_name(final.name + "." + uuid4().hex[:8] + ".partial")
    stage.mkdir(parents=True)
    path = stage / ("Scene." + fmt)
    scene = context.scene
    frame, subframe = scene.frame_current, scene.frame_subframe
    options = dict(
        selected_objects_only=selected,
        export_animation=v["animation"],
        export_materials=v["materials"],
        export_lights=v["lights"],
        export_cameras=v["cameras"],
        use_instancing=v["instances"],
        generate_preview_surface=v["materials"],
        export_textures_mode="NEW",
        relative_paths=True,
        overwrite_textures=False,
        convert_world_material=False,
        export_custom_properties=False,
        export_meshes=True,
        export_armatures=True,
        export_shapekeys=True,
        only_deform_bones=False,
        export_uvmaps=True,
        export_normals=True,
        evaluation_mode="RENDER",
        merge_parent_xform=False,
    )
    try:
        status = bpy.ops.wm.usd_export(filepath=str(path), check_existing=False, **options)
    finally:
        if (scene.frame_current, scene.frame_subframe) != (frame, subframe):
            scene.frame_set(frame, subframe=subframe)
    if status != {"FINISHED"} or not path.is_file() or not path.stat().st_size:
        raise ValueError("Blender 未生成 USD 文件")
    check = logic.inspect_usd(path)
    logic.write_manifest(
        stage,
        dict(
            version=1,
            file=path.name,
            format=fmt,
            blender=bpy.app.version_string,
            source_scene=scene.name,
            source_frame=frame,
            options=options,
            selected=[o.name for o in context.selected_objects] if selected else [],
            validation=check,
        ),
    )
    logic.read_back(stage)
    if final.exists():
        raise FileExistsError(final)
    stage.rename(final)
    out = final / path.name
    return Result(
        True,
        f"已导出 {out} · {sum(check['prim_types'].values())} 个图元"
        f" · {check['animated_attributes']} 个动画属性",
        {
            "path": str(out),
            "prim_types": check["prim_types"],
            "prototype_types": check["prototype_types"],
            "instances": check["instances"],
            "animated_attributes": check["animated_attributes"],
        },
    )


def _usd_import(context: Any, v: dict[str, Any]) -> Result:
    """Switch to a fresh scene. Restore the old scene if import fails."""
    source = _source(v["path"])
    if source.suffix.lower().lstrip(".") not in logic.USD_FORMATS or not source.is_file():
        raise ValueError("请选择本地 USD、USDA、USDC 或 USDZ 文件")
    if context.mode != "OBJECT" or not context.window:
        raise ValueError("请在物体模式导入")
    window = context.window
    old = window.scene
    scene = bpy.data.scenes.new("USD · " + source.stem)
    try:
        window.scene = scene
        result = bpy.ops.wm.usd_import(
            filepath=str(source),
            relative_path=False,
            set_frame_range=True,
            import_cameras=True,
            import_lights=True,
            import_materials=True,
            import_meshes=True,
            import_usd_preview=True,
            import_visible_only=False,
            support_scene_instancing=True,
            import_textures_mode="IMPORT_PACK",
            mtl_name_collision_mode="MAKE_UNIQUE",
            merge_parent_xform=True,
            import_proxy=True,
            import_render=True,
            validate_meshes=True,
            property_import_mode="NONE",
            apply_unit_conversion_scale=True,
        )
        if result != {"FINISHED"} or not scene.objects:
            raise ValueError("没有导入可用对象")
        if not scene.camera:
            scene.camera = next((o for o in scene.objects if o.type == "CAMERA"), None)
        scene.frame_set(scene.frame_start)
    except Exception:
        window.scene = old
        bpy.data.scenes.remove(scene)
        raise
    window.scene = scene
    return Result(True, f"新场景 {scene.name} · {len(scene.objects)} 个对象", {"scene": scene.name})


def _usd_describe(context: Any, v: dict[str, Any]) -> Result:
    report = logic.describe(_source(v["path"]))
    return Result(True, "", report)


def _usd_compose(context: Any, v: dict[str, Any]) -> Result:
    second = v.get("second") or ""
    path = logic.compose(
        inside(_root() / "usd" / uuid4().hex, _root()),
        _source(v["source"]),
        _source(second) if second else None,
        v["kind"],
    )
    return Result(True, f"镜头层 {path}", {"path": str(path)})


def _usd_variant(context: Any, v: dict[str, Any]) -> Result:
    shot = inside(bpy.path.abspath(v["shot"]), _root() / "usd")
    logic.select_variant(shot, _root() / "usd", v["variant"])
    report = logic.describe(shot)
    return Result(True, f"已切换到 {v['variant']}", {"errors": report["errors"]})


def _plane(path: Path) -> np.ndarray:
    """Read an 8-bit RGBA PNG as rows top to bottom."""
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


def _artwork(scene: Any, objects: list[Any], folder: Path) -> list[str]:
    """Render each object alone, keep its cropped RGBA, and write Artwork.psd. Returns names bottom first."""
    if not scene.camera:
        raise ValueError("请先设置场景相机")
    if any(o.type not in {"MESH", "CURVE", "FONT", "SURFACE", "GREASEPENCIL"} for o in objects):
        raise ValueError("请只选取要分层的网格、曲线、文字、曲面或蜡笔对象")
    width = scene.render.resolution_x * scene.render.resolution_percentage // 100
    height = scene.render.resolution_y * scene.render.resolution_percentage // 100
    if max(width, height) > 30000 or width * height > 4096**2:
        raise ValueError("请降低相机输出尺寸，总像素上限为 4096 × 4096")
    layers: list[logic.Layer] = []
    temp = scene.copy()
    saved = [(o, o.hide_render) for o in temp.objects if o.type not in {"CAMERA", "LIGHT"}]
    try:
        render = temp.render
        render.use_sequencer = render.use_compositing = render.use_border = False
        render.use_multiview = render.use_stamp = False
        render.film_transparent = True
        render.image_settings.media_type = "IMAGE"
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
            top, left = int(rows[0]), int(cols[0])
            bottom, right = int(rows[-1]) + 1, int(cols[-1]) + 1
            crop = np.ascontiguousarray(image[top:bottom, left:right])
            layers.append(logic.Layer(obj.name, (width, height), (top, left, bottom, right), crop.tobytes()))
    finally:
        for obj, hidden in saved:
            obj.hide_render = hidden
        bpy.data.scenes.remove(temp)
    return logic.write_psd(folder / "Artwork.psd", width, height, layers)


def _psd_export(context: Any, v: dict[str, Any]) -> Result:
    objects = sorted(context.selected_objects, key=lambda o: o.name.casefold())
    if context.mode != "OBJECT" or not objects:
        raise ValueError("请在物体模式选择要分层的对象")
    if len(objects) > 8000:
        raise ValueError("对象过多，请分批导出")
    final = _destination(v.get("directory"), "passes/PSD")
    if final.exists():
        raise FileExistsError(f"请选择新目录，避免覆盖现有文件：{final}")
    stage = final.with_name(final.name + ".partial")
    stage.mkdir(parents=True)
    original = context.scene
    names = _artwork(original, objects, stage)
    logic.write_manifest(
        stage,
        dict(
            version=1,
            scene=original.name,
            frame=original.frame_current,
            file="Artwork.psd",
            layers_bottom_first=names,
        ),
    )
    logic.read_back(stage)
    if final.exists():
        raise FileExistsError(final)
    stage.rename(final)
    return Result(True, f"已输出 {final / 'Artwork.psd'}", {"path": str(final / "Artwork.psd")})


def _exr_export(context: Any, v: dict[str, Any]) -> Result:
    source = context.scene
    if source.camera is None:
        raise ValueError("请先设置场景相机")
    if source.render.engine not in {"CYCLES", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"}:
        raise ValueError("请先选择 Cycles 或 EEVEE 渲染器")
    depth = v["depth"]
    raw = v.get("destination")
    target = _destination(raw, "passes/EXR")
    path = target if raw else target / "Render.exr"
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
        fmt.color_depth = depth
        fmt.exr_codec = "ZIP"
        fmt.use_preview = False
        for layer in scene.view_layers:
            layer.use = layer.name == name
        layer = scene.view_layers[name]
        layer.use_pass_combined = layer.use_pass_z = True
        layer.use_pass_normal = layer.use_pass_diffuse_color = True
        if bpy.ops.render.render(scene=scene.name, write_still=True) != {"FINISHED"}:
            raise ValueError("多通道渲染中断")
        missing = logic.missing_passes(logic.exr_channels(pending))
        if missing:
            raise ValueError("渲染缺失通道：" + "、".join(missing))
        if path.exists():
            raise FileExistsError(path)
        pending.rename(path)
    finally:
        bpy.data.scenes.remove(scene)
        pending.unlink(missing_ok=True)
    return Result(True, f"已输出 {path}", {"path": str(path)})


def _exchange_export(context: Any, v: dict[str, Any]) -> Result:
    target = v["target"]
    if context.mode != "OBJECT":
        raise ValueError("请切回物体模式")
    objects = sorted(context.selected_objects, key=lambda o: o.name.casefold())
    if not objects:
        raise ValueError("请先选择对象")
    if target != "Live2D" and any(o.type != "MESH" for o in objects):
        raise ValueError("静态交换仅支持网格，请取消选择灯光、骨架等非网格对象")
    spec = logic.EXCHANGE_SPECS[target]
    batch = _stamp()
    parent = _root() / "exchange" / target
    folder = parent / (batch + ".partial")
    folder.mkdir(parents=True)
    scene = context.scene
    info: dict[str, Any] = dict(
        version=1,
        target=target,
        scene=scene.name,
        frame=scene.frame_current,
        objects=[o.name for o in objects],
        unit_scale=scene.unit_settings.scale_length,
    )
    if target == "Live2D":
        path = folder / "Artwork.psd"
        info.update(file=path.name, layers_bottom_first=_artwork(scene, objects, folder))
    else:
        path = folder / f"MRelay_{batch}.{spec['suffix']}"
        info.update(file=path.name, up=spec["up"], forward=spec["forward"], units=spec["units"])
        if target == "Houdini":
            bpy.ops.wm.obj_export(
                filepath=str(path),
                export_selected_objects=True,
                export_materials=False,
                apply_modifiers=True,
                forward_axis="NEGATIVE_Z",
                up_axis="Y",
                global_scale=scene.unit_settings.scale_length,
            )
        else:
            bpy.ops.export_scene.fbx(
                filepath=str(path),
                use_selection=True,
                object_types={"MESH"},
                bake_anim=False,
                use_mesh_modifiers=True,
                axis_forward=spec["forward"],
                axis_up=spec["up"],
                apply_unit_scale=True,
                apply_scale_options="FBX_SCALE_UNITS",
                path_mode="STRIP",
                use_triangles=(target == "UE"),
            )
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("未导出文件，请检查选择和导出组件")
    logic.write_manifest(folder, info)
    logic.read_back(folder)
    final = parent / batch
    folder.rename(final)
    return Result(True, f"已导出至 {final}", {"path": str(final / path.name)})


_PATH_OUT = Param("directory", "path", "输出目录", subtype="DIR_PATH")

REGISTRY.add(
    Operation(
        id="delivery.usd_export",
        label="导出 USD",
        description="把所选或全部对象导出为 USD，写入项目 exchange/USD 下的新批次，并回读 manifest 校验",
        params=(
            Param("format", "enum", "容器", default="usdc", choices=logic.USD_FORMATS),
            Param("selection", "bool", "仅所选对象", default=False),
            Param("animation", "bool", "帧范围动画", default=False),
            Param("materials", "bool", "材质", default=True),
            Param("cameras", "bool", "相机", default=True),
            Param("lights", "bool", "灯光", default=True),
            Param("instances", "bool", "实例", default=True),
            _PATH_OUT,
        ),
        run=_usd_export,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="delivery.usd_import",
        label="导入 USD 到新场景",
        description="把本地 USD 文件导入为新场景；失败时恢复原场景",
        params=(Param("path", "path", "USD 文件", required=True, subtype="FILE_PATH"),),
        run=_usd_import,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="delivery.usd_describe",
        label="检查 USD",
        description="读取 USD 文件的默认图元、轴向、单位、时间范围、变体与组合错误",
        params=(Param("path", "path", "USD 文件", required=True, subtype="FILE_PATH"),),
        run=_usd_describe,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="delivery.usd_compose",
        label="创建镜头层",
        description="把一或两份资产以引用、载荷或 A/B 变体组合到项目 usd 目录的新镜头层",
        params=(
            Param("source", "path", "资产 A", required=True, subtype="FILE_PATH"),
            Param("second", "path", "资产 B（可选）", default="", subtype="FILE_PATH"),
            Param("kind", "enum", "组合方式", default="REFERENCE", choices=logic.COMPOSE_KINDS),
        ),
        run=_usd_compose,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="delivery.usd_variant",
        label="切换镜头变体",
        description="在本项目生成的镜头层中切换 A / B 变体",
        params=(
            Param("shot", "path", "镜头层 Shot.usda", required=True, subtype="FILE_PATH"),
            Param("variant", "enum", "变体", default="A", choices=("A", "B")),
        ),
        run=_usd_variant,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="delivery.psd_export",
        label="导出分层 PSD",
        description="所选对象按名称从底到顶逐层渲染，写入 Artwork.psd 与各层透明 PNG",
        params=(_PATH_OUT,),
        run=_psd_export,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="delivery.exr_export",
        label="导出多通道 OpenEXR",
        description="渲染当前视图层为多通道 OpenEXR（合成、深度、法线、漫反射色）",
        params=(
            Param("depth", "enum", "位深", default="16", choices=("16", "32")),
            Param("destination", "path", "文件路径（可选）", subtype="FILE_PATH"),
        ),
        run=_exr_export,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="delivery.exchange_export",
        label="导出所选对象",
        description="把所选对象导出到 Unreal / Maya（FBX）、Houdini（OBJ）或 Live2D（分层 PSD）",
        params=(
            Param("target", "enum", "目标软件", default="UE", choices=("UE", "Maya", "Houdini", "Live2D")),
        ),
        run=_exchange_export,
        undo=False,
    )
)
