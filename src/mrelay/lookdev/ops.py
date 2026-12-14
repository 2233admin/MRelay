# SPDX-License-Identifier: GPL-3.0-only. Migrated from MRelay/lookdev/{texture,imaging}.py.
"""Lookdev operations on core.ops.REGISTRY: seamless textures, environments, grading and relief."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from ..project import logic as ledger
from . import logic

SOURCE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def _source(value: str) -> Path:
    path = Path(bpy.path.abspath(value)).expanduser().resolve()
    if path.suffix.lower() not in SOURCE_SUFFIXES or not path.is_file():
        raise ValueError("请选择本机 PNG 或 JPEG 图片")
    return path


def _load_pixels(path: Path, check=logic.check_texture_source) -> np.ndarray:
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = image.size
        check(width, height, image.channels, image.is_float)
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(height, width, 4)
    finally:
        bpy.data.images.remove(image)


def _folder(root: Path, name: str) -> Path:
    folder = inside(root / name / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]), root)
    folder.mkdir(parents=True)
    return folder


def _write(root: Path, folder: Path, maps) -> None:
    for name, data, color in maps:
        inside(folder / name, root).write_bytes(logic.encode_png(data, color))


def _set_world(scene, path: Path) -> None:
    image = bpy.data.images.load(str(path), check_existing=False)
    world = bpy.data.worlds.new("MRelay · 全景")
    try:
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


def _make_texture(ctx, v):
    source = _source(v["source"])
    root = prefs.project_root()
    rgb = logic.upright(_load_pixels(source))[..., :3]
    maps = logic.texture_maps(rgb, v["kind"])
    folder = _folder(root, "textures")
    _write(root, folder, maps)
    return Result(True, f"贴图已写入 {folder}", {"folder": str(folder)})


def _make_environment(ctx, v):
    source = _source(v["source"])
    root = prefs.project_root()
    rgb = logic.upright(_load_pixels(source))[..., :3]
    maps = logic.environment_maps(rgb)
    folder = _folder(root, "textures")
    _write(root, folder, maps)
    if v["apply_world"]:
        _set_world(ctx.scene, folder / "Environment.png")
    return Result(True, f"环境已写入 {folder}", {"folder": str(folder)})


def _grade(ctx, v):
    source = _source(v["source"])
    pixels = _load_pixels(source)
    logic.check_grade_size(pixels.shape[1], pixels.shape[0])
    out = logic.grade(
        logic.upright(pixels),
        v["mode"],
        exposure=v["exposure"],
        saturation=v["saturation"],
        strength=v["strength"],
    )
    root = prefs.project_root()
    folder = _folder(root, "lookdev")
    path = inside(folder / f"{source.stem}-{v['mode']}.png", root)
    path.write_bytes(logic.encode_png(out, color=True))
    sidecar = inside(path.with_suffix(".json"), root)
    sidecar.write_text(
        json.dumps(
            {
                "source": str(source),
                "mode": v["mode"],
                "exposure": v["exposure"],
                "saturation": v["saturation"],
                "strength": v["strength"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return Result(True, f"新图已保存 {path}", {"path": str(path), "source": str(source)})


def _replace_region(ctx, v):
    source = _source(v["source"])
    rgba = logic.upright(_load_pixels(source, logic.check_replace_source))
    height, width = rgba.shape[:2]
    if v["mask"]:
        weight = logic.upright(_load_pixels(_source(v["mask"]), logic.check_replace_source))[..., 0]
    else:
        weight = logic.brush_weight(height, width, v["brush_x"], v["brush_y"], v["brush_radius"])
    if v["fill"] == "IMAGE":
        if not v["fill_image"]:
            raise ValueError("替换方式为图像时需要替换图")
        fill = logic.upright(_load_pixels(_source(v["fill_image"]), logic.check_replace_source))[..., :3]
    else:
        fill = logic.parse_color(v["color"])
    out = logic.replace_region(rgba, weight, fill)
    root = prefs.project_root()
    path = inside(root / "lookdev" / f"{source.stem}-replace-{uuid4().hex[:8]}.png", root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(logic.encode_png(out, color=True))
    return Result(True, f"新图已保存 {path}", {"path": str(path), "source": str(source)})


def _relief(ctx, v):
    source = _source(v["source"])
    pixels = _load_pixels(source)
    luma = logic.luminance(pixels)
    verts, faces = logic.relief_grid(luma, v["strength"])
    mesh = bpy.data.meshes.new("MRelay · 浮雕")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(mesh.name, mesh)
    ctx.scene.collection.objects.link(obj)
    ctx.view_layer.objects.active = obj
    obj.select_set(True)
    return Result(True, f"已生成浮雕网格：{len(verts)} 个顶点", {"vertices": len(verts)})


def _layer_specs(raw: str) -> list[dict]:
    try:
        specs = json.loads(raw)
    except ValueError:
        raise ValueError("图层需为 JSON 数组") from None
    if not isinstance(specs, list) or not all(isinstance(s, dict) for s in specs):
        raise ValueError("图层需为 JSON 对象数组")
    return specs


def _ledger_pixels(root: Path, job: str) -> np.ndarray:
    return logic.upright(_load_pixels(ledger.importable_result(root, job)))


def _mask_of(root: Path, job: str) -> np.ndarray:
    return logic.luminance(_ledger_pixels(root, job)[..., :3])


def _stack(ctx, v):
    root = prefs.project_root()
    specs = _layer_specs(v["layers"])
    layers = []
    for index, spec in enumerate(specs):
        if set(spec) - {"job", "opacity", "blend", "mask", "dx", "dy"}:
            raise ValueError(f"图层 {index} 含未知字段")
        if not isinstance(spec.get("job"), str):
            raise ValueError(f"图层 {index} 需要台账任务编号 job")
        mask = _mask_of(root, spec["mask"]) if spec.get("mask") else None
        layers.append(
            logic.Layer(
                pixels=_ledger_pixels(root, spec["job"]),
                opacity=float(spec.get("opacity", 1.0)),
                blend=spec.get("blend", "normal"),
                mask=mask,
                dx=int(spec.get("dx", 0)),
                dy=int(spec.get("dy", 0)),
            )
        )
    out = logic.stack(layers)
    folder = _folder(root, "lookdev")
    path = inside(folder / "stack.png", root)
    path.write_bytes(logic.encode_png(out, color=True))
    return Result(True, f"图层已合成 {path}", {"path": str(path), "layers": len(layers)})


REGISTRY.add(
    Operation(
        id="lookdev.make_texture",
        label="导出无缝贴图",
        description="在项目 textures 下另存无缝底色（tile）或估算的 PBR 五张图（pbr），忽略透明通道",
        params=(
            Param("source", "path", "图片（项目目录内）", required=True),
            Param("kind", "enum", "类型", default="tile", choices=logic.TEXTURE_KINDS),
        ),
        run=_make_texture,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="lookdev.make_environment",
        label="修复接缝并设为环境",
        description="把 2∶1 全景图修复接缝后保存到项目 textures 下，可选设为场景世界环境",
        params=(
            Param("source", "path", "全景图（项目目录内）", required=True),
            Param("apply_world", "bool", "设为场景环境", default=True),
        ),
        run=_make_environment,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="lookdev.grade_image",
        label="图像处理",
        description="对项目内图片做曝光、饱和、边线、去绿幕、黑白、负片或水平翻转，保存为新 PNG",
        params=(
            Param("source", "path", "图片（项目目录内）", required=True),
            Param("mode", "enum", "操作", default="grade", choices=logic.GRADE_MODES),
            Param("exposure", "float", "曝光", default=0.0, min=-6, max=6),
            Param("saturation", "float", "饱和度", default=1.0, min=0, max=3),
            Param("strength", "float", "强度", default=1.0, min=0.01, max=5),
        ),
        run=_grade,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="lookdev.replace_region",
        label="局部替换",
        description="圆形笔刷或黑白蒙版圈定白色区域，用颜色或同尺寸图像替换，保留透明度，存入 lookdev",
        params=(
            Param("source", "path", "原图（项目目录内）", required=True),
            Param("mask", "path", "黑白蒙版，白色为替换区域；留空用笔刷", default="", subtype="FILE_PATH"),
            Param("brush_x", "float", "笔刷横向位置，左为 0", default=0.5, min=0, max=1),
            Param("brush_y", "float", "笔刷纵向位置，上为 0", default=0.5, min=0, max=1),
            Param("brush_radius", "float", "笔刷半径，相对短边", default=0.2, min=0.001, max=1),
            Param("fill", "enum", "替换方式", default="COLOR", choices=logic.REPLACE_FILLS),
            Param("color", "str", "替换颜色，#RRGGBB", default="#ff5214"),
            Param(
                "fill_image",
                "path",
                "替换图（同尺寸，替换方式为图像时必填）",
                default="",
                subtype="FILE_PATH",
            ),
        ),
        run=_replace_region,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="lookdev.relief_mesh",
        label="生成浮雕网格",
        description="把项目内图片的亮度转为浮雕网格对象",
        params=(
            Param("source", "path", "图片（项目目录内）", required=True),
            Param("strength", "float", "强度", default=1.0, min=0.01, max=5),
        ),
        run=_relief,
    )
)


REGISTRY.add(
    Operation(
        id="lookdev.layer_stack",
        label="图层合成",
        description=(
            "按 JSON 图层数组合成 PNG，首层为底图。每层为台账任务编号 job，"
            "可选 opacity、blend（normal、multiply、screen、overlay）、mask（另一台账图片的亮度）、dx、dy"
        ),
        params=(Param("layers", "str", "图层 JSON 数组（首层为底图）", required=True),),
        run=_stack,
        undo=False,
    )
)
