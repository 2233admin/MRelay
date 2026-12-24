# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/tools/blender_scene/image_review_tools.py
"""image.inspect and image.compare_crop: local checks on saved images. The pixels never leave the machine.

Images are read through Blender and removed again; the path parameters are confined to the project folder
by core.ops for agents. bpy lives here; the checks are in logic.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bpy
import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result
from . import logic

SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
MAX_PIXELS = 40_000_000


def _load_rgba(path: Path) -> np.ndarray:
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"只支持 PNG、JPEG、WebP：{path.name}")
    if not path.is_file():
        raise ValueError(f"没有图片：{path.name}")
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = (int(v) for v in image.size)
        if width <= 0 or height <= 0:
            raise ValueError(f"无法读取图片：{path.name}")
        if width * height > MAX_PIXELS:
            raise ValueError(f"图片超过 {MAX_PIXELS} 像素")
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return logic.blender_pixels_to_rgba(pixels, width, height)
    finally:
        bpy.data.images.remove(image)


def _inspect_op(ctx, v: dict[str, Any]) -> Result:
    path = Path(v["path"]).expanduser()
    rgba = _load_rgba(path)
    report = logic.content_report(rgba)
    report["path"] = str(path)
    return Result(True, f"{path.name}：{report['size'][0]}x{report['size'][1]} px", report)


def _compare_op(ctx, v: dict[str, Any]) -> Result:
    if v["scale"] < 1 or v["scale"] > logic.MAX_SCALE:
        raise ValueError(f"scale 须在 1 到 {logic.MAX_SCALE} 之间")
    source = _load_rgba(Path(v["source"]).expanduser())
    crop = _load_rgba(Path(v["crop"]).expanduser())
    report = logic.compare_crop(
        source,
        crop,
        x=v["x"],
        y=v["y"],
        width=v["width"],
        height=v["height"],
        scale=v["scale"],
        tolerance=v["tolerance"],
    )
    verdict = "一致" if report["match"] else "不一致"
    return Result(True, f"裁剪图与源图区域{verdict}", report)


_PATH = Param("path", "path", "图片路径（项目目录内）", required=True)
_SOURCE = Param("source", "path", "源图路径（项目目录内）", required=True)
_CROP = Param("crop", "path", "裁剪图路径（项目目录内）", required=True)
_COORD = Param("x", "int", "源图矩形左边（像素）", required=True, min=0, max=100_000)
_ROW = Param("y", "int", "源图矩形上边（像素）", required=True, min=0, max=100_000)
_W = Param("width", "int", "矩形宽（像素）", required=True, min=1, max=100_000)
_H = Param("height", "int", "矩形高（像素）", required=True, min=1, max=100_000)
_SCALE = Param("scale", "int", "最近邻放大倍数", default=1, min=1, max=logic.MAX_SCALE)
_TOLERANCE = Param("tolerance", "int", "单通道容差", default=0, min=0, max=logic.MAX_TOLERANCE)

REGISTRY.add(
    Operation(
        id="image.inspect",
        label="检查图片",
        description="已保存图片的尺寸、透明度、非透明内容范围，以及内容是否贴边（不回传图片）",
        params=(_PATH,),
        run=_inspect_op,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="image.compare_crop",
        label="比对裁剪",
        description="把裁剪图与源图的矩形区域逐像素比较（可按最近邻放大），给出不一致的位置",
        params=(_SOURCE, _CROP, _COORD, _ROW, _W, _H, _SCALE, _TOLERANCE),
        run=_compare_op,
        undo=False,
        effect="readonly",
    )
)
