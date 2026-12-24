# SPDX-License-Identifier: GPL-3.0-only. Migrated from MRelay/lookdev/{texture,imaging}.py.
"""Texture, environment and grading pixels. No bpy: inputs are float32 arrays with values in [0, 1]."""

from __future__ import annotations

import math
import re
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import panorama, tiling

FloatImage = NDArray[np.float32]
GRADE_MODES = ("grade", "line", "key", "mirror", "gray", "invert")
TEXTURE_KINDS = ("tile", "pbr")
REPLACE_FILLS = ("COLOR", "IMAGE")
MIN_SIDE = 16
MAX_TEXTURE_PIXELS = 4096 * 4096
MAX_REPLACE_PIXELS = 16777216
MAX_GRADE_PIXELS = 17000000
RELIEF_SIDE = 192
REPLACE_FEATHER = 0.25
_HEX = re.compile(r"#[0-9a-fA-F]{6}")
_LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
_COLOR_TYPE = {1: 0, 3: 2, 4: 6}


def check_texture_source(width: int, height: int, channels: int, is_float: bool) -> None:
    if is_float or channels != 4:
        raise ValueError("请先转换成 8 位 RGB 或 RGBA 图像")
    if min(width, height) < MIN_SIDE or width * height > MAX_TEXTURE_PIXELS:
        raise ValueError("短边至少 16 像素，总像素不能超过 4096 × 4096")


def check_replace_source(width: int, height: int, channels: int, is_float: bool) -> None:
    if is_float or channels != 4:
        raise ValueError("请先转换成 8 位 RGBA 图像")
    if width * height > MAX_REPLACE_PIXELS:
        raise ValueError("局部替换最大 1677 万像素")


def upright(pixels: FloatImage) -> FloatImage:
    """Blender stores rows bottom-up; texture v runs the other way, so flip to image order."""
    return np.ascontiguousarray(pixels[::-1])


def texture_maps(rgb: FloatImage, kind: str) -> list[tuple[str, FloatImage, bool]]:
    if kind not in TEXTURE_KINDS:
        raise ValueError("未知贴图类型")
    base = tiling.close_seams(rgb)
    maps = [("BaseColor.png", base, True)]
    if kind == "pbr":
        height = tiling.height_map(base)
        maps += [
            ("Height.png", height, False),
            ("NormalGL.png", tiling.normal_map(height), False),
            ("Roughness.png", tiling.roughness_map(base, height), False),
            ("AO.png", tiling.occlusion_map(height), False),
        ]
    return maps


def environment_maps(rgb: FloatImage) -> list[tuple[str, FloatImage, bool]]:
    if rgb.shape[1] != 2 * rgb.shape[0]:
        raise ValueError("环境图需要宽高比 2∶1 的等距柱状全景图")
    result = panorama.soften_poles(panorama.dissolve_wrap_step(panorama.blend_wrap(rgb)))
    return [("Environment.png", result, True)]


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def encode_png(data: FloatImage, color: bool = False) -> bytes:
    """8-bit PNG of 1, 3 or 4 channels, without view transforms; ``color`` adds an sRGB chunk."""
    height, width = data.shape[:2]
    channels = 1 if data.ndim == 2 else data.shape[2]
    samples = np.rint(np.clip(data, 0, 1) * 255).astype(np.uint8).reshape(height, -1)
    filtered = np.zeros((height, 1 + samples.shape[1]), dtype=np.uint8)
    filtered[:, 1:] = samples
    header = struct.pack(">IIBBBBB", width, height, 8, _COLOR_TYPE[channels], 0, 0, 0)
    out = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
    if color:
        out += _chunk(b"sRGB", b"\x00")
    return out + _chunk(b"IDAT", zlib.compress(filtered.tobytes(), 3)) + _chunk(b"IEND", b"")


def check_grade_size(width: int, height: int) -> None:
    if width * height > MAX_GRADE_PIXELS:
        raise ValueError("请先缩小到 1700 万像素以内")


def luminance(rgb: FloatImage) -> FloatImage:
    return np.ascontiguousarray(rgb[..., :3] @ _LUMA, dtype=np.float32)


def grade(
    rgba: FloatImage, mode: str, *, exposure: float = 0.0, saturation: float = 1.0, strength: float = 1.0
) -> FloatImage:
    """One grading operation on upright RGBA. Only ``key`` and ``mirror`` touch alpha or move pixels."""
    if mode not in GRADE_MODES:
        raise ValueError("未知操作")
    a = np.array(rgba, dtype=np.float32, copy=True)
    rgb = a[..., :3]
    y = luminance(rgb)
    if mode == "key":
        diff = rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])
        a[..., 3] *= 1 - np.clip(diff * strength * 4, 0, 1)
    elif mode == "line":
        if min(y.shape) < 2:
            raise ValueError("图像过小")
        rgb[:] = (1 - np.hypot(*np.gradient(y)) * strength * 6)[..., None]
    elif mode == "gray":
        rgb[:] = y[..., None]
    elif mode == "invert":
        rgb[:] = 1 - rgb
    elif mode == "mirror":
        a = np.ascontiguousarray(a[:, ::-1])
    else:
        rgb[:] = (y[..., None] + saturation * (rgb - y[..., None])) * 2**exposure
    return np.clip(a, 0, 1)


def relief_grid(luma: NDArray[np.float32], strength: float):
    """Vertices and quad faces of a heightfield over a grid of at most ``RELIEF_SIDE`` cells a side."""
    height_px, width_px = luma.shape
    step = max(1, math.ceil(max(width_px, height_px) / RELIEF_SIDE))
    z = luma[::step, ::step]
    h, w = z.shape
    if min(h, w) < 2:
        raise ValueError("图像过窄")
    scale = max(w, h)
    verts = [
        ((i - w / 2) / scale * 4, (j - h / 2) / scale * 4, float(z[j, i]) * strength)
        for j in range(h)
        for i in range(w)
    ]
    faces = [(n, n + 1, n + w + 1, n + w) for n in range(w * (h - 1)) if n % w < w - 1]
    return verts, faces


def parse_color(value: str | Sequence[float]) -> FloatImage:
    """#RRGGBB, or three floats in [0, 1] as a sequence or 'r,g,b'."""
    if isinstance(value, str):
        text = value.strip()
        if _HEX.fullmatch(text):
            return np.array([int(text[i : i + 2], 16) / 255 for i in (1, 3, 5)], dtype=np.float32)
        try:
            value = [float(part) for part in text.split(",")]
        except ValueError:
            raise ValueError("颜色需为 #RRGGBB 或 r,g,b") from None
    try:
        rgb = np.array(value, dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError("颜色需为三个分量") from None
    if rgb.shape != (3,) or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("颜色分量需在 0 至 1 之间")
    return rgb


def brush_weight(height: int, width: int, x: float, y: float, radius: float) -> FloatImage:
    """Circle brush as a weight in [0, 1]: 1 inside the solid core, 0 outside, soft edge between.
    x, y are fractions from the top-left; radius is a fraction of the shorter side."""
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < radius <= 1):
        raise ValueError("笔刷位置需在 0 至 1 之间，半径需在 0 与 1 之间")
    yy, xx = np.ogrid[:height, :width]
    distance = np.hypot(xx + 0.5 - x * width, yy + 0.5 - y * height) / (min(width, height) * radius)
    return np.clip((1 - distance) / REPLACE_FEATHER, 0, 1).astype(np.float32)


def replace_region(rgba: FloatImage, weight: FloatImage, fill: FloatImage) -> FloatImage:
    """Blend RGB toward ``fill`` by ``weight``. Weight 0 keeps a pixel bit for bit, weight 1 sets the
    fill exactly, and alpha is never touched. ``fill`` is one colour (3,) or an image (h, w, 3)."""
    height, width = rgba.shape[:2]
    if weight.shape != (height, width):
        raise ValueError("黑白蒙版必须与原图同尺寸")
    if fill.ndim == 3 and fill.shape != (height, width, 3):
        raise ValueError("替换图必须与原图同尺寸")
    k = weight[..., None].astype(np.float32)
    blended = np.clip((1 - k) * rgba[..., :3] + k * fill, 0, 1)
    out = np.array(rgba, dtype=np.float32, copy=True)
    out[..., :3] = np.where(k > 0, blended, rgba[..., :3])
    return out


BLEND_MODES = ("normal", "multiply", "screen", "overlay")
MAX_LAYERS = 16


@dataclass(frozen=True)
class Layer:
    pixels: FloatImage
    opacity: float = 1.0
    blend: str = "normal"
    mask: NDArray[np.float32] | None = None
    dx: int = 0
    dy: int = 0


def _blend(backdrop: FloatImage, source: FloatImage, mode: str) -> FloatImage:
    if mode == "normal":
        return source
    if mode == "multiply":
        return backdrop * source
    if mode == "screen":
        return backdrop + source - backdrop * source
    low = 2 * backdrop * source
    high = source + (2 * backdrop - 1) - source * (2 * backdrop - 1)
    return np.where(backdrop <= 0.5, low, high)


def composite(base: FloatImage, layer: Layer) -> FloatImage:
    """Source-over compositing of one layer, with its blend mode applied to the colour where both overlap."""
    if layer.blend not in BLEND_MODES:
        raise ValueError("未知混合模式")
    if not 0 <= layer.opacity <= 1:
        raise ValueError("不透明度需在 0 到 1 之间")
    out = np.array(base, dtype=np.float32, copy=True)
    height, width = out.shape[:2]
    src = layer.pixels
    x0, y0 = max(0, layer.dx), max(0, layer.dy)
    x1, y1 = min(width, layer.dx + src.shape[1]), min(height, layer.dy + src.shape[0])
    if x0 >= x1 or y0 >= y1:
        return out
    top = src[y0 - layer.dy : y1 - layer.dy, x0 - layer.dx : x1 - layer.dx]
    alpha = top[..., 3] * layer.opacity
    if layer.mask is not None:
        if layer.mask.shape != src.shape[:2]:
            raise ValueError("蒙版尺寸需与图层一致")
        alpha = alpha * layer.mask[y0 - layer.dy : y1 - layer.dy, x0 - layer.dx : x1 - layer.dx]
    region = out[y0:y1, x0:x1]
    cb, ab = region[..., :3], region[..., 3]
    cs = top[..., :3]
    mixed = _blend(cb, cs, layer.blend)
    ar = alpha + ab - alpha * ab
    safe = np.where(ar > 0, ar, 1.0)[..., None]
    color = (
        (1 - alpha)[..., None] * ab[..., None] * cb
        + alpha[..., None] * ((1 - ab)[..., None] * cs + ab[..., None] * mixed)
    ) / safe
    region[..., :3] = np.where(ar[..., None] > 0, color, 0.0)
    region[..., 3] = ar
    return np.clip(out, 0, 1)


def stack(layers: Sequence[Layer]) -> FloatImage:
    """Compose layers bottom to top; the first layer is the canvas and must be opaque at offset zero."""
    if not 1 <= len(layers) <= MAX_LAYERS:
        raise ValueError(f"图层数需在 1 到 {MAX_LAYERS} 之间")
    base = layers[0]
    if base.dx or base.dy or base.mask is not None:
        raise ValueError("底图不能偏移或加蒙版")
    canvas = np.array(base.pixels, dtype=np.float32, copy=True)
    for layer in layers[1:]:
        canvas = composite(canvas, layer)
    return canvas
