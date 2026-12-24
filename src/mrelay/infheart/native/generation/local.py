# SPDX-License-Identifier: GPL-3.0-only
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import struct
import zlib

import bpy
import numpy as np


def folder(root):
    path = Path(root) / "generation" / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
    path.mkdir(parents=True)
    return path


def render(scene, directory, movie=False, frames=24):
    if not scene.camera:
        raise ValueError("请先指定活动相机")
    start = scene.frame_current
    if movie and start + frames - 1 > 1048574:
        raise ValueError("帧区间超出范围")
    if movie and not 2 <= frames <= 240:
        raise ValueError("短片长度需要 2 至 240 帧")
    tmp = scene.copy()
    try:
        r = tmp.render
        r.use_compositing = r.use_sequencer = r.use_multiview = r.use_border = False
        r.use_stamp = False
        r.use_file_extension = True
        if movie:
            if any((v * r.resolution_percentage // 100) % 2 for v in (r.resolution_x, r.resolution_y)):
                raise ValueError("请将视频实际宽高都设为偶数")
            tmp.frame_end = start + frames - 1
            tmp.frame_start = start
            tmp.frame_step = 1
            tmp.use_preview_range = False
            r.image_settings.media_type = "VIDEO"
            r.image_settings.file_format = "FFMPEG"
            r.ffmpeg.format = "MPEG4"
            r.ffmpeg.codec = "H264"
            r.ffmpeg.audio_codec = "NONE"
            r.ffmpeg.use_autosplit = False
            r.filepath = str(directory / "clip")
        else:
            r.image_settings.media_type = "IMAGE"
            r.image_settings.file_format = "PNG"
            r.image_settings.color_mode = "RGBA"
            r.image_settings.color_depth = "8"
            r.filepath = str(directory / "still.png")
        status = bpy.ops.render.render(scene=tmp.name, animation=movie, write_still=not movie)
        output = next(directory.glob("*.mp4"), None) if movie else directory / "still.png"
        if status != {"FINISHED"} or output is None or not output.is_file() or not output.stat().st_size:
            raise ValueError("未生成文件，请检查相机、分辨率与渲染器")
        return output
    finally:
        bpy.data.scenes.remove(tmp)


def read(path):
    if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("请选择 PNG、JPEG 或 WebP")
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = image.size
        if image.is_float or image.channels != 4 or not 0 < w*h <= 16777216:
            raise ValueError("需使用 8 位图片，最大 1677 万像素")
        data = np.empty(w*h*4, dtype=np.float32)
        image.pixels.foreach_get(data)
        return data.reshape(h, w, 4)[::-1]
    finally:
        bpy.data.images.remove(image)


def save_png(path, rgba):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    h, w = rgba.shape[:2]
    with path.open("xb") as out:
        out.write(b"\x89PNG\r\n\x1a\n")
        out.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)))
        encoder = zlib.compressobj(3)
        for row in np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8):
            block = encoder.compress(b"\0" + row.tobytes())
            if block:
                out.write(chunk(b"IDAT", block))
        out.write(chunk(b"IDAT", encoder.flush()))
        out.write(chunk(b"IEND", b""))


def paint(source, output, color, mask=None, replacement=None, x=.5, y=.5, radius=.2, feather=.25):
    """White reveals replacement. Preserve every original alpha sample."""
    rgba = read(source)
    h, w = rgba.shape[:2]
    if mask:
        alpha = read(mask)[..., 0]
        if alpha.shape != (h, w):
            raise ValueError("黑白蒙版必须与原图同尺寸")
    else:
        yy, xx = np.ogrid[:h, :w]
        distance = np.hypot(xx + .5 - x * w, yy + .5 - y * h) / (min(w, h) * radius)
        alpha = np.clip((1 - distance) / max(feather, 1e-6), 0, 1).astype(np.float32)
    target = np.array(color, dtype=np.float32)
    if replacement:
        target = read(replacement)[..., :3]
        if target.shape[:2] != (h, w):
            raise ValueError("替换图必须与原图同尺寸")
    rgba[..., :3] += alpha[..., None] * (target - rgba[..., :3])
    save_png(output, rgba)
    return output


def _pixels(source):
    rgba = read(source)
    if rgba.shape[0]*rgba.shape[1] > 4096*2048:
        raise ValueError("选区或模糊处理最多支持 838 万像素")
    return np.ascontiguousarray(np.rint(rgba.clip(0,1)*255), dtype=np.uint8)


def cutout(source, directory, x, y, tolerance, contiguous, invert, sample_size=1):
    """Write a straight-alpha cutout and a reusable full-resolution mask."""
    from .wand import WandSettings, select_color_region
    rgba = _pixels(source)
    settings = WandSettings(tolerance, sample_size, contiguous, True)
    selection = select_color_region(rgba, (x,y), settings)
    if not selection.any():
        raise ValueError("没有选中颜色，请更换采样点或提高容差")
    if invert:
        selection = 255-selection
    alpha = rgba[...,3].astype(np.float32)/255
    weight = selection.astype(np.float32)/255
    if not (weight*alpha).any():
        raise ValueError("选区内没有可见内容，请检查反选和采样点")
    mask = np.ones(rgba.shape,dtype=np.float32)
    mask[...,:3] = weight[...,None]
    save_png(directory/'selection.png',mask)
    del mask
    result = rgba.astype(np.float32)/255
    result[...,3] *= weight
    save_png(directory/'cutout.png',result)
    return directory/'cutout.png',directory/'selection.png'


def blur_image(source, output, kind, amount, angle, mask=None):
    from .blur import blur_rgba
    rgba = _pixels(source)
    blurred = blur_rgba(rgba,kind,amount,angle).astype(np.float32)/255
    if mask:
        weight=read(mask)[...,0:1]
        if weight.shape[:2]!=rgba.shape[:2]:
            raise ValueError('黑白蒙版必须与原图同尺寸')
        # Blend in premultiplied space to preserve transparency on soft edges.
        src=rgba.astype(np.float32)/255
        a=src[...,3:]*(1-weight)
        b=blurred[...,3:]*weight
        alpha=a+b
        rgb=src[...,:3]*a+blurred[...,:3]*b
        np.divide(rgb,alpha,out=blurred[...,:3],where=alpha>0)
        blurred[...,3:]=alpha
        blurred[weight[...,0]==0]=src[weight[...,0]==0]
    save_png(output,blurred)
    return output
