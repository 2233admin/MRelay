# SPDX-License-Identifier: GPL-3.0-only
"""The marks a pen leaves: pictures laid along a stroke, computed here so none has to be shipped."""

from __future__ import annotations

import bpy
import numpy as np

from . import pencil_stamp

BRUSHES = ("平滑", "铅笔", "毛笔", "蜡笔")
# How long the picture lies along the stroke, in the units of the stroke material.
REACH = {"铅笔": 100.0, "毛笔": 800.0, "蜡笔": 300.0}
LONG, HIGH = 1024, 128  # along and across the stroke


def _noise(rng, along, across):
    """Smooth random numbers with this many cells each way; repeats along the stroke."""
    cells = rng.random((across + 1, along))
    x = np.linspace(0, along, LONG, endpoint=False)
    y = np.linspace(0, across, HIGH)
    i, j = x.astype(int), np.minimum(y.astype(int), across - 1)
    s, t = x - i, (y - j)[:, None]
    s, t = s * s * (3 - 2 * s), t * t * (3 - 2 * t)
    low = cells[j][:, i] * (1 - s) + cells[j][:, (i + 1) % along] * s
    high = cells[j + 1][:, i] * (1 - s) + cells[j + 1][:, (i + 1) % along] * s
    return low * (1 - t) + high * t


def alpha(brush):
    """How much ink lies where, 0 to 1; rows run across the stroke."""
    rng = np.random.default_rng(BRUSHES.index(brush))
    across = np.abs(np.linspace(-1, 1, HIGH))[:, None]
    if brush == "铅笔":  # graphite catches the grain of the paper, less so where it is pressed
        grain = 0.55 * _noise(rng, 200, 26) + 0.45 * _noise(rng, 90, 12)
        edge = 0.82 + 0.16 * (_noise(rng, 40, 1) - 0.5)
        return np.clip((grain - 0.30 - 0.25 * across**2) * 5.0, 0, 1) * np.clip((edge - across) * 9, 0, 1)
    if brush == "毛笔":  # hairs that run dry one by one
        hairs = 0.65 * _noise(rng, 7, 30) + 0.35 * _noise(rng, 30, 60)
        edge = 0.9 + 0.14 * (_noise(rng, 10, 1) - 0.5)
        return np.clip((hairs - 0.24 - 0.22 * across) * 7.0, 0, 1) * np.clip((edge - across) * 14, 0, 1)
    if brush == "蜡笔":
        grain = 0.5 * _noise(rng, 120, 14) + 0.5 * _noise(rng, 45, 7)
        edge = 0.8 + 0.4 * (_noise(rng, 60, 2) - 0.5)
        return np.clip((grain - 0.38) * 7.0, 0, 1) * np.clip((edge - across) * 8, 0, 1)
    return np.ones((HIGH, LONG))


def _picture(brush):
    name = f"MRelay · 笔刷 · {brush}"
    image = bpy.data.images.get(name)
    if image is None:
        image = bpy.data.images.new(name, LONG, HIGH, alpha=True)
        pixels = np.ones((HIGH, LONG, 4), np.float32)
        pixels[..., 3] = alpha(brush)
        image.pixels.foreach_set(pixels.ravel())
        image.pack()
    return image


def ink(name, v):
    """The stroke material of a pen."""
    brush, file, length = v["brush"], v["brush_map"], v["brush_length"]
    mat = bpy.data.materials.new(name)
    bpy.data.materials.create_gpencil_data(mat)
    pen = mat.grease_pencil
    pen.color = (0, 0, 0, 1)
    if v["stamp"] != "不用":
        if pencil_stamp.pictured(v):
            pencil_stamp.ink(mat, v)
    elif file or brush != BRUSHES[0]:
        pen.stroke_style = "TEXTURE"
        image, amount = (
            bpy.data.images.load(file, check_existing=True) if file else _picture(brush),
            v["brush_amount"],
        )
        if amount < 1:  # nought is a line without a picture
            image = pencil_stamp.remade(
                repr([file or brush, amount]),
                lambda: 1.0 - amount * (1.0 - pencil_stamp.pixels_of(image)[..., 3]),
            )
        pen.stroke_image = image
        pen.mix_stroke_factor = 1.0  # the picture only says where ink lies
        pen.pixel_size = REACH.get(brush, 300.0) * length
    return mat
