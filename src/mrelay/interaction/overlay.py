# SPDX-License-Identifier: GPL-3.0-only. Migrated from MRelay/interaction/overlay.py.
"""Viewport-only drawing. No OS mouse emulation or synthetic key presses."""

import math

import blf
import bpy
import gpu
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from .logic import drag_point, pointer
from .logic import visible_steps as _visible

COLORS = {
    "建模": (0.2157, 0.4706, 0.898, 1.0),
    "摄影": (0.42, 0.74, 1.0, 1.0),
    "灯光": (1.0, 0.78, 0.30, 1.0),
    "复核": (0.82, 0.59, 1.0, 1.0),
    "导出": (1.0, 0.51, 0.42, 1.0),
}
WHITE = (0.96, 0.97, 1.0, 1.0)


def world_point(step):
    if step.obj:
        return step.obj.matrix_world @ Vector(step.local)
    return Vector(step.world)


def project(ctx, point):
    value = view3d_utils.location_3d_to_region_2d(ctx.region, ctx.region_data, point)
    return tuple(value) if value is not None and all(map(math.isfinite, value)) else None


def visible_steps(settings):
    indices = _visible([step.role for step in settings.steps], settings.index)
    return [(index, settings.steps[index]) for index in indices]


def _shape(shader, kind, points, color):
    batch = batch_for_shader(shader, kind, {"pos": points})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _rect(shader, x, y, w, h, color):
    _shape(shader, "TRIS", [(x, y), (x + w, y), (x + w, y + h), (x, y), (x + w, y + h), (x, y + h)], color)


def _text(x, y, text, color, size=13, width=240):
    blf.size(0, size)
    blf.color(0, *color)
    blf.position(0, x, y, 0)
    if blf.dimensions(0, text)[0] > width:
        while text and blf.dimensions(0, text + "…")[0] > width:
            text = text[:-1]
        text += "…"
    blf.draw(0, text)


def draw():
    ctx = bpy.context
    if not ctx.region_data or not hasattr(ctx.scene, "mr_demo"):
        return
    cfg = ctx.scene.mr_demo
    if not cfg.show or not cfg.steps:
        return
    left = 16 + max([r.width for r in ctx.area.regions if r.type == "TOOLS"] or [0])
    right = ctx.region.width - 18 - max([r.width for r in ctx.area.regions if r.type == "UI"] or [0])
    height = ctx.region.height
    if right - left < 130 or height < 115:
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    old = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        items = visible_steps(cfg)
        spacing = min(52, (height - 67) / len(items))
        card_w = min(260, max(115, (right - left) * 0.34))
        lines = []
        for lane, (index, step) in enumerate(items):
            color = COLORS.get(step.role, WHITE)
            top = height - 64 - lane * spacing
            anchor = (left + card_w, top - spacing * 0.44)
            end = project(ctx, world_point(step))
            hidden = end is None or not (left <= end[0] <= right and 0 <= end[1] <= height)
            if end is not None and step.has_target:
                end = (min(max(end[0], left), right), min(max(end[1], 12), height - 12))
                origin = anchor
                if index == cfg.index:
                    for previous in range(index - 1, -1, -1):
                        prev = cfg.steps[previous]
                        if prev.role == step.role:
                            start = project(ctx, world_point(prev))
                            if start and left <= start[0] <= right and 0 <= start[1] <= height:
                                origin = start
                            break
                    end = drag_point(origin, end, cfg.phase * 3.2)
                _shape(shader, "LINES", [anchor, end], (*color[:3], 0.72))
                _shape(shader, "TRIS", pointer(end, anchor), color)
                ring = [
                    (end[0] + 7 * math.cos(i * math.pi / 12), end[1] + 7 * math.sin(i * math.pi / 12))
                    for i in range(25)
                ]
                _shape(shader, "LINE_STRIP", ring, color)
            lines.append((step, color, top, index, hidden))
        for step, color, top, index, hidden in lines:
            _rect(
                shader,
                left,
                top - spacing + 3,
                card_w,
                spacing - 3,
                (0.02, 0.035, 0.052, 0.95 if index == cfg.index else 0.78),
            )
            _rect(shader, left, top - spacing + 3, 3, spacing - 3, color)
            label = step.role + "   " + (step.obj.name if step.obj else step.target)
            if hidden and step.has_target:
                label += " · 画外"
            if spacing > 34:
                _text(left + 10, top - 18, label, color, 13, card_w - 18)
                _text(left + 10, top - 36, step.message, WHITE, 12, card_w - 18)
            else:
                _text(left + 8, top - spacing + 6, label, color, 11, card_w - 14)
        state = "录制" if cfg.recording else "播放" if cfg.playing else "查看"
        _rect(shader, left, 14, card_w, 28, (0.025, 0.04, 0.06, 0.9))
        _text(
            left + 10,
            23,
            f"{state}   {cfg.index + 1}/{len(cfg.steps)}   " + cfg.steps[cfg.index].message,
            WHITE,
            13,
            card_w - 18,
        )
    finally:
        gpu.state.blend_set(old)
