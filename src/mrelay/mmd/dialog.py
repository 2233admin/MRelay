# SPDX-License-Identifier: GPL-3.0-only
"""Viewport-only import dialog. Draw with the active MRelay studio palette."""

import math
from pathlib import Path

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

from .workflow import OPTIONS

FONT = Path(__file__).resolve().parents[1] / "infheart/src/studio/gui/app/fonts/InfHeartSansSC-Medium.ttf"
_font = None
handles = set()


def theme():
    from ..infheart.src.studio.gui.app.themes import get_theme
    from ..infheart.src.studio.gui.app.themes.manager import theme_manager
    from ..infheart.src.utils import get_pref

    pref = get_pref()
    if not pref:
        return get_theme()
    return theme_manager.resolve_theme(
        pref.ui_theme,
        corner_style=pref.ui_corner_style,
        corner_smoothing=getattr(pref, "corner_smoothing", 0.0),
        corner_radius_scale=getattr(pref, "corner_radius_scale", 1.0),
        corner_smoothing_scope=getattr(pref, "corner_smoothing_scope", "CONTROLS"),
    )


def close(op):
    handle = getattr(op, "_draw", None)
    if handle in handles:
        bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        handles.remove(handle)
    op._draw = None
    if bpy.context.area:
        bpy.context.area.tag_redraw()


def cleanup():
    global _font
    for handle in list(handles):
        bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        handles.remove(handle)
    if _font is not None and _font > 0:
        blf.unload(str(FONT))
    _font = None


def start(op, context):
    global _font
    op._skin = theme()
    if _font is None:
        _font = max(0, blf.load(str(FONT))) if FONT.exists() else 0
    view = next(r for r in context.area.regions if r.type == "WINDOW")
    op._region = view.as_pointer()
    op._origin = (view.x, view.y)
    op._hot = None
    op._hits = []
    op._draw = bpy.types.SpaceView3D.draw_handler_add(draw, (op,), "WINDOW", "POST_PIXEL")
    handles.add(op._draw)
    context.window_manager.modal_handler_add(op)
    context.area.tag_redraw()
    return {"RUNNING_MODAL"}


def draw(op):
    context = bpy.context
    if context.region.as_pointer() != op._region:
        return
    op._origin = (context.region.x, context.region.y)
    skin = op._skin
    p, r = skin.palette, skin.radius
    rows = []
    if op._models:
        if getattr(op, "_static", False):
            rows += ["autobind", "bind_info"]
        else:
            rows += ["flow"]
            if op._opts.get("wait_ai"):
                rows += ["prepare_info"]
            else:
                rows += ["mode", "weight", "material", "face"]
                if op._opts.get("mode") != "MMD" and op._opts.get("weight") == "KEEP":
                    rows += ["seam_options"]
                rows += ["section", "skirt", "hair", "bust", "ribbon", "other", "flags"]
    if op._entries:
        if op._targets:
            rows.append("target")
        rows += ["fit", "timing", "layer"]
    h = 162 + 36 * len(rows)
    w = 530
    area = context.region
    s = min(context.preferences.system.ui_scale or 1.0, (area.width - 12) / w, (area.height - 12) / h)
    if s <= 0:
        return
    x0 = (area.width - w * s) * 0.5
    y0 = (area.height + h * s) * 0.5
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    op._hits = []

    def box(x, y, b, a, color, rad=0):
        rad = min(max(0, rad), a / 2, b / 2)
        pts = []
        for cx, cy, angle in [
            (x + rad, y + rad, 180),
            (x + b - rad, y + rad, 270),
            (x + b - rad, y + a - rad, 0),
            (x + rad, y + a - rad, 90),
        ]:
            for i in range(7):
                t = math.radians(angle + 15 * i)
                pts.append((x0 + (cx + rad * math.cos(t)) * s, y0 - (cy + rad * math.sin(t)) * s))
        batch = batch_for_shader(
            shader, "TRIS", {"pos": pts}, indices=[(0, i, i + 1) for i in range(1, len(pts) - 1)]
        )
        shader.bind()
        shader.uniform_float("color", tuple(color))
        batch.draw(shader)

    def label(x, y, value, color, size=13, center=False, limit=460):
        blf.size(_font, max(7, round(size * s)))
        width = blf.dimensions(_font, value)[0]
        if width > limit * s:
            value = value[: max(1, int(len(value) * limit * s / width) - 2)] + "…"
            width = blf.dimensions(_font, value)[0]
        blf.position(_font, x0 + x * s - (width * 0.5 if center else 0), y0 - (y + size * 0.35) * s, 0)
        blf.color(_font, *color)
        blf.draw(_font, value)

    def button(x, y, b, txt, token, on=False, primary=False):
        hot = op._hot == token
        fill = (
            (p.accent_hovered if hot else p.accent)
            if primary
            else (p.surface_hovered if hot else p.surface_raised)
        )
        if on or primary:
            box(x, y, b, 29, p.accent, r.control)
            if not primary:
                box(x + 1, y + 1, b - 2, 27, fill, r.control)
            else:
                box(x, y, b, 29, fill, r.control)
        else:
            box(x, y, b, 29, fill, r.control)
        ink = (
            ((0.04, 0.04, 0.05, 1) if sum(fill[:3]) > 1.49 else (1, 1, 1, 1))
            if primary
            else (p.accent if on else p.text)
        )
        label(x + b * 0.5, y + 14, txt, ink, 12, True, b - 8)
        op._hits.append((x0 + x * s, y0 - (y + 29) * s, x0 + (x + b) * s, y0 - y * s, token))

    old = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        box(-x0 / s, (y0 - area.height) / s, area.width / s, area.height / s, p.modal_dim)
        box(0, 0, w, h, p.border, r.popup)
        box(1, 1, w - 2, h - 2, p.bg_base, r.popup)
        box(19, 20, 4, 23, p.accent, 2)
        label(32, 31, "MRelay   /   MMD 导入", p.text, 18)
        label(22, 61, op._summary, p.text_muted, 12, limit=480)
        box(20, 79, w - 40, 1, p.divider)
        for i, key in enumerate(rows):
            y = 91 + 36 * i
            if key == "flow":
                label(22, y + 14, "导入流程", p.accent, 13)
                button(134, y, 180, "预处理后提需求", ("wait_ai", True), op._opts.get("wait_ai"))
                button(320, y, 186, "直接选择方案", ("wait_ai", False), not op._opts.get("wait_ai"))
            elif key == "prepare_info":
                label(22, y + 14, "保留原绑定与表情，先在本机检查，再由你决定如何调整。", p.text_muted, 12)
            elif key == "autobind":
                label(22, y + 14, "人形绑定", p.accent, 13)
                button(134, y, 180, "本地绑定与权重修复", ("raw", False), not op._opts.get("raw"))
                button(320, y, 186, "只导入原模型", ("raw", True), op._opts.get("raw", False))
            elif key == "bind_info":
                text = (
                    "不创建骨架，保留模型与材质"
                    if op._opts.get("raw")
                    else "支持直立 A / T 姿势，已绑定模型保留原骨架"
                )
                label(22, y + 14, text, p.text_muted, 12)
            elif key == "seam_options":
                label(22, y + 14, "接缝处理", p.text_muted)
                button(134, y, 180, "保留原状", ("seam_fix", False), not op._opts.get("seam_fix", True))
                button(320, y, 186, "对齐安全接缝权重", ("seam_fix", True), op._opts.get("seam_fix", True))
            elif key == "section":
                label(22, y + 14, "物理设置", p.accent, 13)
                label(134, y + 14, "布料直接模拟 · 代理保留原网格", p.text_muted, 12)
            elif key == "flags":
                for x, k, title in [
                    (22, "simulate", "刚体模拟"),
                    (144, "collision", "身体碰撞"),
                    (266, "soft", "PMX 软体"),
                    (388, "fill_missing", "补胸部物理"),
                ]:
                    button(x, y, 117, title, ("toggle", k), op._opts[k])
            elif key == "target":
                label(22, y + 14, "动作目标", p.text_muted)
                button(134, y, 372, "‹    " + op._targets[op._index].name + "    ›", ("cycle", "target"))
            else:
                title, items = OPTIONS[key]
                label(22, y + 14, title, p.text_muted)
                b = 378 / len(items)
                for j, (val, txt) in enumerate(items.items()):
                    button(134 + j * b, y, b - 6, txt, (key, val), op._opts[key] == val)
        box(20, h - 61, w - 40, 1, p.divider)
        if not getattr(op, "_static", False):
            button(22, h - 45, 169, "记住设置并跳过弹窗", ("toggle", "remember"), op._opts["remember"])
        button(288, h - 45, 86, "取消", ("cancel", None))
        button(382, h - 45, 124, "确认导入", ("ok", None), primary=True)
    finally:
        gpu.state.blend_set(old)
