# SPDX-License-Identifier: GPL-3.0-only
"""A light, theme-driven status card. Geometry is batched, never touches scene data."""

import math
import time

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

from . import dialog


def mix(a, b, t):
    return tuple((1.0 - t) * x + t * y for x, y in zip(a, b))


class Meter:
    def __init__(self, context, *, opts=None, interactive=False):
        self.ctx = context
        self.live = not bpy.app.background and bool(context.window and context.area)
        self.handle = None
        self.percent = 0
        self.label = "准备角色"
        self.last = 0.0
        self.start = time.monotonic()
        self.interactive = interactive
        self.compact = bool((opts or {}).get("compact", False))
        self.animate = bool((opts or {}).get("motion_fx", True))
        self.hot = None
        self.hits = {}
        self.state = {}
        self.shown = 0.0
        self.stamp = self.start
        self.closed = False

    def __enter__(self):
        if self.live:
            self.wm = self.ctx.window_manager
            self.workspace = self.ctx.workspace
            self.wm.progress_begin(0, 100)
            if self.ctx.area.type == "VIEW_3D":
                self.area = self.ctx.area.as_pointer()
                self.skin = dialog.theme()
                if dialog._font is None:
                    dialog._font = max(0, blf.load(str(dialog.FONT))) if dialog.FONT.exists() else 0
                self.handle = bpy.types.SpaceView3D.draw_handler_add(self.draw, (), "WINDOW", "POST_PIXEL")
                dialog.handles.add(self.handle)
        return self

    def __call__(self, value, label):
        percent = max(0, min(100, round(value * 100)))
        if self.percent == percent and self.label == label:
            return
        self.percent = percent
        self.label = label
        if not self.live:
            print("MRelay", percent, "%", label, flush=True)
            return
        self.wm.progress_update(percent)
        self.workspace.status_text_set(f"MRelay   {percent}%   {label}")
        if self.ctx.area:
            self.ctx.area.tag_redraw()
        if not self.interactive and time.monotonic() - self.last > 0.12 and bpy.ops.wm.redraw_timer.poll():
            self.last = time.monotonic()
            try:
                bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            except RuntimeError:
                pass

    def event(self, event):
        hit = next(
            (
                k
                for k, (x, y, u, v) in self.hits.items()
                if x <= event.mouse_x <= u and y <= event.mouse_y <= v
            ),
            None,
        )
        self.hot = hit
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            if hit == "fold":
                self.compact = not self.compact
            return hit
        return None

    def draw(self):
        area = bpy.context.area
        if self.closed or not area or area.as_pointer() != self.area:
            return
        region = bpy.context.region
        if region.width < 160 or region.height < 90:
            return
        f = dialog._font or 0
        p = self.skin.palette
        now = time.monotonic()
        elapsed = now - self.start
        fraction = max(0, min(1, self.percent / 100.0))
        self.shown = (
            fraction
            if not self.animate or fraction >= 1
            else self.shown + (fraction - self.shown) * (1 - math.exp(-14 * max(0, now - self.stamp)))
        )
        self.stamp = now
        small = self.compact or region.height < 245 or region.width < 365 or not self.interactive
        w = 398 if small else 428
        h = 67 if small else 197
        scale = min(
            bpy.context.preferences.system.ui_scale or 1, (region.width - 24) / w, (region.height - 34) / h
        )
        if scale < 0.38:
            return
        x0 = max(12, region.width - w * scale - 22)
        y0 = min(region.height - 8, h * scale + 30)
        s = gpu.shader.from_builtin("UNIFORM_COLOR")
        self.hits = {}
        phase = elapsed * 0.57 % 1 if self.animate else 0.5

        def xy(x, y):
            return x0 + x * scale, y0 - y * scale

        def draw_tris(points, indices, color):
            if not indices:
                return
            s.bind()
            s.uniform_float("color", tuple(color))
            batch_for_shader(s, "TRIS", {"pos": points}, indices=indices).draw(s)

        def box(x, y, width, height, color, radius=0):
            if width <= 0.1 or height <= 0.1:
                return
            r = min(width / 2, height / 2, max(0, radius))
            if r:
                pts = [
                    xy(a + r * math.cos(math.radians(d + i * 15)), b + r * math.sin(math.radians(d + i * 15)))
                    for a, b, d in [
                        (x + r, y + r, 180),
                        (x + width - r, y + r, 270),
                        (x + width - r, y + height - r, 0),
                        (x + r, y + height - r, 90),
                    ]
                    for i in range(7)
                ]
            else:
                pts = [xy(x, y), xy(x + width, y), xy(x + width, y + height), xy(x, y + height)]
            draw_tris(pts, [(0, j, j + 1) for j in range(1, len(pts) - 1)], color)

        def text(x, y, value, col, size=13, limit=350):
            blf.size(f, max(7, round(size * scale)))
            if blf.dimensions(f, value)[0] > limit * scale:
                while len(value) > 1 and blf.dimensions(f, value + "…")[0] > limit * scale:
                    value = value[:-1]
                value += "…"
            blf.position(f, *xy(x, y + size * 0.34), 0)
            blf.color(f, *col)
            blf.draw(f, value)

        def button(k, x, y, title):
            box(
                x,
                y,
                45,
                24,
                p.surface_hovered if self.hot == k else p.surface_raised,
                self.skin.radius.control,
            )
            text(x + 10, y + 12, title, p.accent if self.hot == k else p.text, 12)
            a, b = xy(x, y + 24)
            c, d = xy(x + 45, y)
            self.hits[k] = (a + region.x, b + region.y, c + region.x, d + region.y)

        def cloud(dots, color, r=1):
            pts = []
            ids = []
            for x, y in dots:
                base = len(pts)
                pts.extend((xy(x - r, y - r), xy(x + r, y - r), xy(x + r, y + r), xy(x - r, y + r)))
                ids.extend(((base, base + 1, base + 2), (base, base + 2, base + 3)))
            draw_tris(pts, ids, color)

        def bar(y):
            width = w - 36
            box(18, y, width, 5, p.divider, 2.5)
            length = width * self.shown
            box(18, y, length, 5, p.accent, 2.5)
            if self.animate and length > 5:
                x = (length + 46) * phase - 46
                box(18 + max(0, x), y, min(length, x + 46) - max(0, x), 5, mix(p.accent, p.text, 0.38), 2.5)

        old = gpu.state.blend_get()
        gpu.state.blend_set("ALPHA")
        try:
            radius = self.skin.radius.popup
            box(0, 3, w, h, (0, 0, 0, 0.12), radius)
            box(0, 0, w, h, p.border, radius)
            box(1, 1, w - 2, h - 2, p.bg_base, radius)
            box(17, 16, 4, 17, p.accent, 2)
            if self.interactive:
                if region.width >= 365 and region.height >= 245:
                    button("fold", w - 111, 12, "展开" if self.compact else "收起")
                button("cancel", w - 61, 12, "取消")
            if small:
                text(29, 24, self.label, p.text, 13, w - 199 if self.interactive else w - 120)
                text(w - (161 if self.interactive else 68), 24, str(self.percent) + "%", p.accent, 15)
                bar(46)
                return
            text(30, 24, "MRelay   /   角色处理", p.text, 15)
            text(213, 24, "%02d:%02d" % (elapsed // 60, elapsed % 60), p.text_muted, 12)
            box(17, 47, 106, 104, p.surface_raised, self.skin.radius.control)
            dots = self.state.get("dots")
            line = 55 + 87 * (1.0 - math.cos(phase * math.tau)) * 0.5
            if dots:
                pts = [(26 + x * 1.60, 143 - y * 1.6) for x, y in dots]
                cloud(pts, mix(p.surface_raised, p.text, 0.41), 0.85)
                cloud([(x, y) for x, y in pts if abs(y - line) < 8.5], p.accent, 1.0)
                if self.animate:
                    box(23, line, 94, 1.5, p.accent, 0.75)
            else:
                for i in range(12):
                    angle = math.tau * (i / 12.0 - phase)
                    box(
                        68 + 18 * math.cos(angle),
                        97 + 18 * math.sin(angle),
                        4,
                        4,
                        mix(p.surface_raised, p.accent, (i + 1) / 12.0),
                        2,
                    )
            text(139, 61, self.label, p.text, 15, 214)
            text(w - 68, 61, str(self.percent) + "%", p.accent, 17)
            count = self.state.get("count", 0)
            sub = f"{count:,} 顶点" if count else "独立后台处理"
            if "hair" in self.state:
                sub += f"   发骨 {self.state['hair']}   裙骨 {self.state['skirt']}"
            if self.state.get("poses"):
                sub += f"   {self.state['poses']} 姿势"
            text(139, 88, sub, p.text_muted, 12, 270)
            stages = [("读取", 0.08), ("绑定", 0.51), ("检查", 0.74), ("交付", 1.0)]
            for i, (title, end) in enumerate(stages):
                x = 140 + 68 * i
                active = (not i or fraction >= stages[i - 1][1]) and fraction < end
                col = p.accent if active else p.text if fraction >= end else p.text_muted
                box(
                    x,
                    111,
                    57,
                    3,
                    p.accent if fraction >= end else mix(p.divider, p.accent, 0.42) if active else p.divider,
                    1,
                )
                text(x + 3, 133, ("✓ " if fraction >= end else "") + title, col, 12)
            bar(165)
            text(18, 183, "本机处理   ·   可继续操作视图", p.text_muted, 11)
        finally:
            gpu.state.blend_set(old)

    def __exit__(self, *args):
        if self.closed:
            return
        self.closed = True
        if self.handle in dialog.handles:
            dialog.handles.remove(self.handle)
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
        if self.live:
            self.wm.progress_end()
            try:
                self.workspace.status_text_set(None)
            except ReferenceError:
                pass
            if self.ctx.area:
                self.ctx.area.tag_redraw()
