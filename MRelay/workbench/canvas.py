# SPDX-License-Identifier: GPL-3.0-only
"""Region-local Blender drawing. No windows, event loops or idle animations."""

from functools import lru_cache
from math import cos, pi, sin
import blf
import gpu
from gpu_extras.presets import draw_texture_2d
from .. import palette as p
from ..interaction.overlay import _rect, _shape
from .line_break import wrap_lines


# Adapted from Tripo InfHeartOS src/studio/component/agent_editor_marks.py
# MRelay: reuse the region-space outline for short-radius controls and cache
# the triangulated points. GPU objects stay local to the drawing context.
def _rounded(x, y, width, height, radius, segments=4):
    """Counter-clockwise outline in Blender region pixels."""
    radius = max(0.0, min(radius, width * 0.5, height * 0.5))
    corners = (
        (x + width - radius, y + radius, -pi * 0.5),
        (x + width - radius, y + height - radius, 0.0),
        (x + radius, y + height - radius, pi * 0.5),
        (x + radius, y + radius, pi),
    )
    points = []
    for cx, cy, start in corners:
        for index in range(segments + 1):
            angle = start + pi * 0.5 * index / segments
            points.append((cx + cos(angle) * radius, cy + sin(angle) * radius))
    return points


@lru_cache(maxsize=384)
def _surface(x, y, width, height, radius):
    points = _rounded(x, y, width, height, radius, min(5, max(2, radius)))
    return tuple(
        point for i in range(2, len(points)) for point in (points[0], points[i - 1], points[i])
    )


@lru_cache(maxsize=1024)
def _fit(value, pixels, font_size):
    blf.size(0, font_size)
    if blf.dimensions(0, value)[0] <= pixels:
        return value
    low, high = 0, len(value)
    while low < high:
        mid = (low + high + 1) // 2
        if blf.dimensions(0, value[:mid] + "…")[0] <= pixels:
            low = mid
        else:
            high = mid - 1
    return value[:low] + "…"


@lru_cache(maxsize=256)
def _wrap(value, pixels, font_size):
    blf.size(0, font_size)
    return tuple(
        line
        for part in value.splitlines()
        for line in (wrap_lines(part, pixels, lambda s: blf.dimensions(0, s)[0]) or ("",))
    )


def clear():
    _surface.cache_clear()
    _fit.cache_clear()
    _wrap.cache_clear()


class Canvas:
    def __init__(self, state, frame):
        self.state = state
        self.frame = frame
        self.shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    def rect(self, a, b, w, h):
        f = self.frame
        return (
            round(f.left + a * f.scale),
            round(f.top - (b + h) * f.scale),
            max(1, round(w * f.scale)),
            max(1, round(h * f.scale)),
        )

    def hit(self, a, b, w, h, key):
        self.state.hits.append((*self.rect(a, b, w, h), key))

    def box(self, a, b, w, d, color, r=0, key=None):
        if w <= 0 or d <= 0:
            return
        rect = self.rect(a, b, w, d)
        if key:
            self.state.hits.append((*rect, key))
        radius = round(r * self.frame.scale)
        if radius >= 2 and min(rect[2:]) >= 6:
            _shape(self.shader, "TRIS", _surface(*rect, radius), color)
        else:
            _rect(self.shader, *rect, color)

    def measure(self, value, n=14):
        blf.size(0, max(8, round(n * self.frame.scale)))
        return blf.dimensions(0, value)[0] / self.frame.scale

    def text(self, a, b, s, n=14, color=p.TEXT, width=375, center=False):
        if width < 4 or not s:
            return
        f = self.frame
        pixels = round(width * f.scale)
        font_size = max(8, round(n * f.scale))
        blf.size(0, font_size)
        value = _fit(str(s).replace("\n", " ")[:512], pixels, font_size)
        offset = blf.dimensions(0, value)[0] / 2 if center else 0
        blf.color(0, *color)
        blf.position(0, round(f.left + a * f.scale - offset), round(f.top - b * f.scale), 0)
        blf.draw(0, value)

    def lines(self, a, b, s, count=3, width=360):
        wrapped = _wrap(
            str(s)[:640], round(width * self.frame.scale), max(8, round(14 * self.frame.scale))
        )
        for index, line in enumerate(wrapped[:count]):
            self.text(a, b + index * 21, line, 14, p.TEXT, width)

    def btn(self, a, b, w, label, key, on=False, strong=False, d=30):
        hover = self.state.hover == key
        bg = (p.TEXT if not hover else p.MUTED) if strong else p.HOVER if (hover or on) else p.RAISED
        self.box(a, b, w, d, bg, 4, key)
        if on and not strong:
            self.box(a + 4, b + d - 2, w - 8, 2, p.ACCENT)
        self.text(a + w / 2, b + d / 2 + 4.5, label, 13, p.INK if strong else p.TEXT, w - 7, True)

    def texture(self, a, b, w, h, texture_obj):
        x, y, tw, th = self.rect(a, b, w, h)
        draw_texture_2d(texture_obj, (x, y), tw, th)
        gpu.state.blend_set("ALPHA")

    def symbol(self, a, b, kind, color):
        f = self.frame
        segments = []
        for stroke in STROKES[kind]:
            points = [
                (round(f.left + (a + x) * f.scale), round(f.top - (b + y) * f.scale)) for x, y in stroke
            ]
            for i in range(1, len(points)):
                segments.extend((points[i - 1], points[i]))
        _shape(self.shader, "LINES", segments, color)


# Straight-line glyphs on an 18 px grid. The rail remains legible without icon fonts.
STROKES = {
    "plan": [[(1, 2), (17, 2), (17, 16), (1, 16), (1, 2)], [(5, 6), (13, 6)], [(5, 10), (10, 10)]],
    "chat": [
        [(1, 2), (17, 2), (17, 13), (8, 13), (4, 17), (4, 13), (1, 13), (1, 2)],
        [(5, 7), (13, 7)],
    ],
    "image": [
        [(1, 2), (17, 2), (17, 16), (1, 16), (1, 2)],
        [(1, 14), (7, 8), (11, 12), (14, 9), (17, 12)],
        [(12, 5), (14, 5)],
    ],
    "model": [
        [(1, 5), (9, 1), (17, 5), (17, 13), (9, 17), (1, 13), (1, 5), (9, 9), (17, 5)],
        [(9, 9), (9, 17)],
    ],
    "camera": [[(1, 4), (12, 4), (12, 14), (1, 14), (1, 4)], [(12, 8), (17, 5), (17, 13), (12, 10)]],
    "timer": [
        [(5, 2), (13, 2), (17, 6), (17, 12), (13, 16), (5, 16), (1, 12), (1, 6), (5, 2)],
        [(9, 4), (9, 9), (13, 11)],
    ],
    "tools": [
        [(1, 2), (7, 2), (7, 8), (1, 8), (1, 2)],
        [(11, 2), (17, 2), (17, 8), (11, 8), (11, 2)],
        [(1, 11), (7, 11), (7, 17), (1, 17), (1, 11)],
        [(11, 11), (17, 11), (17, 17), (11, 17), (11, 11)],
    ],
    "skills": [[(5, 3), (1, 9), (5, 15)], [(13, 3), (17, 9), (13, 15)], [(11, 1), (7, 17)]],
    "align": [
        [(1, 2), (1, 16)],
        [(5, 3), (15, 3), (15, 7), (5, 7), (5, 3)],
        [(5, 11), (11, 11), (11, 15), (5, 15), (5, 11)],
    ],
    "layers": [
        [(1, 6), (9, 2), (17, 6), (9, 10), (1, 6)],
        [(1, 10), (9, 14), (17, 10)],
        [(1, 14), (9, 18), (17, 14)],
    ],
    "grid": [[(1, 1), (17, 1), (17, 17), (1, 17), (1, 1)], [(9, 1), (9, 17)], [(1, 9), (17, 9)]],
    "settings": [[(1, 5), (17, 5)], [(6, 2), (6, 8)], [(1, 13), (17, 13)], [(12, 10), (12, 16)]],
    "stage": [
        [(1, 7), (1, 2), (6, 2)],
        [(12, 2), (17, 2), (17, 7)],
        [(1, 11), (1, 16), (6, 16)],
        [(12, 16), (17, 16), (17, 11)],
        [(5, 9), (13, 9)],
        [(9, 5), (9, 13)],
    ],
}
