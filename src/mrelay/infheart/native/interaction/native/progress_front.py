# SPDX-License-Identifier: GPL-3.0-only
# InfHeartOS/src/studio/gui/progress_front.py
"""The front of a running progress fill (T10): a white vertical line that pulses and sparks flying back from it.

Shared by the activity island, the demo task bar (``components/stage_bar``) and the task cards
(``agent/ui/task_style``). Each spark's place is worked out from the clock, so nothing is kept between frames.
"""
from __future__ import annotations

import math

from slimgui import imgui

SPARKS = 18


def _mix(a, b, share: float) -> tuple[float, float, float, float]:
    return tuple(a[index] + (b[index] - a[index]) * share for index in range(3)) + (1.,)


def _col(color, alpha: float) -> int:
    return imgui.get_color_u32((color[0], color[1], color[2], alpha))


def _noise(index: int, salt: int) -> float:
    value = math.sin(index * 12.9898 + salt * 78.233) * 43758.5453
    return value - math.floor(value)


def draw_progress_front(dl, x: float, top: float, bottom: float, now: float, unit: float, accent, *,
                        reduced: bool = False, sparks: int = SPARKS, alpha: float = 1.) -> None:
    """The line at ``x`` from ``top`` to ``bottom``, glowing in ``accent``; up to 20 sparks fly back up to 70 units."""
    glow = _mix(accent, (1., 1., 1.), .3)
    pulse = 1. if reduced else .72 + .28 * (.5 + .5 * math.sin(now * math.tau / 1.2))
    middle = (top + bottom) * .5
    if not reduced:
        for index in range(max(0, min(20, sparks))):
            a, b, c = _noise(index, 1), _noise(index, 2), _noise(index, 3)
            length = 1. + c * .8
            t = ((now + c * 2.) / length) % 1.
            k = 1. - (1. - t) ** 2
            point = (x - (10. + a * 60.) * unit * k, middle + (b - .5) * 50. * unit * k)
            radius = (1. + c * 1.5) * unit * (1. - .8 * t)
            fade = (1. - t) * alpha
            dl.add_circle_filled(point, radius * 2.4, _col(glow, .22 * fade), 12)
            dl.add_circle_filled(point, radius, _col(_mix(glow, (1., 1., 1.), .35), fade), 12)
    half = 1.5 * unit
    for spread, level in ((8. * unit, .12), (4. * unit, .3)):
        dl.add_rect_filled((x - half - spread, top + unit), (x + half + spread, bottom - unit),
                           _col(glow, level * pulse * alpha), half + spread)
    dl.add_rect_filled((x - half, top + unit), (x + half, bottom - unit), _col((1., 1., 1.), pulse * alpha), half)


def draw_progress_fill(dl, lo: tuple[float, float], hi: tuple[float, float], rounding: float,
                       fraction: float | None, sweep: float, unit: float, now: float, surface, accent, *,
                       reduced: bool = False) -> float | None:
    """The fill inside a rounded plate's inside (``lo``..``hi`` at ``rounding``): its own shape cut at the front,
    so its arcs are the plate's at any progress, breathing a little and brighter toward the front; with no
    ``fraction`` a soft band moves along it at ``sweep`` (0..1). Returns the front's x while it is inside."""
    if hi[0] - lo[0] <= rounding * 2:
        return None
    base = _mix(surface, accent, .42)
    breath = 1. if reduced else .86 + .14 * (.5 + .5 * math.sin(now * math.pi / .8))
    if fraction is None:
        span = (hi[0] - lo[0]) * .3
        start = lo[0] + (hi[0] - lo[0] + span) * (sweep % 1.) - span
        left, right = max(lo[0] + rounding, start), min(hi[0] - rounding, start + span)
        if right > left:
            clear, soft = _col(base, 0.), _col(base, .8)
            middle = (left + right) * .5
            dl.add_rect_filled_multi_color((left, lo[1]), (middle, hi[1]), clear, soft, soft, clear)
            dl.add_rect_filled_multi_color((middle, lo[1]), (right, hi[1]), soft, clear, clear, soft)
        return None
    front = lo[0] + max(16. * unit, (hi[0] - lo[0]) * max(0., min(1., fraction)))
    dl.push_clip_rect(lo, (min(front, hi[0]), hi[1]), True)
    try:
        dl.add_rect_filled(lo, hi, _col(base, breath), rounding)
    finally:
        dl.pop_clip_rect()
    right = min(front, hi[0] - rounding)
    glow = min(right - lo[0] - rounding, 90. * unit)
    if glow > 0.:
        bright = _col(accent, .55 * breath)
        dl.add_rect_filled_multi_color((right - glow, lo[1]), (right, hi[1]), _col(accent, 0.), bright, bright,
                                       _col(accent, 0.))
    return front if front < hi[0] - rounding else None


__all__ = ["SPARKS", "draw_progress_fill", "draw_progress_front"]
