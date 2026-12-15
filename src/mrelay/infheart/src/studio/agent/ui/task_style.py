"""The one look of a task, in the chat and in the viewport: the chat panel's own colors (``chat_visuals``), with
its accent as the only color (progress and the primary button). The chat's task line and result card
(``task_line.py``, ``settlement_card.py``) and the viewport's start card, corner ring and finish window
(``component/ceremony_overlay.py``, ``component/quest_tracker.py``) draw their rings, bars, tiles and buttons here.
"""
from __future__ import annotations

import math

from slimgui import imgui

from ...gui import progress_front as progress_front_module
from ...gui.app.themes import get_theme
from .chat_palette import chat_visuals

Color = tuple[float, float, float, float]


def colors() -> dict[str, Color]:
    """surface (cards), raised (plain buttons, empty tiles), edge, text, muted, faint, accent, chip / chip_edge
    (the primary button)."""
    visuals = chat_visuals(get_theme())
    text = tuple(visuals["text"])
    muted = tuple(visuals["muted"])
    return {
        "surface": (*visuals["bubble"][:3], 1.),
        "raised": (*visuals["button"][:3], 1.),
        "raised_hover": (*visuals["button_hover"][:3], 1.),
        "edge": (*visuals["border"][:3], 1.),
        "text": (*text[:3], 1.),
        "muted": (*muted[:3], 1.),
        "faint": (*muted[:3], .55),
        "accent": (*visuals["accent"][:3], 1.),
        "chip": (*visuals["badge_fill"][:3], 1.),
        "chip_hover": (*visuals["badge_hover_fill"][:3], 1.),
        "chip_edge": (*visuals["badge_border"][:3], 1.),
    }


def col(color, alpha: float = 1.) -> int:
    return imgui.get_color_u32((color[0], color[1], color[2], (color[3] if len(color) > 3 else 1.) * alpha))


def text_width(font, size: float, text: str) -> float:
    imgui.push_font(font, size)
    try:
        return imgui.calc_text_size(text)[0]
    finally:
        imgui.pop_font()


def fit(font, size: float, text: str, room: float) -> str:
    if text_width(font, size, text) <= room:
        return text
    while len(text) > 1 and text_width(font, size, text + "…") > room:
        text = text[:-1]
    return text + "…"


def ring(dl, center: tuple[float, float], radius: float, fraction: float, unit: float, *, alpha: float = 1.,
         spin: float | None = None) -> None:
    """A thin progress ring: a faint track and the accent arc from the top. ``spin`` (seconds) turns a short arc
    while nothing is measured yet."""
    palette = colors()
    thickness = max(1.5, 2.6 * unit)
    dl.add_circle(center, radius, col(palette["edge"], alpha), 32, thickness)
    start = -math.pi * .5
    if fraction <= 0. and spin is not None:
        start += spin * math.tau * .6
        sweep = math.tau * .22
    else:
        sweep = math.tau * max(0., min(1., fraction))
    if sweep > 0.:
        dl.path_arc_to(center, radius, start, start + sweep, 32)
        dl.path_stroke(col(palette["accent"], alpha), 0, thickness)


def bar(dl, lo: tuple[float, float], hi: tuple[float, float], fraction: float, *, done: bool = False,
        alpha: float = 1.) -> None:
    """A thin progress bar; a finished one turns grey and full."""
    palette = colors()
    radius = (hi[1] - lo[1]) * .5
    dl.add_rect_filled(lo, hi, col(palette["edge"], alpha), radius)
    share = 1. if done else max(0., min(1., fraction))
    if share > 0.:
        right = lo[0] + max(hi[1] - lo[1], (hi[0] - lo[0]) * share)
        dl.add_rect_filled(lo, (right, hi[1]), col(palette["muted" if done else "accent"], alpha), radius)


def dashed_rect(dl, lo: tuple[float, float], hi: tuple[float, float], color: int, unit: float,
                thickness: float = 1.5) -> None:
    """An empty slot's dashed outline (straight edges, dashes about 5 px)."""
    dash, gap = 5 * unit, 4 * unit
    width = max(1., thickness * unit)
    for a, b in (((lo[0], lo[1]), (hi[0], lo[1])), ((hi[0], lo[1]), (hi[0], hi[1])),
                 ((hi[0], hi[1]), (lo[0], hi[1])), ((lo[0], hi[1]), (lo[0], lo[1]))):
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length <= 0:
            continue
        dx, dy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        at = 0.
        while at < length:
            end = min(length, at + dash)
            dl.add_line((a[0] + dx * at, a[1] + dy * at), (a[0] + dx * end, a[1] + dy * end), color, width)
            at = end + gap


def tile(dl, lo: tuple[float, float], hi: tuple[float, float], unit: float, *, texture: int = 0, letter: str = "",
         font=None, hovered: bool = False, alpha: float = 1.) -> None:
    """A result's picture, or its first letter on a plain tile while there is no picture."""
    palette = colors()
    rounding = 9 * unit
    dl.add_rect_filled(lo, hi, col(palette["raised"], alpha), rounding)
    if texture:
        dl.add_image_rounded(texture, lo, hi, (0., 1.), (1., 0.), col((1., 1., 1.), alpha), rounding)
    elif letter and font is not None:
        size = (hi[1] - lo[1]) * .42
        width = text_width(font, size, letter)
        dl.add_text(font, size, ((lo[0] + hi[0] - width) * .5, (lo[1] + hi[1] - size) * .5),
                    col(palette["muted"], alpha), letter)
    if hovered:
        dl.add_rect(lo, hi, col(palette["text"], .8 * alpha), rounding, thickness=max(1., 1.5 * unit))


def avatars(dl, names: list[str], right: float, cy: float, radius: float, font, unit: float) -> float:
    """Overlapping grey initials ending at ``right`` (the heroes on a task); returns where they start."""
    palette = colors()
    step = radius * 1.45
    x = right - radius - step * (len(names) - 1)
    left = x - radius
    for name in names:
        dl.add_circle_filled((x, cy), radius + 1.5 * unit, col(palette["surface"]))
        dl.add_circle_filled((x, cy), radius, col(palette["raised_hover"]))
        letter = (name or "?")[:1].upper()
        size = radius * 1.05
        width = text_width(font, size, letter)
        dl.add_text(font, size, (x - width * .5, cy - size * .55), col(palette["text"]), letter)
        x += step
    return left


def phase_tones() -> tuple[Color, Color, Color]:
    """The three phase blocks (分析 · 建模生成 · 收尾): the accent lighter, itself, then darker toward the card."""
    palette = colors()
    accent, surface = palette["accent"], palette["surface"]
    light = tuple(accent[index] + (1. - accent[index]) * .2 for index in range(3))
    dark = tuple(accent[index] * .5 + surface[index] * .5 for index in range(3))
    return (*light, 1.), accent, (*dark, 1.)


def mix(a, b, share: float) -> Color:
    return tuple(a[index] + (b[index] - a[index]) * share for index in range(3)) + (1.,)


SPARKS = progress_front_module.SPARKS


def progress_front(dl, x: float, top: float, bottom: float, now: float, unit: float, *, reduced: bool = False,
                   sparks: int = SPARKS, alpha: float = 1.) -> None:
    """The front of a running fill (T10) in the chat's accent (``gui/progress_front``)."""
    progress_front_module.draw_progress_front(dl, x, top, bottom, now, unit, colors()["accent"], reduced=reduced,
                                              sparks=sparks, alpha=alpha)


def progress_fill(dl, lo: tuple[float, float], hi: tuple[float, float], rounding: float, fraction: float | None,
                  sweep: float, unit: float, now: float, *, reduced: bool = False) -> float | None:
    """T10's fill inside a plate in the chat's colors (``gui/progress_front``); the front's x while it is inside."""
    palette = colors()
    return progress_front_module.draw_progress_fill(dl, lo, hi, rounding, fraction, sweep, unit, now,
                                                    palette["surface"], phase_tones()[1], reduced=reduced)


def save_icon(dl, center: tuple[float, float], size: float, color: int, unit: float) -> None:
    """⤓: an arrow down onto a line (存成视频)."""
    cx, cy = center
    half = size * .5
    width = max(1., 1.8 * unit)
    dl.add_line((cx, cy - half), (cx, cy + half * .35), color, width)
    dl.add_line((cx - half * .5, cy - half * .1), (cx, cy + half * .4), color, width)
    dl.add_line((cx + half * .5, cy - half * .1), (cx, cy + half * .4), color, width)
    dl.add_line((cx - half * .8, cy + half * .85), (cx + half * .8, cy + half * .85), color, width)


def play_icon(dl, center: tuple[float, float], size: float, color: int) -> None:
    half = size * .5
    dl.add_triangle_filled((center[0] - half * .7, center[1] - half), (center[0] - half * .7, center[1] + half),
                           (center[0] + half * .9, center[1]), color)


def button_width(label: str, font, size: float, unit: float, *, icon: bool = False) -> float:
    return text_width(font, size, label) + 28 * unit + (size * .9 if icon else 0.)


def button(ident: str, label: str, pos: tuple[float, float], size: tuple[float, float], font, font_size: float,
           unit: float, *, primary: bool = False, enabled: bool = True, icon: bool = False,
           alpha: float = 1.) -> bool:
    """A flat chat-style button: the primary one wears the accent chip, the others a plain fill."""
    palette = colors()
    imgui.set_cursor_screen_pos(pos)
    imgui.begin_disabled(not enabled)
    try:
        clicked = imgui.invisible_button(ident, (max(1., size[0]), max(1., size[1])))
        hovered = imgui.is_item_hovered() and enabled
    finally:
        imgui.end_disabled()
    if hovered:
        imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
    dl = imgui.get_window_draw_list()
    lo, hi = pos, (pos[0] + size[0], pos[1] + size[1])
    rounding = 9 * unit
    if primary:
        dl.add_rect_filled(lo, hi, col(palette["chip_hover" if hovered else "chip"], alpha), rounding)
        dl.add_rect(lo, hi, col(palette["chip_edge"], alpha), rounding, thickness=max(1., unit))
    else:
        dl.add_rect_filled(lo, hi, col(palette["raised_hover" if hovered else "raised"], alpha), rounding)
    ink = col(palette["text"] if enabled else palette["muted"], alpha)
    width = text_width(font, font_size, label) + (font_size * .9 if icon else 0.)
    x = (lo[0] + hi[0] - width) * .5
    if icon:
        play_icon(dl, (x + font_size * .3, (lo[1] + hi[1]) * .5), font_size * .55, ink)
        x += font_size * .9
    dl.add_text(font, font_size, (x, (lo[1] + hi[1] - font_size) * .5), ink, label)
    return clicked and enabled


__all__ = ["avatars", "bar", "button", "button_width", "col", "colors", "dashed_rect", "fit", "play_icon", "ring",
           "text_width", "tile"]
