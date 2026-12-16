# SPDX-License-Identifier: GPL-3.0-only
# InfHeartOS/src/studio/gui/scene_surfaces.py
"""Shared framed surfaces for scene assistance, activities and the forge.

Geometry uses ImGui coordinates. ``unit`` is the caller's physical-pixel
conversion; translated labels and window ownership remain with the caller.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

from .app.themes.manager import get_theme
from .paint import (corner_arc_points, draw_centered_icon, draw_ellipsized_text, draw_smooth_rect,
                    draw_smooth_rect_fills, draw_smooth_rect_filled)
from .paint import BoxStyle, WidgetState, paint_box, stroke_layers
from .settings_surfaces import draw_settings_selection_rim
from .texture import TexturePool
from .control_glyphs import draw_control_glyph


if TYPE_CHECKING:
    from .app.themes import Theme
    from .app.themes.scheme import Color, StateColor


_THEME = None
_VISUALS = None

# Alpha bounds measured once from the packaged PNGs. Crop only scene controls;
# the original textures and every other icon consumer retain their padding.
# Values are (uv_min, uv_max, visible_width / visible_height).
_SCENE_ICON_CROPS = {
    "media/camera": ((162 / 512, 153 / 512), (357 / 512, 347 / 512), 195 / 194),
    "commands/create_reference_board": ((20 / 128, 20 / 128), (108 / 128, 108 / 128), 1.0),
    "navigation/roles": ((129 / 512, 121 / 512), (394 / 512, 403 / 512), 265 / 282),
    "prompt/light": ((161 / 512, 143 / 512), (351 / 512, 369 / 512), 190 / 226),
    "tools/align/pack_grid": ((16 / 128, 16 / 128), (112 / 128, 112 / 128), 1.0),
    "navigation/workflows": ((161 / 512, 121 / 512), (362 / 512, 402 / 512), 201 / 281),
    # The history glyph fills only 63% of its 256 canvas; this crop window keeps
    # roughly 15% padding so its optical size matches the neighbouring 84%-tight
    # material symbols instead of shrinking inside the same 24-unit box.
    "prompt_optimizer/history": ((33 / 256, 32 / 256), (222 / 256, 221 / 256), 1.0),
}


def draw_scene_icon(dl, pmin, pmax, icon, icon_size, tint):
    """Fit the visible glyph, preserving its aspect and the shared texture cache."""
    crop = _SCENE_ICON_CROPS.get(icon)
    if crop is None:
        return draw_centered_icon(dl, pmin, pmax, icon, icon_size, tint)
    width, height = pmax[0] - pmin[0], pmax[1] - pmin[1]
    if width <= 0 or height <= 0:
        return
    max_width = min(width, icon_size[0] if icon_size[0] > 0 else min(width, height) * .55)
    max_height = min(height, icon_size[1] if icon_size[1] > 0 else max_width)
    uv_min, uv_max, aspect = crop
    icon_height = min(max_height, max_width / aspect)
    icon_width = icon_height * aspect
    x, y = pmin[0] + (width - icon_width) * .5, pmin[1] + (height - icon_height) * .5
    dl.add_image(TexturePool.get_tex_id(icon), (x, y), (x + icon_width, y + icon_height),
                 uv_min, uv_max, imgui.get_color_u32(tint))


def surface_visuals(theme=None):
    """Cache palette-derived values using a strong theme identity reference."""
    global _THEME, _VISUALS
    theme = get_theme() if theme is None else theme
    if theme is not _THEME:
        palette = theme.palette
        _THEME = theme
        _VISUALS = {
            "solid_tile": theme.name == "neon",
            "outer": palette.bg_base, "border": palette.border,
            "inner": palette.surface, "body": palette.overlay_bar_bg,
            "raised": palette.surface_raised, "hovered": palette.surface_hovered,
            "text": palette.text, "muted": palette.text_muted,
            "disabled": palette.text_disabled, "accent": palette.accent,
            "activity": tuple(palette.text[i] * .8 + palette.accent[i] * .2 for i in range(3)) + (1.0,),
            "accent_soft": (*palette.accent[:3], .14),
            "success": palette.success, "warning": palette.warning, "danger": palette.danger,
            "radius": float(theme.radius.card),
            "row_box": BoxStyle(theme.radius.control_inner, theme.controls.dropdown.popup_item.fill,
                                stroke_layers(theme.controls.dropdown.popup_item.stroke)),
            "action_box": BoxStyle(theme.radius.control_inner, theme.controls.buttons.default.fill,
                                   stroke_layers(theme.controls.buttons.default.stroke)),
            "disabled_box": BoxStyle(theme.radius.control_inner, theme.controls.buttons.default.fill.disabled),
            "primary_box": BoxStyle(theme.radius.control_inner, theme.controls.buttons.primary.fill,
                                    stroke_layers(theme.controls.buttons.primary.stroke)),
            "primary_label": theme.controls.buttons.primary.label,
            "default_fill": theme.controls.buttons.default.fill,
            "selected_fill": theme.controls.buttons.selected.fill,
            "selected_label": theme.controls.buttons.selected.label,
            "selected_box": BoxStyle(theme.radius.control_inner, theme.controls.buttons.selected.fill,
                                     stroke_layers(theme.controls.buttons.selected.stroke)),
            "tile_box": BoxStyle(theme.radius.control_inner, theme.controls.buttons.secondary.fill,
                                 stroke_layers(theme.controls.buttons.secondary.stroke)),
        }
    return _VISUALS


# Called as (text, width, needed) for each ellipsized label while
# gui/truncation_guard records them for a validation; None otherwise.
TRUNCATION_OBSERVER = None

# Static labels are re-measured every frame; the fitted result depends only on
# the font, its pixel size, the text and the available width.
_LABEL_FIT_CACHE: dict[tuple[imgui.Font, float, str, float], tuple[str, bool, tuple[float, float]]] = {}
_LABEL_FIT_CACHE_MAX = 1024


def _fit_label(text: str, width: float) -> tuple[str, bool, tuple[float, float]]:
    """Ellipsize one line with the pushed font and return its drawn size."""
    shown = str(text)
    size = imgui.calc_text_size(shown)
    if size[0] <= width + 0.5:  # paint.FIT_TOLERANCE; literal so sliced copies stay self-contained.
        return shown, False, (size[0], size[1])
    observer = globals().get("TRUNCATION_OBSERVER")  # see paint._ellipsize_text_sized
    if observer is not None:
        observer(text, width, size[0])
    lo, hi = 0, len(shown)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if imgui.calc_text_size(shown[:mid] + "…")[0] <= width:
            lo = mid
        else:
            hi = mid - 1
    shown = shown[:lo] + "…"
    size = imgui.calc_text_size(shown)
    return shown, True, (size[0], size[1])


def scene_label(dl, pmin, pmax, text, *, unit=1.0, size=16, color=None, align=(0.0, .5)):
    """Text in the caller's UI units; use the same size for measuring and drawing."""
    width = max(0, pmax[0] - pmin[0])
    if width <= 0 or not text:
        return False
    font, base_size = imgui.get_font(), size * unit
    imgui.push_font(font, base_size)
    try:
        font_size = imgui.get_font_size()
        key = (font, font_size, str(text), width)
        fitted = _LABEL_FIT_CACHE.get(key)
        if fitted is None:
            fitted = _fit_label(text, width)
            if len(_LABEL_FIT_CACHE) >= _LABEL_FIT_CACHE_MAX:
                _LABEL_FIT_CACHE.clear()
            _LABEL_FIT_CACHE[key] = fitted
        elif fitted[1] and globals().get("TRUNCATION_OBSERVER") is not None:
            globals()["TRUNCATION_OBSERVER"](text, width, imgui.calc_text_size(key[2])[0])
        shown, truncated, (tw, th) = fitted
        pos = (pmin[0] + max(0.0, width - tw) * align[0], pmin[1] + (pmax[1] - pmin[1] - th) * align[1])
        dl.push_clip_rect(pmin, (pmax[0] + 1.5, pmax[1]), True)  # FIT_TOLERANCE + 1
        try:
            dl.add_text(font, font_size, pos, imgui.get_color_u32(color or surface_visuals()["text"]), shown)
        finally:
            dl.pop_clip_rect()
        return truncated
    finally:
        imgui.pop_font()


_LABEL_WIDTH_CACHE: dict[tuple, float] = {}


def scene_label_width(text: str, *, unit: float = 1.0, size: float = 16) -> float:
    """The width ``scene_label`` draws ``text`` at, cached per font and size."""
    if not text:
        return 0.0
    font = imgui.get_font()
    imgui.push_font(font, size * unit)
    try:
        key = (font, imgui.get_font_size(), str(text))
        width = _LABEL_WIDTH_CACHE.get(key)
        if width is None:
            if len(_LABEL_WIDTH_CACHE) >= _LABEL_FIT_CACHE_MAX:
                _LABEL_WIDTH_CACHE.clear()
            width = _LABEL_WIDTH_CACHE[key] = float(imgui.calc_text_size(key[2])[0])
        return width
    finally:
        imgui.pop_font()


def draw_control_tile(dl, lo, hi, *, unit=1.0, hovered=False, active=False,
                      selected=False, enabled=True, danger=False, theme=None):
    """One always-visible dark tile for header and object icon controls."""
    visuals = surface_visuals(theme)
    width, height = hi[0] - lo[0], hi[1] - lo[1]
    if min(width, height) <= 0:
        return
    radius = min(10 * unit, width * .5, height * .5)
    if visuals["solid_tile"]:
        colors = visuals["selected_fill"] if selected or active else visuals["default_fill"]
        if not enabled:
            fill = visuals["default_fill"].disabled
        elif danger and (hovered or active):
            fill = visuals["danger"]
        else:
            fill = colors.pressed if active else colors.hovered if hovered else colors.normal
        draw_smooth_rect_fills(dl, ((lo, hi, imgui.get_color_u32(fill), radius),))
        if enabled and not danger and (selected or active):
            draw_settings_selection_rim(dl, lo, hi, radius=radius, inset=2 * unit, thickness=max(1.0, unit))
        return
    highlighted = enabled and (hovered or active or selected)
    tint = visuals["danger"] if danger else visuals["accent"]
    fill = visuals["hovered"] if enabled and hovered else visuals["raised"]
    if highlighted and (danger or active or selected):
        weight = .34 if active else .22
        fill = tuple(fill[i] * (1 - weight) + tint[i] * weight for i in range(3)) + (1.0,)
    border = tint if highlighted else visuals["border"]
    edge = min(unit, width * .1, height * .1)
    draw_smooth_rect_fills(dl, (
        (lo, hi, imgui.get_color_u32(border), radius),
        ((lo[0] + edge, lo[1] + edge), (hi[0] - edge, hi[1] - edge),
         imgui.get_color_u32(fill), max(0.0, radius - edge)),
    ))


def control_tile_text_color(*, selected=False, enabled=True, hovered=False,
                            active=False, danger=False, theme=None):
    """Resolve the foreground alongside the selected tile's theme fill."""
    visuals = surface_visuals(theme)
    if not enabled:
        return visuals["disabled"]
    if visuals["solid_tile"] and (selected or active or (danger and hovered)):
        label = visuals["selected_label"]
        return label.pressed if active else label.hovered if hovered else label.normal
    return visuals["text"]


def draw_control_focus(dl, lo, hi, *, unit=1.0, color, radius=None):
    """Mark keyboard focus on the same path as the selection rim."""
    width, height = hi[0] - lo[0], hi[1] - lo[1]
    inset = 2 * unit
    if min(width, height) <= 2 * inset:
        return
    radius = min(10 * unit, width * .5, height * .5) if radius is None else radius
    draw_smooth_rect(dl, (lo[0] + inset, lo[1] + inset), (hi[0] - inset, hi[1] - inset),
                     imgui.get_color_u32(color), max(0., radius - inset), max(1., unit), target="controls")


CONTROL_LABEL_SIZE = 15.0
CONTROL_LABEL_INSET = 6.0
CONTROL_LABEL_END = 12.0


def control_label_extent(label_width: float, unit: float) -> float:
    """Extra width a measured label adds to the square icon tile."""
    return label_width + (CONTROL_LABEL_END - CONTROL_LABEL_INSET) * unit


def control_icon_button(ident: str, symbol: str = "", *, size: float = 40,
                        unit: float = 1.0, selected: bool = False,
                        enabled: bool = True, danger: bool = False, icon: str = "",
                        sound_key: str | None = None, label: str = "",
                        width: float | None = None) -> bool:
    """Draw a native icon control; ``size`` is its height and the icon's square.

    A ``label`` extends the same tile to ``width``; measure it with
    ``control_label_extent`` at ``CONTROL_LABEL_SIZE`` so text never clips.
    """
    keep_disabled_opaque = not enabled and surface_visuals()["solid_tile"]
    if keep_disabled_opaque:
        imgui.push_style_var(imgui.StyleVar.DISABLED_ALPHA, 1.0)
    imgui.begin_disabled(not enabled)
    try:
        flags = imgui.ButtonFlags.ENABLE_NAV if surface_visuals()["solid_tile"] else imgui.ButtonFlags.NONE
        extent = size if width is None or not label else max(size, width)
        clicked = imgui.invisible_button(ident, (extent, size), flags)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        square = (lo[0] + min(size, hi[0] - lo[0]), hi[1])
        hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        dl = imgui.get_window_draw_list()
        draw_control_tile(dl, lo, hi, unit=unit, hovered=hovered, active=active,
                          selected=selected, enabled=enabled, danger=danger)
        visuals = surface_visuals()
        tint = control_tile_text_color(selected=selected, enabled=enabled, hovered=hovered,
                                       active=active, danger=danger)
        if enabled and visuals["solid_tile"] and imgui.is_item_focused():
            draw_control_focus(dl, lo, hi, unit=unit, color=tint)
        if icon:
            draw_scene_icon(dl, lo, square, icon, (24 * unit, 24 * unit), tint)
        else:
            draw_control_glyph(dl, symbol, lo, square, tint,
                              icon_size=size * .72 if symbol == "runtime" else None,
                              accent_color=(tint if visuals["solid_tile"] and enabled and (selected or active)
                                            else visuals["accent"]) if symbol == "runtime" else None)
        if label and hi[0] - square[0] > 0:
            scene_label(dl, (square[0] - CONTROL_LABEL_INSET * unit, lo[1]), (hi[0] - CONTROL_LABEL_END * unit, hi[1]),
                        label, unit=unit, size=CONTROL_LABEL_SIZE, color=tint)
        if hovered and enabled:
            pass
        if clicked and enabled:
            pass
        return bool(clicked and enabled)
    finally:
        imgui.end_disabled()
        if keep_disabled_opaque:
            imgui.pop_style_var()


def scene_button_width(label: str, *, unit: float = 1.0, label_size: float = 20, icon: bool = False) -> float:
    """The width ``scene_button`` needs to show ``label`` whole: the label plus its fixed side padding."""
    return scene_label_width(label, unit=unit, size=label_size) + (36 + (38 if icon else 0)) * unit


def scene_button(ident: str, label: str = "", *, icon: str = "", symbol: str = "", glyph: str = "",
                 size: tuple[float, float] = (0, 48), unit: float = 1.0,
                 enabled: bool = True, selected: bool = False, primary: bool = False,
                 kind: str = "action", label_size: float | None = None, danger: bool = False,
                 sound_key: str | None = None) -> bool:
    """Separate primary actions from persistent selection without extra markers."""
    visuals = surface_visuals()
    width = size[0] if size[0] > 0 else max(1, imgui.get_content_region_avail()[0])
    height = size[1]
    keep_disabled_opaque = not enabled and visuals["solid_tile"]
    if keep_disabled_opaque:
        imgui.push_style_var(imgui.StyleVar.DISABLED_ALPHA, 1.0)
    imgui.begin_disabled(not enabled)
    try:
        flags = imgui.ButtonFlags.ENABLE_NAV if visuals["solid_tile"] else imgui.ButtonFlags.NONE
        clicked = imgui.invisible_button(ident, (width, height), flags)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        dl = imgui.get_window_draw_list()
        state = WidgetState(hovered=hovered and enabled, active=active and enabled)
        box_key = "tile_box" if kind in {"tile", "segment"} else "row_box" if kind == "row" else "action_box"
        box = visuals["primary_box" if primary else "selected_box" if selected else box_key]
        if keep_disabled_opaque:
            box = visuals["disabled_box"]
        paint_box(dl, lo, hi, box, state)
        if enabled and visuals["solid_tile"] and (primary or selected) and not danger:
            draw_settings_selection_rim(dl, lo, hi, radius=box.rounding,
                                        inset=2 * unit, thickness=max(1.0, unit))
        if danger and enabled and (hovered or active):
            draw_control_tile(dl, lo, hi, unit=unit, hovered=hovered, active=active, danger=True)
        tint = visuals["text"] if enabled else visuals["disabled"]
        if primary or (selected and visuals["solid_tile"]):
            label_colors = visuals["primary_label"] if primary else visuals["selected_label"]
            tint = (label_colors.disabled if not enabled else label_colors.pressed if active
                    else label_colors.hovered if hovered else label_colors.normal)
        if danger and enabled and (hovered or active) and visuals["solid_tile"]:
            tint = control_tile_text_color(enabled=True, hovered=hovered, active=active, danger=True)
        if enabled and visuals["solid_tile"] and imgui.is_item_focused():
            draw_control_focus(dl, lo, hi, unit=unit, color=tint, radius=box.rounding)
        left, right = lo[0] + 16 * unit, hi[0] - 16 * unit
        if glyph or icon:
            icon_lo = (left, lo[1]) if label else lo
            icon_hi = (left + 26 * unit, hi[1]) if label else hi
            if glyph:
                draw_control_glyph(dl, glyph, icon_lo, icon_hi, tint, icon_size=24 * unit)
            else:
                draw_scene_icon(dl, icon_lo, icon_hi, icon, (24 * unit, 24 * unit), tint)
            left += 38 * unit
        if symbol:
            cx = (hi[0] - 20 * unit) if label else (lo[0] + hi[0]) * .5
            cy = (lo[1] + hi[1]) * .5
            s, stroke = 5 * unit, 1.6 * unit
            color = imgui.get_color_u32(tint)
            if symbol in {"down", "up", "back", "forward"}:
                points = ((cx - s, cy - s * .4), (cx, cy + s * .6), (cx + s, cy - s * .4))
                if symbol == "up":
                    points = tuple((x, 2 * cy - y) for x, y in points)
                elif symbol == "back":
                    points = ((cx + s * .4, cy - s), (cx - s * .6, cy), (cx + s * .4, cy + s))
                elif symbol == "forward":
                    points = ((cx - s * .4, cy - s), (cx + s * .6, cy), (cx - s * .4, cy + s))
                dl.add_polyline(points, color, imgui.DrawFlags.NONE, thickness=stroke)
            elif symbol == "check":
                dl.add_polyline(((cx - s, cy), (cx - s * .3, cy + s * .6), (cx + s, cy - s * .7)),
                                color, imgui.DrawFlags.NONE, thickness=stroke)
            elif symbol == "more":
                for offset in (-5, 0, 5):
                    dl.add_circle_filled((cx + offset * unit, cy), 1.5 * unit, color)
            elif symbol == "stop":
                dl.add_rect_filled((cx - s * .8, cy - s * .8), (cx + s * .8, cy + s * .8), color, 1.5 * unit)
            if label:
                right -= 20 * unit
        if label:
            scene_label(dl, (left, lo[1]), (right, hi[1]), label, unit=unit,
                        size=label_size if label_size is not None else 18 if kind == "segment" else 20, color=tint,
                        align=(.5, .5) if not (icon or glyph) else (0, .5))
        if hovered and enabled:
            pass
        if clicked and enabled:
            pass
        return bool(clicked and enabled)
    finally:
        imgui.end_disabled()
        if keep_disabled_opaque:
            imgui.pop_style_var()

