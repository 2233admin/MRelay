"""Color tags: swatch rows for filtering and assigning, card dots, the filter toggle and the color editor.

A color tag is a bare swatch with no name. The prompt library shares one list of them between
presets and optimization points: a row of swatches under the category chips filters the gallery,
the same row in an item's editor assigns colors, and cards show their colors as small dots.

The renderers draw and report interactions; the caller owns the tags, the selection and what a
click means. Sizes follow the current frame height and font, so rows scale with the surrounding
controls.
"""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from enum import Enum

from slimgui import imgui

from ..app.scale import GLOBAL_SCALE
from ..app.style_scopes import popup_surface
from ..app.themes import Theme, get_theme
from ..app.themes.scheme import Color, state
from ..controls import Button, IconButton, IconButtonStyle, TextButtonStyle, icon_button_style, text_button_style
from ..material_symbols import material_icon
from ..paint import Vec2, draw_centered_icon
from ..tooltip import request_item_tooltip
from ....i18n import _T

Rgb = tuple[float, float, float]
SwatchRect = tuple[str, Vec2, Vec2]

# Proportions of the swatch cell (the frame height): the color disc at rest, hovered and selected.
_DISC = .3
_DISC_HOVERED = .34
_DISC_SELECTED = .38
# ImGuiItemFlags_Disabled; slimgui does not expose the item flag enum.
_ITEM_DISABLED = 1 << 10
# Quick picks offered by the color editor, roughly the hue circle plus a neutral.
SWATCH_PRESETS: tuple[Rgb, ...] = (
    (0.91, 0.30, 0.24), (0.96, 0.55, 0.19), (0.96, 0.80, 0.22), (0.40, 0.75, 0.35),
    (0.20, 0.70, 0.68), (0.26, 0.55, 0.92), (0.56, 0.40, 0.88), (0.90, 0.42, 0.66),
    (0.55, 0.42, 0.33), (0.60, 0.62, 0.66),
)


@dataclass(frozen=True)
class ColorSwatch:
    id: str
    rgb: Rgb


@dataclass(frozen=True)
class SwatchRowResult:
    """What the user did on a swatch row this frame; empty ids mean nothing happened."""

    clicked: str = ""
    context: str = ""
    add: bool = False
    # (color id, rect min, rect max) of every swatch drawn, for drop targets.
    rects: tuple[SwatchRect, ...] = ()


class ColorEditorAction(Enum):
    NONE = "none"
    CONFIRM = "confirm"
    DELETE = "delete"


@dataclass
class ColorEditorState:
    """The open color editor: ``tag_id`` empty adds a color, otherwise edits that one."""

    rgb: Rgb
    tag_id: str = ""


@dataclass(frozen=True)
class _Visuals:
    theme: Theme
    toggle: IconButtonStyle
    toggle_open: IconButtonStyle
    confirm: TextButtonStyle
    normal: TextButtonStyle
    danger: TextButtonStyle


_VISUALS: _Visuals | None = None


def _visuals() -> _Visuals:
    global _VISUALS
    theme = get_theme()
    if _VISUALS is not None and _VISUALS.theme is theme:
        return _VISUALS
    palette = theme.palette
    rounding = theme.radius.control_inner
    fill = state(palette.surface_hovered, disabled=palette.surface)
    chosen = theme.controls.buttons.selected
    primary = theme.controls.buttons.primary
    regular = theme.controls.buttons.default
    _VISUALS = _Visuals(
        theme,
        icon_button_style(fill, state(palette.text, disabled=palette.text_disabled), rounding=rounding),
        icon_button_style(chosen.fill, chosen.label, rounding=rounding),
        text_button_style(primary.fill, primary.label, rounding=rounding),
        text_button_style(regular.fill, regular.label, rounding=rounding),
        text_button_style(regular.fill, state(palette.danger, disabled=palette.text_disabled), rounding=rounding),
    )
    return _VISUALS


def swatch_cell_size() -> float:
    """Side of one swatch cell: the current frame height."""
    return imgui.get_frame_height()


def _with_alpha(color: Color | Rgb, alpha: float) -> Color:
    return (color[0], color[1], color[2], alpha)


def _draw_disc(dl: imgui.DrawList, center: Vec2, radius: float, rgb: Rgb, outline: Color, alpha: float) -> None:
    dl.add_circle_filled(center, radius, imgui.get_color_u32(_with_alpha(rgb, alpha)))
    # A faint rim keeps pale colors visible on light surfaces and dark ones on dark surfaces.
    dl.add_circle(center, radius, imgui.get_color_u32(_with_alpha(outline, .35 * alpha)), 0, max(1.0, GLOBAL_SCALE))


def _check_color(rgb: Rgb) -> Color:
    """Dark or light check mark, whichever reads on ``rgb``."""
    luma = .299 * rgb[0] + .587 * rgb[1] + .114 * rgb[2]
    return (0.08, 0.08, 0.08, 1.0) if luma > .6 else (1.0, 1.0, 1.0, 1.0)


def _draw_check(dl: imgui.DrawList, center: Vec2, radius: float, color: Color) -> None:
    r = radius * .5
    points = ((center[0] - r, center[1]), (center[0] - r * .3, center[1] + r * .7),
              (center[0] + r, center[1] - r * .6))
    thickness = max(1.5, 2.0 * GLOBAL_SCALE)
    tint = imgui.get_color_u32(color)
    dl.add_line(points[0], points[1], tint, thickness)
    dl.add_line(points[1], points[2], tint, thickness)


def draw_color_swatch(ident: str, rgb: Rgb, *, selected: bool = False, size: float = 0.0) -> tuple[bool, bool]:
    """One swatch cell at the cursor; return (clicked, right-clicked).

    A swatch is a single disc: it grows a little on hover (also while something is dragged
    over it), and a selected one is larger and carries a check mark.
    """
    side = size or swatch_cell_size()
    clicked = imgui.invisible_button(ident, (side, side))
    context = imgui.is_item_clicked(imgui.MouseButton.RIGHT)
    lo = imgui.get_item_rect_min()
    center = (lo[0] + side * .5, lo[1] + side * .5)
    palette = get_theme().palette
    enabled = not imgui.get_item_flags() & _ITEM_DISABLED
    alpha = imgui.get_style().alpha * (1.0 if enabled else .45)
    dl = imgui.get_window_draw_list()
    hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
    scale = _DISC_SELECTED if selected else _DISC_HOVERED if hovered else _DISC
    radius = side * scale
    _draw_disc(dl, center, radius, rgb, palette.text, alpha)
    if selected:
        check = _check_color(rgb)
        _draw_check(dl, center, radius, (check[0], check[1], check[2], alpha))
    return clicked, context


def _draw_add_cell(ident: str, side: float) -> bool:
    clicked = imgui.invisible_button(ident, (side, side))
    lo = imgui.get_item_rect_min()
    center = (lo[0] + side * .5, lo[1] + side * .5)
    palette = get_theme().palette
    alpha = imgui.get_style().alpha
    tint = palette.text if imgui.is_item_hovered() else palette.text_muted
    dl = imgui.get_window_draw_list()
    dl.add_circle(center, side * _DISC, imgui.get_color_u32(_with_alpha(tint, alpha)), 0, 1.5 * GLOBAL_SCALE)
    icon = side * _DISC * 1.4
    draw_centered_icon(dl, (center[0] - icon * .5, center[1] - icon * .5), (center[0] + icon * .5, center[1] + icon * .5),
                       material_icon("add"), (icon, icon), _with_alpha(tint, alpha))
    return clicked


def draw_swatch_row(ident: str, swatches: Sequence[ColorSwatch], selected: Collection[str], *,
                    width: float = 0.0, add: bool = False, add_enabled: bool = True,
                    add_tooltip: str = "") -> SwatchRowResult:
    """Swatches (and an add cell when ``add``) from the cursor, wrapping at ``width``.

    ``selected`` swatches carry a check mark. Left click reports ``clicked``, right click
    ``context``; the caller decides whether that picks a filter, an assignment or opens
    the editor.
    """
    side = swatch_cell_size()
    gap = 2.0 * GLOBAL_SCALE
    limit = width or imgui.get_content_region_avail()[0]
    used = 0.0
    clicked = context = ""
    added = False
    rects: list[SwatchRect] = []
    for swatch in swatches:
        if used and used + gap + side <= limit:
            imgui.same_line(0.0, gap)
            used += gap
        else:
            used = 0.0
        hit, right = draw_color_swatch(f"{ident}_{swatch.id}", swatch.rgb, selected=swatch.id in selected,
                                       size=side)
        used += side
        rects.append((swatch.id, imgui.get_item_rect_min(), imgui.get_item_rect_max()))
        if hit:
            clicked = swatch.id
        if right:
            context = swatch.id
    if add:
        if used and used + gap + side <= limit:
            imgui.same_line(0.0, gap)
        imgui.begin_disabled(not add_enabled)
        added = _draw_add_cell(f"{ident}_add", side)
        imgui.end_disabled()
        if add_tooltip and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(add_tooltip)
    return SwatchRowResult(clicked=clicked, context=context, add=added and add_enabled, rects=tuple(rects))


@dataclass(frozen=True)
class ColorFilterRowResult:
    """``toggled``: the swatch clicked to pick or drop as the filter; ``context``: a swatch to edit."""

    toggled: str = ""
    context: str = ""
    add: bool = False
    clear: bool = False
    rects: tuple[SwatchRect, ...] = ()


def draw_color_filter_row(ident: str, swatches: Sequence[ColorSwatch], selected: Collection[str], *,
                          width: float = 0.0, can_add: bool = True) -> ColorFilterRowResult:
    """The color filter row: swatches to filter by, an add cell, and Clear while a filter applies.

    Without colors it shows a hint next to the add cell instead.
    """
    limit = width or imgui.get_content_region_avail()[0]
    visuals = _visuals()
    clear_label = _T("Clear")
    clear_w = imgui.calc_text_size(clear_label)[0] + imgui.get_style().frame_padding[0] * 2.0
    gap = imgui.get_style().item_spacing[0]
    reserve = clear_w + gap if selected else 0.0
    row = draw_swatch_row(ident, swatches, selected, width=max(swatch_cell_size(), limit - reserve), add=True,
                          add_enabled=can_add, add_tooltip=_T("Add a color") if can_add else "")
    if not swatches:
        imgui.same_line(0.0, gap)
        imgui.align_text_to_frame_padding()
        palette = visuals.theme.palette
        imgui.push_style_color(imgui.Col.TEXT, palette.text_muted)
        imgui.text(_T("Add colors, then drag items onto them"))
        imgui.pop_style_color()
    clear = False
    if selected:
        imgui.same_line(0.0, gap)
        clear = Button(visuals.normal, f"{ident}_clear").size(clear_w, imgui.get_frame_height()).render(clear_label)
    return ColorFilterRowResult(toggled=row.clicked, context=row.context, add=row.add, clear=clear,
                                rects=row.rects)


def swatch_row_width(count: int, add: bool = False) -> float:
    """Width a single-line row of ``count`` swatches (plus the add cell) takes."""
    cells = count + int(add)
    return cells * swatch_cell_size() + max(0, cells - 1) * 2.0 * GLOBAL_SCALE


def draw_color_dots(dl: imgui.DrawList, origin: Vec2, colors: Sequence[Rgb], *, radius: float = 0.0,
                    right_aligned: bool = False) -> float:
    """Small discs in a row starting at ``origin`` (its vertical center); return the width drawn.

    With ``right_aligned`` the row ends at ``origin`` instead of starting there.
    """
    if not colors:
        return 0.0
    r = radius or 4.0 * GLOBAL_SCALE
    gap = r * .75
    total = len(colors) * r * 2.0 + (len(colors) - 1) * gap
    x = origin[0] - total if right_aligned else origin[0]
    outline = get_theme().palette.text
    alpha = imgui.get_style().alpha
    for rgb in colors:
        _draw_disc(dl, (x + r, origin[1]), r, rgb, outline, alpha)
        x += r * 2.0 + gap
    return total


def draw_color_filter_toggle(ident: str, *, size: float = 0.0, expanded: bool = False) -> bool:
    """The palette button that shows or hides the color filter row; return whether it was clicked.

    ``expanded`` uses the selected look. The filter only applies while the row is shown.
    """
    visuals = _visuals()
    side = size or swatch_cell_size()
    return IconButton(visuals.toggle_open if expanded else visuals.toggle, ident).size(side, side).icon_size(
        side * .58).render(material_icon("color_filter"))


def draw_color_editor(popup_id: str, editor: ColorEditorState, *, can_delete: bool = True) -> ColorEditorAction:
    """The add/change color popup opened with ``imgui.open_popup(popup_id)``.

    Edits ``editor.rgb`` in place and closes itself on confirm or delete; the caller applies
    the returned action.
    """
    scope = popup_surface()
    action = ColorEditorAction.NONE
    try:
        if not imgui.begin_popup(popup_id):
            return action
        try:
            visuals = _visuals()
            side = swatch_cell_size()
            picker_w = 200.0 * GLOBAL_SCALE
            imgui.set_next_item_width(picker_w)
            flags = (imgui.ColorEditFlags.NO_ALPHA | imgui.ColorEditFlags.NO_SIDE_PREVIEW
                     | imgui.ColorEditFlags.NO_OPTIONS | imgui.ColorEditFlags.NO_LABEL)
            changed, rgb = imgui.color_picker3(f"##{popup_id}_picker", editor.rgb, flags)
            if changed:
                editor.rgb = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
            per_row = max(1, int((picker_w + 2.0 * GLOBAL_SCALE) // (side * .8 + 2.0 * GLOBAL_SCALE)))
            for index, preset in enumerate(SWATCH_PRESETS):
                if index % per_row:
                    imgui.same_line(0.0, 2.0 * GLOBAL_SCALE)
                if draw_color_swatch(f"##{popup_id}_preset_{index}", preset, size=side * .8)[0]:
                    editor.rgb = preset
            imgui.spacing()
            gap = imgui.get_style().item_spacing[0]
            height = imgui.get_frame_height()
            editing = bool(editor.tag_id)
            count = 2 if editing and can_delete else 1
            button_w = max(1.0, (picker_w - gap * (count - 1)) / count)
            if Button(visuals.confirm, f"##{popup_id}_confirm").size(button_w, height).render(
                _T("Save") if editing else _T("Add Color")
            ):
                action = ColorEditorAction.CONFIRM
                imgui.close_current_popup()
            if count == 2:
                imgui.same_line(0.0, gap)
                if Button(visuals.danger, f"##{popup_id}_delete").size(button_w, height).render(_T("Delete")):
                    action = ColorEditorAction.DELETE
                    imgui.close_current_popup()
        finally:
            imgui.end_popup()
    finally:
        scope.pop()
    return action


__all__ = [
    "SWATCH_PRESETS",
    "ColorEditorAction",
    "ColorEditorState",
    "ColorFilterRowResult",
    "ColorSwatch",
    "SwatchRowResult",
    "draw_color_dots",
    "draw_color_editor",
    "draw_color_filter_row",
    "draw_color_filter_toggle",
    "draw_color_swatch",
    "draw_swatch_row",
    "swatch_cell_size",
    "swatch_row_width",
]
