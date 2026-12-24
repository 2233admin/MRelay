"""Studio Dark: the black theme by 3DDinosaur (extensions.blender.org, GPL-2.0-or-later), tight corners.

Reuses the Tripo role assignments and swaps each source color, so new controls inherit it.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace

from ..const import _rgb
from . import tripo
from .tripo import TRIPO_THEME


def _mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a[:3], b[:3])) + (1.0,)


def _source():
    """(panel, control, field, outline, text, muted, accent) of Studio Dark 2.4.0."""
    return (_rgb(26, 26, 26), _rgb(57, 57, 57), _rgb(13, 13, 13), _rgb(38, 38, 38),
            _rgb(204, 204, 204), _rgb(153, 153, 153), _rgb(46, 82, 128))


def _build():
    panel, control, field, outline, text, muted, accent = _source()
    white, black = (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 1.0)
    # Text drawn in the accent color needs more light than the fill does.
    bright = _mix(accent, text, 0.45)
    swap = {
        tripo._BG: panel, tripo._RAISED: _mix(panel, control, 0.25), tripo._SURFACE: field,
        tripo._SURFACE_HOVERED: _mix(field, control, 0.5), tripo._BUTTON: control,
        tripo._BUTTON_HOVERED: _mix(control, white, 0.1), tripo._BUTTON_PRESSED: _mix(control, black, 0.25),
        tripo._BORDER: outline, tripo._DIVIDER: outline, tripo._TEXT: text, tripo._TEXT_MUTED: muted,
        tripo._TEXT_DISABLED: _mix(muted, panel, 0.35), tripo._ICON_INACTIVE: text,
        tripo._INDIGO: accent, tripo._INDIGO_HOVERED: _mix(accent, white, 0.12), tripo._INDIGO_PRESSED: _mix(accent, black, 0.15),
        tripo._INDIGO_ACCENT: bright, tripo._INDIGO_TEXT: bright,
        tripo._YELLOW: accent, tripo._YELLOW_HOVERED: _mix(accent, white, 0.12), tripo._YELLOW_PRESSED: _mix(accent, black, 0.15),
        tripo._INVERTED: accent, tripo._INVERTED_PRESSED: _mix(accent, black, 0.15), tripo._INK: white,
        tripo._NAV_IMAGE: control, tripo._NAV_VIDEO: control, tripo._NAV_MODEL: control, tripo._NAV_CUSTOMER: control,
    }
    by_rgb = {tuple(round(c, 5) for c in old[:3]): new for old, new in swap.items()}

    def recolor(value):
        if isinstance(value, tuple) and len(value) == 4 and all(isinstance(c, float) for c in value):
            new = by_rgb.get(tuple(round(c, 5) for c in value[:3]))
            return (*new[:3], value[3]) if new else value
        if is_dataclass(value):
            return replace(value, **{f.name: recolor(getattr(value, f.name)) for f in fields(value) if f.init})
        return value

    theme = recolor(replace(TRIPO_THEME, name="blender", display_name="Studio Dark"))
    rail = theme.skins.navigation.rail_selected
    navigation = replace(theme.skins.navigation, rail_selected=replace(
        rail, fill=tripo.state(accent, _mix(accent, white, 0.12), _mix(accent, black, 0.15)), label=tripo.state(white), stroke=tripo.Stroke()))
    window = replace(theme.controls.window, stroke=tripo.Stroke(outer=outline, thickness=1.0))
    corners = {f.name: getattr(theme.radius, f.name) * 0.35 for f in fields(theme.radius)
               if isinstance(getattr(theme.radius, f.name), (int, float)) and f.name not in ("smoothing", "pill")}
    palette = replace(theme.palette, surface_hovered=_mix(field, control, 0.5))
    return replace(theme, palette=palette, radius=replace(theme.radius, **corners), skins=replace(theme.skins, navigation=navigation),
                   controls=replace(theme.controls, window=window))


BLENDER_THEME = _build()
