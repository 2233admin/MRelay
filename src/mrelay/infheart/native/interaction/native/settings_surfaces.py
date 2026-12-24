# SPDX-License-Identifier: GPL-3.0-only
# InfHeartOS/src/studio/gui/settings_surfaces.py
from __future__ import annotations
from slimgui import imgui
from .paint import draw_smooth_rect
def draw_settings_selection_rim(
    dl: imgui.DrawList, lo: Point, hi: Point, *, radius: float,
    inset: float = 2.0, thickness: float = 1.0, inner_radius: float | None = None,
) -> None:
    """Paint the settings selection's inset highlight over an opaque plate."""
    if hi[0] - lo[0] <= inset * 2 or hi[1] - lo[1] <= inset * 2:
        return
    draw_smooth_rect(
        dl, (lo[0] + inset, lo[1] + inset), (hi[0] - inset, hi[1] - inset),
        imgui.get_color_u32((1.0, 1.0, 1.0, 0.2)),
        max(0.0, radius - inset) if inner_radius is None else inner_radius,
        thickness, target="controls",
    )


