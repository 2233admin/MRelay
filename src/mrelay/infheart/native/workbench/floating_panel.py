# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/studio/gui/components/floating_panel.py, MRelay, 2026-12-14. Native Blender adapter uses layout primitives.
from __future__ import annotations
from dataclasses import dataclass

Point = tuple[float, float]
Bounds = tuple[float, float, float, float]
PANEL_WIDTH = 420.0
# Narrowest a panel gets to stay beside the rail; below it the panel moves instead.
PANEL_MIN_WIDTH = 340.0
# Collapsed in place, a panel is its title bar with a status.
COLLAPSED_HEIGHT = 52.0
# The expanded title bar.
HEADER_HEIGHT = 54.0
# A dragged panel snaps to a dock whose edge is this close.
SNAP_DISTANCE = 24.0
# Moving the pointer this far on the title bar starts a drag rather than a click.
_DRAG_START = 3.0


@dataclass
class FloatingPanelState:
    """Per-panel title-bar state the owner keeps between frames: where it was pressed and whether that is a drag."""

    drag_press: Point | None = None
    dragging: bool = False


@dataclass
class FloatingHeaderResult:
    """``action`` names what was clicked ("close", "collapse", "expand", "menu", "reset_place" or a button key).

    While the title bar is dragged, ``drag_delta`` is the pointer's travel
    since the press; ``drag_released`` marks the frame the drag ends.
    """

    action: str = ""
    key: str = ""
    lead_hovered: bool = False
    dragging: bool = False
    drag_released: bool = False
    drag_delta: Point = (0.0, 0.0)


def header_height(collapsed: bool, *, unit: float = 1.0) -> float:
    return (COLLAPSED_HEIGHT if collapsed else HEADER_HEIGHT) * unit


def panel_clamp(position: Point, size: tuple[float, float], safe: Bounds, *, margin: float) -> Point:
    """``position`` moved just enough to keep the whole panel ``margin`` inside the canvas."""
    x_min, y_min, x_max, y_max = safe
    width, height = size
    x = min(max(position[0], x_min + margin), max(x_min + margin, x_max - margin - width))
    y = min(max(position[1], y_min + margin), max(y_min + margin, y_max - margin - height))
    return x, y
