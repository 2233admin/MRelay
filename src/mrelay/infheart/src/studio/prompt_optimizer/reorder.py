"""Drag-to-reorder for the prompt optimizer's group chips and item cards.

Each reorderable row or grid uses its own payload type, and an optional scope
(such as a category id) keeps a drop inside the list it came from. A drop
lands before or after the target depending on which half the pointer is in.
"""

from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.themes import get_theme

PRESET_GROUP_ORDER = "IHO_PROMPT_GROUP_ORDER"
POINT_CATEGORY_ORDER = "IHO_PROMPT_CATEGORY_ORDER"
PRESET_ORDER = "IHO_PROMPT_PRESET_ORDER"
POINT_ORDER = "IHO_PROMPT_POINT_ORDER"

_SEPARATOR = "\n"
_ACCEPT_FLAGS = imgui.DragDropFlags.ACCEPT_BEFORE_DELIVERY | imgui.DragDropFlags.ACCEPT_NO_DRAW_DEFAULT_RECT


@dataclass(frozen=True)
class ReorderDrop:
    source: str
    target: str
    after: bool


def encode_key(scope: str, key: str) -> bytes:
    return f"{scope}{_SEPARATOR}{key}".encode()


def decode_key(data: bytes) -> tuple[str, str]:
    scope, _separator, key = data.decode(errors="replace").partition(_SEPARATOR)
    return scope, key


def drop_after(pointer: float, low: float, high: float) -> bool:
    """Whether a drop at ``pointer`` lands after the target spanning ``low``..``high``."""
    return pointer >= (low + high) * 0.5


def reorder_source(payload_type: str, key: str, label: str, scope: str = "") -> bool:
    """Make the last item draggable for reordering; return whether it is being dragged."""
    if not imgui.begin_drag_drop_source():
        return False
    imgui.set_drag_drop_payload(payload_type, encode_key(scope, key), imgui.Cond.ALWAYS)
    imgui.text(label)
    imgui.end_drag_drop_source()
    return True


def reorder_target(
    payload_type: str, key: str, scope: str = "", *, vertical: bool = False,
    rect: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> ReorderDrop | None:
    """Accept a same-scope reorder drop on the last item and mark where it would land."""
    pmin, pmax = rect if rect is not None else (imgui.get_item_rect_min(), imgui.get_item_rect_max())
    if not imgui.begin_drag_drop_target():
        return None
    drop: ReorderDrop | None = None
    try:
        payload = imgui.accept_drag_drop_payload(payload_type, _ACCEPT_FLAGS)
        if payload is None:
            return None
        source_scope, source = decode_key(payload.data())
        if source_scope != scope or source == key:
            return None
        pointer = imgui.get_mouse_pos()
        axis = 1 if vertical else 0
        after = drop_after(pointer[axis], pmin[axis], pmax[axis])
        _draw_marker(pmin, pmax, after, vertical)
        if payload.is_delivery():
            drop = ReorderDrop(source, key, after)
    finally:
        imgui.end_drag_drop_target()
    return drop


def draw_grip(draw_list: imgui.DrawList, center: tuple[float, float], radius: float, color: int) -> None:
    """Six dots marking a card that can be dragged to a new place."""
    dot = radius * 0.13
    for column in (-0.28, 0.28):
        for row in (-0.42, 0.0, 0.42):
            draw_list.add_circle_filled((center[0] + radius * column, center[1] + radius * row), dot, color)


def _draw_marker(pmin: tuple[float, float], pmax: tuple[float, float], after: bool, vertical: bool) -> None:
    """A bar along the target edge the dragged entry will land beside."""
    thickness = 3.0 * GLOBAL_SCALE
    color = imgui.get_color_u32(get_theme().palette.accent)
    draw_list = imgui.get_window_draw_list()
    if vertical:
        y = pmax[1] - thickness if after else pmin[1]
        draw_list.add_rect_filled((pmin[0], y), (pmax[0], y + thickness), color, thickness * 0.5)
    else:
        x = pmax[0] - thickness if after else pmin[0]
        draw_list.add_rect_filled((x, pmin[1]), (x + thickness, pmax[1]), color, thickness * 0.5)
