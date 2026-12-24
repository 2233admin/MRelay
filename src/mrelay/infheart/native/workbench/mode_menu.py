# SPDX-License-Identifier: GPL-3.0-only
# Adapted from Tripo InfHeartOS src/studio/gui/components/mode_menu.py
# MRelay 2026-12-14: Preserve row models, group metrics and popup placement. Blender draws the controls.
from __future__ import annotations

from dataclasses import dataclass

Vec2 = tuple[float, float]
Rect = tuple[Vec2, Vec2]

# Proportions of the control height inside the popup: its padding, a row's icon and insets,
# the divider's band and the gap between the popup and its trigger.
_PAD = 0.2
_ROW_INSET = 0.25
_ROW_ICON = 0.5
_DIVIDER = 0.3
_OFFSET = 0.15
# A row's switch is the floating panels' 32 x 18 switch at this fraction of the control height.
_SWITCH_UNIT = 1 / 42
# The popup is at least this many control heights wide, so short labels still read as a menu.
_MIN_WIDTH = 5.5
# Segments that step a value ("less", "more" around a count) report every click, not only a change.
_STEPS = frozenset({"less", "more"})
# A segment's side padding and height, as fractions of the control height.
_SEGMENT_PAD = 0.22
_SEGMENT_HEIGHT = 0.68
# A group's panel: its inset from the popup's rows and its rows' height, as fractions of the control height.
_GROUP_INSET = 0.12
_GROUP_ROW = 0.86
# A submenu opens after the pointer rests this long on its row (seconds); resting as long on another row closes it.
_SUBMENU_DELAY = 0.2
# The gap between a submenu and its menu, and a submenu row's "›": its half height and the room it takes at the
# row's right, as fractions of the control height.
_SUBMENU_GAP = 0.06
_CHEVRON = 0.11
_CHEVRON_SPACE = 0.34


@dataclass(frozen=True)
class ModeMenuItem:
    """A popup row. Without ``switch`` it is a choice, checked while ``selected``; an empty key is a divider."""

    key: str
    label: str = ""
    icon: str = ""
    tip: str = ""
    selected: bool = False
    switch: bool | None = None
    enabled: bool = True
    # A row of segments: (value, label) pairs, the one chosen marked by ``segment``.
    segments: tuple[tuple[str, str], ...] = ()
    segment: str = ""
    # Rows of one group (the demo's speed and hero count under Demo) sit together on a slightly lighter, rounded
    # panel without a stroke, under the switch they belong to.
    group: str = ""
    # Segment values drawn dimmed while not chosen (the hero count's number while Auto is on: kept, not used).
    dimmed: tuple[str, ...] = ()
    # Choices that open beside the menu (the creation method); ``value`` names the one in use before the "›".
    submenu: tuple[ModeMenuItem, ...] = ()
    value: str = ""


@dataclass(frozen=True)
class ModeMenuSpec:
    """The trigger's icon, hover card and look, and the rows its popup offers."""

    icon: str
    items: tuple[ModeMenuItem, ...]
    tip: str = ""
    accent: bool = False
    enabled: bool = True


def menu_size(items: tuple[ModeMenuItem, ...], label_widths: tuple[float, ...], height: float) -> Vec2:
    """Width and height of the popup for these rows, ``label_widths`` measured per row."""
    rows = [item for item in items if item.key]
    dividers = len(items) - len(rows)
    grouped = sum(1 for item in rows if item.group)
    groups = len(_group_runs(items))
    switch = 32 * height * _SWITCH_UNIT
    content = max((width for width in label_widths), default=0.0)
    width = max(
        _MIN_WIDTH * height,
        (2 * _ROW_INSET + _ROW_ICON + _ROW_INSET + 0.4) * height
        + content
        + switch
        + 2 * _PAD * height
        + 2 * _GROUP_INSET * height * (groups > 0),
    )
    tall = (
        (len(rows) - grouped) * height
        + grouped * float(round(_GROUP_ROW * height))
        + groups * 2 * _GROUP_INSET * height
        + dividers * _DIVIDER * height
        + 2 * _PAD * height
    )
    return width, tall


def _group_runs(items: tuple[ModeMenuItem, ...]) -> list[tuple[int, int]]:
    """The (first, last) indexes of each run of rows that share a group."""
    runs: list[tuple[int, int]] = []
    for index, item in enumerate(items):
        if not item.group:
            continue
        if runs and runs[-1][1] == index - 1 and items[index - 1].group == item.group:
            runs[-1] = (runs[-1][0], index)
        else:
            runs.append((index, index))
    return runs


def menu_position(anchor: Rect, size: Vec2, height: float, viewport: Rect) -> Vec2:
    """Above the trigger, aligned to its left edge; below it when the space above is short."""
    (left, top), (_right, bottom) = anchor
    (view_left, view_top), (view_right, view_bottom) = viewport
    x = max(view_left, min(left, view_right - size[0]))
    above = top - _OFFSET * height - size[1]
    if above >= view_top:
        return x, above
    return x, min(bottom + _OFFSET * height, max(view_top, view_bottom - size[1]))


def studio_modes(st, speeds, locked: bool) -> ModeMenuSpec:
    segments = tuple((key, "逐步" if key == "STEP" else key + "×") for key in speeds)
    return ModeMenuSpec(
        "",
        (
            ModeMenuItem("team", "组队", switch=st.team, enabled=not locked),
            ModeMenuItem("demo", "演示", switch=st.demo, enabled=not locked),
            ModeMenuItem(
                "rate", "演示速度", segments=segments, segment=st.speed, group="demo", enabled=st.demo
            ),
        ),
        accent=st.team or st.demo,
    )


def draw_modes(spec, box, text, btn, palette, *, x=None, anchor=None, width=None):
    bg, border, fg, dim = palette
    height = 40
    preferred, tall = menu_size(spec.items, (72, 72, 218), height)
    if anchor is None:
        width = max(354, preferred)
        x, y = menu_position(((28, 359), (242, 389)), (width, tall), height, ((16, 92), (403, 514)))
    else:
        x, width = x + 1, width - 2
        y = anchor - _OFFSET * height - tall
    box(x - 1, y - 1, width + 2, tall + 2, border, 6, "mode-bg")
    box(x, y, width, tall, bg, 5)
    y += _PAD * height
    for item in spec.items:
        if item.segments:
            y += _GROUP_INSET * height
            text(x + 12, y + 20, item.label, 14, fg if item.enabled else dim, 67)
            slot = (width - 96) / len(item.segments)
            for idx, (value, label) in enumerate(item.segments):
                left = x + 86 + slot * idx
                if item.enabled:
                    btn(left, y, slot - 2, label, "rate:" + value, value == item.segment)
                else:
                    text(left + slot / 2, y + 20, label, 13, dim, slot - 3, True)
            continue
        text(x + 12, y + 24, item.label, 14, fg if item.enabled else dim)
        if item.enabled:
            btn(x + width - 100, y + 5, 88, "开启" if item.switch else "关闭", item.key, item.switch)
        else:
            text(x + width - 100, y + 24, "已锁定", 13, dim, 88)
        y += height
