# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/studio/gui/window_bounds.py and src/studio/gui/os_header_layout.py
# MRelay 2026-12-14: geometry helpers for a single Blender region, square controls.
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ViewportSafeRect:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def height(self) -> float:
        return max(0.0, self.y_max - self.y_min)


@dataclass(frozen=True)
class WorkbenchPanelBudget:
    """Resolved logical widths; preferred widths are never overwritten by this."""

    left_width: float
    right_width: float
    sidebar_width: float
    scene_width: float
    compact: bool = False
    recovery_width: float = 0.0
    yielded: bool = False


def workbench_panel_budget(
    available_width: float,
    *,
    screen_scale: float = 1.0,
    left_width: float = 540.0,
    right_width: float = 540.0,
    left_min: float = 400.0,
    right_min: float = 300.0,
    sidebar_width: float = 120.0,
    compact_open: bool = False,
) -> WorkbenchPanelBudget:
    """Budget both edges together before any window draws.

    Preserve at least 280 physical pixels for scene interaction where possible.
    When two readable panels do not fit, show one and retain a recovery handle.
    A smaller host reduces only geometry; it never changes font scale or saves
    the constrained widths as the user's preferred sizes.
    """
    available = max(0.0, float(available_width))
    scale = max(0.1, float(screen_scale))
    left = max(0.0, float(left_width))
    right = max(0.0, float(right_width))
    left_floor = min(left, max(0.0, left_min))
    right_floor = min(right, max(0.0, right_min))
    sidebar = max(0.0, sidebar_width) if right > 0.0 else 0.0
    scene = min(available * 0.5, max(280.0 / scale, available * 0.24))
    if available >= left_floor + right_floor + sidebar + scene:
        shortage = max(0.0, left + right + sidebar + scene - available)
        flexible = left - left_floor + right - right_floor
        if shortage and flexible:
            fraction = min(1.0, shortage / flexible)
            left -= (left - left_floor) * fraction
            right -= (right - right_floor) * fraction
        return WorkbenchPanelBudget(left, right, sidebar, available - left - right - sidebar)

    recovery = min(52.0, available * 0.12)
    active_floor = right_floor + sidebar if compact_open else left_floor
    # Extremely small split editors cannot contain a full business panel and
    # the normal scene minimum. Keep a bounded scene strip and scroll content.
    scene = min(scene, max(available * 0.24, available - active_floor - recovery))
    panel_budget = max(0.0, available - scene - recovery)
    if compact_open and right > 0.0:
        sidebar = min(sidebar, panel_budget * 0.4)
        right = min(right, max(0.0, panel_budget - sidebar))
        return WorkbenchPanelBudget(
            0.0, right, sidebar, available - right - sidebar - recovery, True, recovery
        )
    left = min(left, panel_budget)
    return WorkbenchPanelBudget(left, 0.0, 0.0, available - left - recovery, True, recovery)


HEADER_TITLE_SIZE = 18.75
HEADER_HEIGHT = 48.0
HEADER_ROUNDING = 0.0
HEADER_CONTROL_SIZE = 40.0
HEADER_CONTROL_PADDING = 4.0
HEADER_CONTROL_GAP = 4.0
# Space between a leading slot (the minimized image editor) and the controls, split by a vertical line.
HEADER_DIVIDER_SPAN = 13.0
# Three compact slots, their gaps, and the outside margins retain navigation.
HEADER_MIN_LANE_WIDTH = HEADER_HEIGHT * 3 + 8 * 2 + 10 * 2


def header_unit(screen_scale):
    try:
        scale = float(screen_scale)
    except (ValueError, TypeError):
        scale = 0.5
    if not isfinite(scale) or scale <= 0:
        scale = 0.5
    return max(1.0, scale / 0.5) / scale


def os_header_layout(safe, screen_scale=0.5, *, component_count=3, label_widths=(), leading=0):
    """Return non-overlapping slots in one row, including extreme narrowness.

    ``label_widths`` holds each control's measured label extent. Labels are the
    first detail to go: they appear only while the activity keeps its text.
    ``leading`` square slots sit inside the controls frame before a divider;
    ``leading_width`` is their span including the divider, kept even on overflow.
    """
    unit = header_unit(screen_scale)
    left, top, right, bottom = safe.x_min, safe.y_min, safe.x_max, safe.y_max
    width, available_h = max(0.0, right - left), max(0.0, bottom - top)
    margin = min(10 * unit, width * 0.04, available_h * 0.04)
    x, y = left + margin, top + margin
    width = max(0.0, width - margin * 2)
    height = min(HEADER_HEIGHT * unit, max(0.0, available_h - margin * 2))
    gap, side = 8 * unit, HEADER_HEIGHT * unit
    leading_w = (
        (leading * HEADER_CONTROL_SIZE + max(0, leading - 1) * HEADER_CONTROL_GAP + HEADER_DIVIDER_SPAN)
        * unit
        if leading > 0
        else 0.0
    )
    controls_w = (
        HEADER_CONTROL_PADDING * 2
        + component_count * HEADER_CONTROL_SIZE
        + (component_count - 1) * HEADER_CONTROL_GAP
    ) * unit + leading_w
    square = HEADER_CONTROL_SIZE * unit
    result = dict(
        unit=unit,
        height=height,
        title_size=HEADER_TITLE_SIZE,
        rounding=HEADER_ROUNDING * unit,
        row=(x, y, width, height),
        control_size=square,
        control_padding=HEADER_CONTROL_PADDING * unit,
        control_gap=HEADER_CONTROL_GAP * unit,
        spaces=None,
        activity=None,
        controls=None,
        overflow=False,
        space_label=False,
        activity_label=False,
        control_labels=False,
        control_widths=(square,) * component_count,
        leading_width=leading_w,
    )
    if width <= 0 or height <= 0:
        return result
    labels = tuple(max(0.0, float(value)) for value in label_widths)
    if labels and len(labels) == component_count:
        labeled_w = controls_w + sum(labels)
        free = width - labeled_w - gap * 2
        if free - min(240 * unit, max(side, free * 0.38)) >= 230 * unit:
            controls_w = labeled_w
            result["control_labels"] = True
            result["control_widths"] = tuple(square + value for value in labels)
    # First collapse labels, then replace OS actions with an overflow button.
    if width < side * 2 + controls_w + gap * 2:
        controls_w = min(side + leading_w, width)
        result["overflow"] = True
    if width < side * 3 + gap * 2 and result["overflow"]:
        result["controls"] = (x + width - controls_w, y, controls_w, height)
        return result
    free = width - controls_w - gap * 2
    space_w = min(240 * unit, max(side, free * 0.38))
    activity_w = min(440 * unit, free - space_w)
    result["spaces"] = (x, y, space_w, height)
    result["activity"] = (
        x + space_w + gap + (free - space_w - activity_w) * 0.5,
        y,
        activity_w,
        height,
    )
    result["controls"] = (x + width - controls_w, y, controls_w, height)
    result["space_label"] = space_w >= 150 * unit
    result["activity_label"] = activity_w >= 230 * unit
    return result


@dataclass(frozen=True)
class Frame:
    left: float
    top: float
    scale: float
    width: float
    height: float
    panel: float
    assets: float
    compact: bool
    scene_left: float
    scene_right: float


def resolve(
    left, right, region_height, scale, *, small=False, show_assets=True, drawer=False, drag=None
):
    """Positions in logical pixels, anchored below native viewport controls."""
    free = right - left - 20
    height = region_height - 58
    if free < 300 or height < 265:
        return None
    scale = min(scale, height / 532, free / 555)
    if scale < 0.48:
        return None
    width = free / scale
    h = height / scale
    budget = workbench_panel_budget(
        width,
        screen_scale=scale,
        left_width=420,
        left_min=420,
        right_width=340 if show_assets else 0,
        right_min=300,
        sidebar_width=56,
        compact_open=drawer,
    )
    panel = 420 if budget.left_width else 0
    assets = budget.right_width if budget.right_width >= 290 else 0
    if drawer and show_assets and budget.compact:
        assets = max(300, assets)
    if not assets and not panel:
        panel = 420
    right_edge = width - assets - (56 if assets and width - assets > 210 else 0)
    if small and panel:
        panel = 204
    offset = (
        0 if drag is None else max(0, min((drag - left - 10) / scale, max(0, right_edge - panel - 220)))
    )
    left += 10 + offset * scale
    return Frame(
        left,
        region_height - 46,
        scale,
        width - offset,
        h,
        panel,
        assets,
        budget.compact,
        panel + 8 if panel else 0,
        right_edge - offset,
    )


def top_slots(frame):
    # Coordinate conversion for the source renderer's half-scale design grid.
    start = frame.scene_left
    end = frame.width - (frame.assets or 0)
    safe = ViewportSafeRect(2 * start, 0, 2 * end, 110)
    raw = os_header_layout(safe, 0.5, label_widths=(74, 44, 74))
    return {
        key: tuple(v / 2 for v in val) if key in {"spaces", "activity", "controls"} and val else val
        for key, val in raw.items()
    }
