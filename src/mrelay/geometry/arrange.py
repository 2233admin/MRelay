# Ported from InfHeartOS src/align_object/to_align.py, src/align_object/to_distribution.py, src/align_object/measure.py, src/align_object/pack_by_view.py, src/align_object/view_axis.py, src/align_object/align_object_by_view.py, src/align_object/center_align_by_view.py, src/align_object/distribute_by_view.py, src/align_object/to_matrix_get.py, src/utils/asset_match_size.py, src/align_object/arrangement_motion.py
# SPDX-License-Identifier: GPL-3.0-only
"""Align, distribute, pack and match the size of measured boxes. Pure Python.

Every function takes world bounds per unit and returns the translation (or scale) each unit
needs, so the operator only applies them. Axes are indices 0, 1, 2 or names "X", "Y", "Z".
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

Vec = tuple[float, float, float]
AXIS_NAMES = ("X", "Y", "Z")
METHODS = ("MIN", "CENTER", "MAX")
ALIGN_MODES = ("ALIGN", "DISTRIBUTION", "ORIGINAL", "ACTIVE", "CURSOR")
DISTRIBUTION_MODES = ("FIXED", "ADJUSTMENT")
VIEW_ALIGN_MODES = (
    "Align_Left_Up",
    "Align_Up",
    "Align_Right_Up",
    "Align_Left",
    "Align_Center",
    "Align_Right",
    "Align_Left_Down",
    "Align_Down",
    "Align_Right_Down",
)
VIEW_ALIGN_LABELS = {
    "Align_Left_Up": "左上",
    "Align_Up": "上",
    "Align_Right_Up": "右上",
    "Align_Left": "左",
    "Align_Center": "居中",
    "Align_Right": "右",
    "Align_Left_Down": "左下",
    "Align_Down": "下",
    "Align_Right_Down": "右下",
}
PACK_MODES = ("ROW", "COLUMN", "GRID")
CROSS_AXIS_ALIGN = ("TOP_LEFT", "NONE", "MIN", "CENTER", "MAX")
MATCH_SIZE_AXES = ("LENGTH", "WIDTH", "OVERALL")
_MIN_EXTENT = 1e-6


@dataclass(frozen=True)
class Measure:
    """A unit's world box."""

    key: str
    min: Vec
    max: Vec

    @property
    def center(self) -> Vec:
        return tuple((self.min[a] + self.max[a]) / 2 for a in range(3))

    @property
    def dimensions(self) -> Vec:
        return tuple(self.max[a] - self.min[a] for a in range(3))

    def at(self, method: str) -> Vec:
        return (self.min, self.center, self.max)[METHODS.index(method)]


def total(measures: Sequence[Measure]) -> Measure:
    """The box around every measure."""
    return Measure(
        "",
        tuple(min(m.min[a] for m in measures) for a in range(3)),
        tuple(max(m.max[a] for m in measures) for a in range(3)),
    )


def _zero() -> list[float]:
    return [0.0, 0.0, 0.0]


def align_moves(measures: Sequence[Measure], methods: Sequence[str], axes: set[str]) -> dict[str, Vec]:
    """ALIGN: each unit's chosen point (min, centre or max per axis) onto the selection's same point.

    Unselected axes do not move.
    """
    if not measures:
        return {}
    whole = total(measures)
    target = tuple(whole.at(methods[a])[a] for a in range(3))
    moves = {}
    for m in measures:
        source = tuple(m.at(methods[a])[a] for a in range(3))
        moves[m.key] = tuple(target[a] - source[a] if AXIS_NAMES[a] in axes else 0.0 for a in range(3))
    return moves


def fixed_offset(measures: Sequence[Measure]) -> Vec:
    """The even gap that spreads the units across the selection's whole extent."""
    whole = total(measures)
    sums = [sum(m.dimensions[a] for m in measures) for a in range(3)]
    return tuple((whole.dimensions[a] - sums[a]) / (len(measures) - 1) for a in range(3))


def distribute_moves(
    measures: Sequence[Measure],
    *,
    sort_axis: int,
    axes: set[str],
    mode: str = "FIXED",
    spacing: float = 1.0,
    active: str | None = None,
) -> dict[str, Vec]:
    """DISTRIBUTION: even spacing along the selected axes, ordered by the centres on ``sort_axis``.

    FIXED puts the first unit at the extent's start and the last at its end, with even gaps between.
    Units too big for the extent get a negative gap, and one smaller than that overlap can push others
    past the extent, as in the original tool. ADJUSTMENT keeps the active unit and puts
    ``spacing`` between neighbours on both sides of it.
    """
    if len(measures) < 2:
        return {m.key: (0.0, 0.0, 0.0) for m in measures}
    items = sorted(measures, key=lambda m: m.center[sort_axis])
    moves: dict[str, Vec] = {}

    def move(item: Measure, new_min: Sequence[float]) -> Vec:
        return tuple(new_min[a] - item.min[a] if AXIS_NAMES[a] in axes else 0.0 for a in range(3))

    if mode == "FIXED":
        gap = fixed_offset(measures)
        offset = list(total(measures).min)
        for item in items:
            moves[item.key] = move(item, offset)
            offset = [offset[a] + gap[a] + item.dimensions[a] for a in range(3)]
        return moves
    if mode != "ADJUSTMENT":
        raise ValueError("distribution mode must be FIXED or ADJUSTMENT")
    keys = [m.key for m in items]
    index = keys.index(active) if active in keys else 0
    anchor = items[index]
    moves[anchor.key] = (0.0, 0.0, 0.0)
    edge = list(anchor.max)
    for item in items[index + 1 :]:
        new_min = [edge[a] + spacing for a in range(3)]
        moves[item.key] = move(item, new_min)
        edge = [new_min[a] + item.dimensions[a] for a in range(3)]
    edge = list(anchor.min)
    for item in reversed(items[:index]):
        new_min = [edge[a] - spacing - item.dimensions[a] for a in range(3)]
        moves[item.key] = move(item, new_min)
        edge = new_min
    return moves


def mix_transform(
    own: tuple[Vec, Vec, Vec],
    target: tuple[Vec, Vec, Vec],
    *,
    location: set[str] | None,
    rotation: set[str] | None,
    scale: set[str] | None,
) -> tuple[Vec, Vec, Vec]:
    """ORIGINAL / ACTIVE / CURSOR: take the target's location, Euler rotation and scale on the chosen axes.

    ``own`` and ``target`` are (location, euler XYZ, scale); None leaves that channel as it is.
    """

    def mix(a: Vec, b: Vec, chosen: set[str] | None) -> Vec:
        if chosen is None:
            return a
        return tuple(b[i] if AXIS_NAMES[i] in chosen else a[i] for i in range(3))

    return mix(own[0], target[0], location), mix(own[1], target[1], rotation), mix(own[2], target[2], scale)


# ---------------------------------------------------------------------------
# Screen-relative axes (view_axis.py) and the by-view presets
# ---------------------------------------------------------------------------

_V = 0.7071067690849304
ORTHOGONAL_VIEWS = (
    ((_V, _V, 0.0, 0.0), (("X", "-X"), ("Z", "-Z"))),
    ((0.0, 0.0, _V, _V), (("-X", "X"), ("Z", "-Z"))),
    ((0.5, 0.5, -0.5, -0.5), (("-Y", "Y"), ("Z", "-Z"))),
    ((0.5, 0.5, 0.5, 0.5), (("Y", "-Y"), ("Z", "-Z"))),
    ((1.0, 0.0, 0.0, 0.0), (("X", "-X"), ("Y", "-Y"))),
    ((0.0, 1.0, 0.0, 0.0), (("X", "-X"), ("-Y", "Y"))),
)


def orthogonal_view(quaternion: Sequence[float], tolerance: float = 1e-5):
    """The screen axes of one of the six axis views, or None for any other view."""
    for key, value in ORTHOGONAL_VIEWS:
        if all(abs(a - b) <= tolerance for a, b in zip(key, quaternion, strict=True)):
            return value
    return None


def _angle(a: tuple[float, float], b: tuple[float, float]) -> float:
    la, lb = math.hypot(*a), math.hypot(*b)
    cos = max(-1.0, min(1.0, (a[0] * b[0] + a[1] * b[1]) / (la * lb)))
    return math.degrees(math.acos(cos))


def screen_axes(projected: dict[tuple[str, bool], tuple[float, float]]):
    """Which world axis points right and which points up on screen.

    ``projected`` maps (axis, positive) to the screen offset of a step along that world axis.
    Returns ((right, left), (up, down)) as signed axis names, e.g. (("X", "-X"), ("Z", "-Z")).
    """
    data = {"x": {"angle": 360.0, "distance": 99999.0}, "y": {"angle": 360.0, "distance": 99999.0}}
    for axis in AXIS_NAMES:
        negative = "-" + axis
        for positive in (True, False):
            vector = projected.get((axis, positive))
            if vector is None or vector == (0.0, 0.0):
                continue
            for screen_axis, screen_v in (("x", (9999.0, 0.0)), ("y", (0.0, 9999.0))):
                angle = _angle(screen_v, vector)
                distance = math.hypot(screen_v[0] - vector[0], screen_v[1] - vector[1])
                best = data[screen_axis]
                if best["angle"] > angle and best["distance"] > distance:
                    best.update(
                        distance=distance,
                        angle=angle,
                        axis=(axis, negative) if positive else (negative, axis),
                    )
    return data["x"].get("axis", ("X", "-X")), data["y"].get("axis", ("Z", "-Z"))


def align_by_view_args(
    mode: str, x_axes: tuple[str, str], y_axes: tuple[str, str]
) -> tuple[list[str], set[str]]:
    """The ALIGN methods per world axis and the axes moved for one of the nine view presets."""
    (x, x_), (y, y_) = x_axes, y_axes
    axis_items = {
        "Align_Left_Up": {x_, y},
        "Align_Up": {y},
        "Align_Right_Up": {x, y},
        "Align_Left": {x_},
        "Align_Right": {x},
        "Align_Left_Down": {x_, y_},
        "Align_Down": {y_},
        "Align_Right_Down": {x, y_},
        "Align_Center": {"X", "Y", "Z"},
    }
    methods = ["CENTER", "CENTER", "CENTER"]
    for name in axis_items[mode]:
        value = "MIN" if len(name) >= 2 else "MAX"
        if mode == "Align_Center":
            value = "CENTER"
        methods[AXIS_NAMES.index(name[-1])] = value
    return methods, {name[-1] for name in axis_items[mode]}


def center_by_view_axes(x_axes: tuple[str, str], y_axes: tuple[str, str], horizontal: bool) -> set[str]:
    """Horizontal centring runs along the screen's x axis, vertical along its y axis."""
    return {(x_axes[0] if horizontal else y_axes[0])[-1]}


def distribute_by_view_axis(x_axes: tuple[str, str], y_axes: tuple[str, str], horizontal: bool) -> int:
    """The world axis a by-view distribution sorts and spaces along."""
    axis = (y_axes if horizontal else x_axes)[0][-1]
    return AXIS_NAMES.index(axis)


# ---------------------------------------------------------------------------
# Pack by view (pack_by_view.py): no gaps along a screen axis or in a grid
# ---------------------------------------------------------------------------


def _with(measure: Measure, delta: Sequence[float]) -> Measure:
    return Measure(
        measure.key,
        tuple(measure.min[a] + delta[a] for a in range(3)),
        tuple(measure.max[a] + delta[a] for a in range(3)),
    )


def pack_moves(
    measures: Sequence[Measure],
    *,
    mode: str,
    x_axis: str,
    y_axis: str,
    cross_align: str = "TOP_LEFT",
    active: str | None = None,
) -> dict[str, Vec]:
    """Pack the units edge to edge along the screen's right (``x_axis``) and up (``y_axis``) world axes.

    ``x_axis`` and ``y_axis`` are signed names ("X", "-Z", ...) as ``screen_axes`` returns them. Depth
    (the third axis) is centred on the active unit.
    """
    if mode not in PACK_MODES:
        raise ValueError(f"unknown pack mode {mode}")
    if cross_align not in CROSS_AXIS_ALIGN:
        raise ValueError(f"unknown cross-axis alignment {cross_align}")
    hx, vy = AXIS_NAMES.index(x_axis[-1]), AXIS_NAMES.index(y_axis[-1])
    pos_h, pos_v = not x_axis.startswith("-"), not y_axis.startswith("-")
    depth = ({0, 1, 2} - {hx, vy}).pop()
    whole = total(measures)
    current = {m.key: m for m in measures}
    deltas = {m.key: _zero() for m in measures}

    def shift(key: str, axis: int, amount: float) -> None:
        if amount:
            deltas[key][axis] += amount
            delta = [0.0, 0.0, 0.0]
            delta[axis] = amount
            current[key] = _with(current[key], delta)

    def align_cross(items: list[Measure], axis: int, top_left_use_max: bool) -> None:
        if cross_align == "NONE":
            return
        if cross_align == "TOP_LEFT":
            for item in items:
                m = current[item.key]
                if top_left_use_max:
                    shift(item.key, axis, whole.max[axis] - m.max[axis])
                else:
                    shift(item.key, axis, whole.min[axis] - m.min[axis])
            return
        target = whole.at(cross_align)[axis]
        for item in items:
            shift(item.key, axis, target - current[item.key].at(cross_align)[axis])

    def pack_along(items: list[Measure], axis: int, *, positive: bool, start: float) -> None:
        cursor = start
        for item in items:
            m = current[item.key]
            if positive:
                shift(item.key, axis, cursor - m.min[axis])
                cursor += m.dimensions[axis]
            else:
                shift(item.key, axis, cursor - m.max[axis])
                cursor -= m.dimensions[axis]

    items = list(measures)
    if mode == "ROW":
        ordered = sorted(items, key=lambda m: m.center[hx], reverse=not pos_h)
        align_cross(ordered, vy, top_left_use_max=pos_v)
        pack_along(ordered, hx, positive=pos_h, start=whole.min[hx] if pos_h else whole.max[hx])
    elif mode == "COLUMN":
        ordered = sorted(items, key=lambda m: m.center[vy], reverse=pos_v)
        align_cross(ordered, hx, top_left_use_max=not pos_h)
        pack_along(ordered, vy, positive=not pos_v, start=whole.max[vy] if pos_v else whole.min[vy])
    else:
        columns = max(1, math.ceil(math.sqrt(len(items))))
        h_start = whole.min[hx] if pos_h else whole.max[hx]
        row_top = whole.max[vy] if pos_v else whole.min[vy]
        for row_start in range(0, len(items), columns):
            row = items[row_start : row_start + columns]
            cursor = h_start
            for item in row:
                m = current[item.key]
                if pos_h:
                    shift(item.key, hx, cursor - m.min[hx])
                    cursor += m.dimensions[hx]
                else:
                    shift(item.key, hx, cursor - m.max[hx])
                    cursor -= m.dimensions[hx]
                m = current[item.key]
                if pos_v:
                    shift(item.key, vy, row_top - m.max[vy])
                else:
                    shift(item.key, vy, row_top - m.min[vy])
            height = max(item.dimensions[vy] for item in row)
            row_top = row_top - height if pos_v else row_top + height
    keys = [m.key for m in measures]
    anchor = current[active if active in keys else keys[0]].center[depth]
    for key in keys:
        shift(key, depth, anchor - current[key].center[depth])
    return {key: tuple(value) for key, value in deltas.items()}


# ---------------------------------------------------------------------------
# Match size (utils/asset_match_size.py)
# ---------------------------------------------------------------------------


def bounds_of(points: Sequence[Sequence[float]]) -> tuple[Vec, Vec] | None:
    """World axis-aligned bounds of the points, or None when there are none."""
    if not points:
        return None
    xs = tuple(float(point[0]) for point in points)
    ys = tuple(float(point[1]) for point in points)
    zs = tuple(float(point[2]) for point in points)
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def measured_extent(minimum: Vec, maximum: Vec, axis: str) -> float:
    """Length is the X extent, width the Y extent, overall the longest side."""
    size = (maximum[0] - minimum[0], maximum[1] - minimum[1], maximum[2] - minimum[2])
    if axis == "LENGTH":
        return size[0]
    if axis == "WIDTH":
        return size[1]
    if axis == "OVERALL":
        return max(size)
    raise ValueError(f"unknown match-size axis: {axis}")


def match_factor(reference: float, target: float) -> float | None:
    """Uniform scale that brings ``target`` to ``reference``; None when unmeasurable."""
    if not (isfinite(reference) and isfinite(target)) or reference < _MIN_EXTENT or target < _MIN_EXTENT:
        return None
    return reference / target


def floor_pivot(minimum: Vec, maximum: Vec) -> Vec:
    """Bottom center of the bounds, so a scaled asset keeps standing where it was."""
    return ((minimum[0] + maximum[0]) * 0.5, (minimum[1] + maximum[1]) * 0.5, minimum[2])


# ---------------------------------------------------------------------------
# Arrangement motion (arrangement_motion.py)
# ---------------------------------------------------------------------------

DURATION = 0.32


def ease(t: float) -> float:
    """Ease-out cubic: a quick start and a soft landing."""
    t = min(max(t, 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


def lerp(a: Vec, b: Vec, factor: float) -> Vec:
    return tuple(a[i] + (b[i] - a[i]) * factor for i in range(3))
