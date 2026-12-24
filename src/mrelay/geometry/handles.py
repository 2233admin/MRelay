# Ported from InfHeartOS src/utils/handle_layout.py, src/place_tool/stretch_box.py, src/place_tool/stretch.py, src/place_tool/draw_bbox.py, src/place_tool/custom_gizmo.py
# SPDX-License-Identifier: GPL-3.0-only
"""The transform tool's handles on screen and what a scale or stretch drag does with the pointer.

Pure geometry: region pixels (y up, as Blender's region coordinates) for the raise arrow, which
box handles show, hit tests and the per-axis factors of a drag; world tuples for the selection's
box, the stretch transform and the move overlay's ring and dashes.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass

Point = tuple[float, float]

# The raise arrow in pixels at UI scale 1: it starts this far out from the top centre, leaving the top face's
# stretch dot (6.5 px, reached within 9 px) clear; it is this long, its shaft as thick as the rotate ring's band.
ARROW_GAP = 16.0
ARROW_LENGTH = 38.0
ARROW_SHAFT = 5.0
ARROW_HEAD_WIDTH = 16.0
ARROW_HEAD_LENGTH = 13.0
# Blender's slack around a gizmo's shape when hovering.
HIT_SLACK = 3.0


def _segment_distance(point: Point, start: Point, end: Point) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = dx * dx + dy * dy
    t = (
        0.0
        if length <= 1e-12
        else max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length))
    )
    return math.hypot(point[0] - (start[0] + dx * t), point[1] - (start[1] + dy * t))


def clearance(point: Point, top: Point, ring: Sequence[Point], arrow: tuple[Point, Point] | None) -> float:
    """The distance from ``point`` to the nearest other handle: the ring's polyline, the arrow or the top centre."""
    nearest = math.hypot(point[0] - top[0], point[1] - top[1])
    for start, end in zip(ring, ring[1:]):
        nearest = min(nearest, _segment_distance(point, start, end))
    if arrow is not None:
        nearest = min(nearest, _segment_distance(point, *arrow))
    return nearest


def raise_arrow(
    top: Point, up: Point, scale: float = 1.0
) -> tuple[Point, Point, tuple[Point, ...], tuple[Point, ...]]:
    """The raise arrow's base, tip, shaft quad and head triangle in region pixels.

    ``top`` is the selection's top centre on screen and ``up`` the screen
    direction of its up axis there (any length); ``scale`` is the UI scale.
    """
    length = math.hypot(*up)
    ux, uy = (up[0] / length, up[1] / length) if length > 1e-9 else (0.0, 1.0)
    nx, ny = -uy, ux

    def at(along: float, side: float) -> Point:
        return (top[0] + (ux * along + nx * side) * scale, top[1] + (uy * along + ny * side) * scale)

    start, end = ARROW_GAP, ARROW_GAP + ARROW_LENGTH
    neck = end - ARROW_HEAD_LENGTH
    half_shaft, half_head = ARROW_SHAFT * 0.5, ARROW_HEAD_WIDTH * 0.5
    shaft = (at(start, half_shaft), at(neck, half_shaft), at(neck, -half_shaft), at(start, -half_shaft))
    head = (at(end, 0.0), at(neck, half_head), at(neck, -half_head))
    return at(start, 0.0), at(end, 0.0), shaft, head


def arrow_hit(point: Point, top: Point, up: Point, scale: float = 1.0) -> bool:
    """Whether ``point`` is on the raise arrow or within ``HIT_SLACK`` of it."""
    base, tip, _shaft, _head = raise_arrow(top, up, scale)
    dx, dy = tip[0] - base[0], tip[1] - base[1]
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return False
    along = ((point[0] - base[0]) * dx + (point[1] - base[1]) * dy) / length
    across = abs((point[0] - base[0]) * dy - (point[1] - base[1]) * dx) / length
    slack = HIT_SLACK * scale
    if along < -slack or along > length + slack:
        return False
    neck = length - ARROW_HEAD_LENGTH * scale
    if along <= neck:
        return across <= ARROW_SHAFT * 0.5 * scale + slack
    # The head narrows from its full width at the neck to a point at the tip.
    share = max(0.0, min(1.0, (length - along) / (ARROW_HEAD_LENGTH * scale)))
    return across <= ARROW_HEAD_WIDTH * 0.5 * scale * share + slack


# ---------------------------------------------------------------------------
# Stretch handles on the selection's box (shown while Alt is held)
# ---------------------------------------------------------------------------

# Handles closer than this (pixels at UI scale 1) to one already kept are dropped.
STRETCH_DEDUPE = 16.0
# On-screen size of the box (the diagonal of its projected corners) below which only corners remain, and none.
STRETCH_CORNERS_ONLY = 90.0
STRETCH_NONE = 45.0
# Hover reach in pixels at UI scale 1: corner squares and face dots by their centre, edge bars by their segment.
STRETCH_REACH = 9.0
EDGE_REACH = 6.0
EDGE_HALF = 9.0
# An axis shorter on screen than this share of the longest one holds still while dragging (it points at the view).
EDGE_ON_SHARE = 0.2
# The smallest stretch factor; Ctrl snaps to whole tenths of at least one tenth.
MIN_FACTOR = 0.01
_KIND_ORDER = {"corner": 0, "face": 1, "edge": 2}


@dataclass(frozen=True)
class StretchHandle:
    """``sides`` is -1, 0 or +1 per box axis: the box side the handle sits on; 0 for axes it does not stretch."""

    kind: str
    sides: tuple[int, int, int]

    @property
    def axes(self) -> tuple[int, ...]:
        return tuple(axis for axis in range(3) if self.sides[axis])

    def share(self, axis: int) -> float:
        """Where the handle sits along ``axis`` as a share of the box (0, ½ or 1)."""
        return 0.5 if not self.sides[axis] else (1.0 if self.sides[axis] > 0 else 0.0)


def stretch_handles() -> tuple[StretchHandle, ...]:
    """All 26 handles of a box: 8 corners, 6 faces and 12 edges, in that order."""
    corners = tuple(
        StretchHandle("corner", (sx, sy, sz)) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
    )
    faces = tuple(
        StretchHandle("face", tuple(side if axis == face else 0 for axis in range(3)))
        for face in range(3)
        for side in (-1, 1)
    )
    edges = []
    for along in range(3):
        first, second = (axis for axis in range(3) if axis != along)
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                sides = [0, 0, 0]
                sides[first], sides[second] = s1, s2
                edges.append(StretchHandle("edge", tuple(sides)))
    return corners + faces + tuple(edges)


def handle_visible(
    handle: StretchHandle,
    faces_seen: dict[tuple[int, int], bool],
    flat: Sequence[bool] = (False, False, False),
) -> bool:
    """Whether a handle lies on a face the view sees; ``faces_seen`` maps (axis, side) to that.

    A face of a flat axis (``flat``: the box has no depth along it) has nothing to stretch.
    """
    if handle.kind == "face":
        axis = handle.axes[0]
        return not flat[axis] and faces_seen.get((axis, handle.sides[axis]), False)
    return any(faces_seen.get((axis, handle.sides[axis]), False) for axis in handle.axes)


def stretched_sides(handle: StretchHandle, flat: Sequence[bool]) -> tuple[int, int, int]:
    """The handle's sides without the flat axes, which cannot stretch."""
    return tuple(0 if flat[axis] else side for axis, side in enumerate(handle.sides))


# A handle shown on the last redraw stays until it is this much past a limit (the box's size, the spacing, the
# ring's clearance): turning the view slowly near a limit no longer makes it blink.
HOLD_SHARE = 0.75


def keep_stretch_handles(
    candidates: Sequence[tuple[int, str, Point]],
    span: float,
    *,
    scale: float = 1.0,
    held: Collection[int] = (),
) -> list[int]:
    """Indices of the handles to show, from ``(index, kind, screen point)`` of the visible ones.

    Corners come first, then faces, then edges; a handle within ``STRETCH_DEDUPE``
    of one already kept is dropped. A box smaller than ``STRETCH_CORNERS_ONLY`` on
    screen (``span``) keeps only corners, smaller than ``STRETCH_NONE`` none. ``held``
    (the handles shown last time) only go once ``HOLD_SHARE`` past those limits.
    """
    shown = {index for index, _kind, _point in candidates if index in held}
    kinds = {kind for index, kind, _point in candidates if index in shown}
    if span < STRETCH_NONE * scale * (HOLD_SHARE if shown else 1.0):
        return []
    ordered = sorted(candidates, key=lambda item: (_KIND_ORDER[item[1]], item[0] not in shown))
    if span < STRETCH_CORNERS_ONLY * scale * (HOLD_SHARE if kinds - {"corner"} else 1.0):
        ordered = [item for item in ordered if item[1] == "corner"]
    kept: list[tuple[int, Point]] = []
    for index, _kind, point in ordered:
        spacing = STRETCH_DEDUPE * scale * (HOLD_SHARE if index in shown else 1.0)
        if all(math.hypot(point[0] - other[0], point[1] - other[1]) >= spacing for _i, other in kept):
            kept.append((index, point))
    return [index for index, _point in kept]


# A scale handle closer than this (pixels at UI scale 1) to the ring or the arrow gives way. The up face's dot keeps
# its place: it sits on the top centre, inside the ring and below the lifted arrow (``ARROW_GAP``).
STRETCH_CLEAR = 18.0
# A face dot this close (pixels) to the top centre is the up face's own.
UP_DOT = 1.5


def beside_main_handles(
    candidates: Sequence[tuple[int, str, Point]],
    top: Point,
    ring: Sequence[Point],
    arrow: tuple[Point, Point] | None,
    *,
    scale: float = 1.0,
    held: Collection[int] = (),
) -> list[tuple[int, str, Point]]:
    """The scale handles that stay beside the ring and the arrow: those clear of them, and the up face's dot on
    the top centre. A ``held`` handle (shown last time) needs ``HOLD_SHARE`` of the clearance to stay."""
    kept = []
    for item in candidates:
        point = item[2]
        up_dot = item[1] == "face" and math.dist(point, top) <= UP_DOT * scale
        clear = clearance(point, top, ring, arrow) >= STRETCH_CLEAR * scale * (
            HOLD_SHARE if item[0] in held else 1.0
        )
        if up_dot or clear:
            kept.append(item)
    return kept


def stretch_hit(kind: str, centre: Point, direction: Point, location: Point, scale: float = 1.0) -> bool:
    """Whether ``location`` is on a stretch handle drawn at ``centre`` (an edge bar runs along ``direction``)."""
    if kind == "edge":
        length = math.hypot(*direction) or 1.0
        ux, uy = direction[0] / length, direction[1] / length
        half = EDGE_HALF * scale
        start = (centre[0] - ux * half, centre[1] - uy * half)
        end = (centre[0] + ux * half, centre[1] + uy * half)
        return _segment_distance(location, start, end) <= EDGE_REACH * scale
    reach = STRETCH_REACH * scale
    if kind == "corner":
        return abs(location[0] - centre[0]) <= reach and abs(location[1] - centre[1]) <= reach
    return math.hypot(location[0] - centre[0], location[1] - centre[1]) <= reach


def _solve(matrix: list[list[float]], values: list[float]) -> list[float]:
    """Gauss-Jordan elimination with partial pivoting for the small systems ``stretch_factors`` builds."""
    size = len(values)
    rows = [row[:] + [value] for row, value in zip(matrix, values)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(rows[row][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        if abs(rows[column][column]) < 1e-12:
            return [0.0] * size
        for row in range(size):
            if row != column:
                ratio = rows[row][column] / rows[column][column]
                rows[row] = [a - ratio * b for a, b in zip(rows[row], rows[column])]
    return [rows[row][size] / rows[row][row] for row in range(size)]


def keeps_ratio(
    sides: Sequence[int], shift: bool, *, corners_even: bool = True, flat: Sequence[bool] | None = None
) -> bool:
    """Whether a drag on the handle at ``sides`` scales evenly.

    A corner (every unflat axis moving) scales evenly by default and Shift
    frees it; with ``corners_even`` off (the "Free" preference) the reverse.
    An edge or a face stretches its own axes and Shift scales it evenly, as
    Figma does.
    """
    if is_corner(sides, flat):
        return corners_even != bool(shift)
    return bool(shift)


def is_corner(sides: Sequence[int], flat: Sequence[bool] | None = None) -> bool:
    """Whether ``sides`` (one per axis, 0 where the handle does not move it) moves every unflat axis, at least two."""
    axes = [axis for axis in range(len(sides)) if not (flat and flat[axis])]
    return len(axes) >= 2 and all(sides[axis] for axis in axes)


def even_factors(factors: Sequence[float], sides: Sequence[int], flat: Sequence[bool]) -> tuple[float, ...]:
    """One factor for every unflat axis: the moving axis pulled furthest from 1 sets it."""
    moving = [factors[axis] for axis in range(len(factors)) if sides[axis]]
    if not moving:
        return tuple(factors)
    factor = max(moving, key=lambda value: abs(value - 1.0))
    return tuple(1.0 if flat[axis] else factor for axis in range(len(factors)))


def stretch_factors(
    screen_axes: Sequence[Point | None],
    extents: Sequence[float],
    sides: Sequence[int],
    drag: Point,
    *,
    snap: bool = False,
    centred: bool = False,
) -> tuple[float, float, float]:
    """The box's scale factor per axis for a pointer moved by ``drag`` pixels from where the handle was grabbed.

    ``screen_axes`` holds, per stretched axis, the pixels one world unit along
    that axis moves the handle on screen. The axes' moves are those whose screen
    motion best matches the pointer's (damped least squares), so a handle
    follows the pointer; an axis nearly edge-on to the view holds still. A side
    moves outward with a positive move, so the opposite side stays put; with
    ``centred`` (Alt) the opposite side moves out as well, so the size changes
    twice as fast about the centre. Ctrl (``snap``) rounds to whole tenths.
    """
    stretched = [axis for axis in range(3) if sides[axis] and extents[axis] > 1e-9 and screen_axes[axis]]
    lengths = {axis: math.hypot(*screen_axes[axis]) for axis in stretched}
    longest = max(lengths.values(), default=0.0)
    used = [axis for axis in stretched if longest > 1e-9 and lengths[axis] >= longest * EDGE_ON_SHARE]
    rate = 2.0 if centred else 1.0
    dx, dy = drag[0] * rate, drag[1] * rate
    moves = [0.0, 0.0, 0.0]
    if used:
        damping = longest * longest * 1e-3
        jac = [screen_axes[axis] for axis in used]
        normal = [
            [a[0] * b[0] + a[1] * b[1] + (damping if i == j else 0.0) for j, b in enumerate(jac)]
            for i, a in enumerate(jac)
        ]
        solved = _solve(normal, [a[0] * dx + a[1] * dy for a in jac])
        for axis, move in zip(used, solved):
            moves[axis] = move
    factors = []
    for axis in range(3):
        if axis not in stretched:
            factors.append(1.0)
            continue
        factor = (extents[axis] + sides[axis] * moves[axis]) / extents[axis]
        factor = max(0.1, round(factor * 10.0) / 10.0) if snap else factor
        factors.append(max(MIN_FACTOR, factor))
    return factors[0], factors[1], factors[2]


def box_corner_index(sides: Sequence[int]) -> int:
    """The corner of a box at ``sides`` (-1 or +1 per axis): bit 1 is +X, bit 2 +Y, bit 4 +Z."""
    return (sides[0] > 0) | (sides[1] > 0) << 1 | (sides[2] > 0) << 2


# ---------------------------------------------------------------------------
# The selection's box (stretch_box.py) and the stretch transform (stretch.py)
# ---------------------------------------------------------------------------

Vec = tuple[float, float, float]
# An axis thinner than this (world units) is flat: a board's depth, a plane. It has nothing to stretch.
FLAT = 1e-6
BOX_EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))
"""The twelve edges between ``SelectionBox.corners`` (corner index bits pick the far side per axis)."""


def _v_add(a: Vec, b: Vec) -> Vec:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _v_sub(a: Vec, b: Vec) -> Vec:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _v_scale(a: Vec, k: float) -> Vec:
    return a[0] * k, a[1] * k, a[2] * k


def _v_dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec, b: Vec) -> Vec:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _v_len(a: Vec) -> float:
    return math.sqrt(_v_dot(a, a))


@dataclass(frozen=True)
class SelectionBox:
    """``origin`` is the (-,-,-) corner, ``axes`` unit directions, ``extents`` lengths along them."""

    origin: Vec
    axes: tuple[Vec, Vec, Vec]
    extents: tuple[float, float, float]

    def point(self, shares: tuple[float, float, float]) -> Vec:
        out = self.origin
        for axis, extent, share in zip(self.axes, self.extents, shares, strict=True):
            out = _v_add(out, _v_scale(axis, extent * share))
        return out

    def corners(self) -> list[Vec]:
        return [self.point(((i & 1) * 1.0, (i >> 1 & 1) * 1.0, (i >> 2 & 1) * 1.0)) for i in range(8)]

    def edges(self) -> list[tuple[Vec, Vec]]:
        corners = self.corners()
        return [(corners[a], corners[b]) for a, b in BOX_EDGES]

    def handle_point(self, handle: StretchHandle) -> Vec:
        return self.point(tuple(handle.share(axis) for axis in range(3)))

    def anchor(self, handle: StretchHandle) -> Vec:
        """The point that stays put: the opposite corner, edge or face."""
        return self.point(tuple(0.5 if not side else (0.0 if side > 0 else 1.0) for side in handle.sides))

    @property
    def flat(self) -> tuple[bool, bool, bool]:
        return tuple(extent <= FLAT for extent in self.extents)

    def faces_seen(self, eye: Vec, forward: Vec, perspective: bool) -> dict[tuple[int, int], bool]:
        """Which of the six faces the view sees: perspective by the eye's side of each face, ortho by direction."""
        seen = {}
        for axis in range(3):
            for side in (-1, 1):
                normal = _v_scale(self.axes[axis], side)
                centre = self.point(
                    tuple(0.5 if other != axis else (1.0 if side > 0 else 0.0) for other in range(3))
                )
                seen[(axis, side)] = (
                    _v_dot(normal, _v_sub(eye, centre)) > 0.0
                    if perspective
                    else _v_dot(normal, _v_scale(forward, -1.0)) > 0.0
                )
        return seen


def box_from_points(points, axes: tuple[Vec, Vec, Vec]) -> SelectionBox | None:
    """The box with the given unit axes around ``points`` (world)."""
    if not points:
        return None
    local = [tuple(_v_dot(axis, point) for axis in axes) for point in points]
    low = tuple(min(p[a] for p in local) for a in range(3))
    high = tuple(max(p[a] for p in local) for a in range(3))
    origin = (0.0, 0.0, 0.0)
    for a in range(3):
        origin = _v_add(origin, _v_scale(axes[a], low[a]))
    return SelectionBox(origin, axes, tuple(high[a] - low[a] for a in range(3)))


WORLD_AXES: tuple[Vec, Vec, Vec] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

Matrix4 = tuple[tuple[float, float, float, float], ...]


def stretch_matrix(box: SelectionBox, anchor: Vec, factors: tuple[float, float, float]) -> Matrix4:
    """The world transform that scales the box by ``factors`` along its axes, keeping ``anchor`` still.

    ``frame @ diag(factors) @ frame⁻¹`` with an orthonormal frame: linear part ``Σ fᵢ aᵢ aᵢᵀ``.
    """
    linear = [
        [sum(factors[i] * box.axes[i][r] * box.axes[i][c] for i in range(3)) for c in range(3)]
        for r in range(3)
    ]
    moved = tuple(sum(linear[r][c] * anchor[c] for c in range(3)) for r in range(3))
    shift = _v_sub(anchor, moved)
    return tuple((*linear[r], shift[r]) for r in range(3)) + ((0.0, 0.0, 0.0, 1.0),)


def transform_point(m: Matrix4, p: Vec) -> Vec:
    return tuple(m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3] for r in range(3))


def transform_direction(m: Matrix4, d: Vec) -> Vec:
    return tuple(m[r][0] * d[0] + m[r][1] * d[1] + m[r][2] * d[2] for r in range(3))


def decompose_stretch(location: Vec, rotation_columns: tuple[Vec, Vec, Vec], scale: Vec, stretch: Matrix4):
    """``stretch @ matrix`` without shear: each object stretches along its own axes by how much the stretch
    lengthens them, keeping its turn, and its origin moves as the stretch moves it.

    Returns (new location, the same rotation columns, new scale).
    """
    new_scale = tuple(scale[a] * _v_len(transform_direction(stretch, rotation_columns[a])) for a in range(3))
    return transform_point(stretch, location), rotation_columns, new_scale


def stretch_title(handle: StretchHandle, corners_even: bool = True) -> str:
    """What dragging ``handle`` does, for its hover caption."""
    names = ("宽", "深", "高")
    if handle.kind == "corner":
        return "拖动等比缩放" if corners_even else "拖动自由拉伸"
    if handle.kind == "face":
        return f"拖动拉伸{names[handle.axes[0]]}"
    first, second = handle.axes
    return f"拖动拉伸{names[first]}和{names[second]}"


def stretch_caption(factors, sides, *, even: bool, centred: bool) -> tuple[str, str]:
    """The stretch drag's title and detail beside the pointer."""
    names = ("宽", "深", "高")
    if even:
        moving = next(axis for axis in range(3) if sides[axis])
        title = f"等比缩放 · {round(factors[moving] * 100)}%"
    else:
        parts = [f"{names[a]} {round(factors[a] * 100)}%" for a in range(3) if sides[a]]
        title = "拉伸 · " + " · ".join(parts)
    return title, "中心不动" if centred else "对面不动"


# ---------------------------------------------------------------------------
# Move overlay (draw_bbox.py): the box, the contact ring and the dashed drop line
# ---------------------------------------------------------------------------

RING_SEGMENTS = 48
# Contact ring radius as a share of the footprint's longer side.
RING_SHARE = 0.35
DASH_PX = 5.0


def box_edges(points: Sequence[Vec]) -> list[tuple[Vec, Vec]]:
    """The edges of a box from its 8 corners in its own axes, in any order."""
    edges = []
    for index, a in enumerate(points):
        for b in points[index + 1 :]:
            if sum(1 for axis in range(3) if abs(a[axis] - b[axis]) > 1e-9) == 1:
                edges.append((a, b))
    return edges


def _frame(normal: Vec) -> tuple[Vec, Vec, Vec]:
    length = _v_len(normal)
    n = _v_scale(normal, 1.0 / length) if length > 1e-6 else (0.0, 0.0, 1.0)
    helper = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0)
    tangent = _v_cross(n, helper)
    tangent = _v_scale(tangent, 1.0 / _v_len(tangent))
    return n, tangent, _v_cross(n, tangent)


def ring_points(center: Vec, normal: Vec, radius: float, segments: int = RING_SEGMENTS) -> list[Vec]:
    """A circle of ``radius`` around ``center`` in the plane facing ``normal``."""
    _n, tangent, bitangent = _frame(normal)
    step = math.tau / segments
    return [
        _v_add(
            center,
            _v_scale(
                _v_add(_v_scale(tangent, math.cos(i * step)), _v_scale(bitangent, math.sin(i * step))), radius
            ),
        )
        for i in range(segments)
    ]


def footprint_radius(points: Sequence[Vec], normal: Vec) -> float:
    """The contact ring's radius for a selection whose world corners are ``points``."""
    _n, tangent, bitangent = _frame(normal)
    extents = [
        max(_v_dot(p, axis) for p in points) - min(_v_dot(p, axis) for p in points)
        for axis in (tangent, bitangent)
    ]
    return max(max(extents) * RING_SHARE, 1e-3)


def dash_segments(a: Point, b: Point, dash: float = DASH_PX) -> list[Point]:
    """Screen-space dashes from ``a`` to ``b`` in LINES order."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return []
    ux, uy = dx / length, dy / length
    points: list[Point] = []
    position = 0.0
    while position < length:
        end = min(length, position + dash)
        points.extend(((a[0] + ux * position, a[1] + uy * position), (a[0] + ux * end, a[1] + uy * end)))
        position += dash * 2.0
    return points


# ---------------------------------------------------------------------------
# CPU hover test for a TRIS custom shape (custom_gizmo.py)
# ---------------------------------------------------------------------------

# Hover slack around the projected shape, in unscaled pixels.
HIT_SLACK_PX = 3.0
_MIN_W = 1e-6
_MIN_AREA = 1e-9


def _cross2(u, v):
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


class ShapeHitTest:
    """CPU hover test for a TRIS custom shape, so hovering never reads the GPU depth buffer back."""

    def __init__(self, verts: Sequence[Sequence[float]]) -> None:
        import numpy as np

        points = np.asarray(verts, dtype=np.float64)
        self._points = np.hstack((points, np.ones((len(points), 1))))

    def hit(self, matrix, width: int, height: int, location: Sequence[float], slack: float) -> bool:
        """``matrix`` is the 4x4 perspective @ gizmo matrix (rows)."""
        import numpy as np

        clip = self._points @ np.array(matrix, dtype=np.float64).T
        w = clip[:, 3]
        front = w > _MIN_W
        xy = clip[:, :2] / np.where(front, w, 1.0)[:, None]
        xy = (xy * 0.5 + 0.5) * (width, height)
        tris = xy.reshape(-1, 3, 2)[front.reshape(-1, 3).all(axis=1)]
        if not len(tris):
            return False
        point = np.array((float(location[0]), float(location[1])))
        low = tris.min(axis=(0, 1)) - slack
        high = tris.max(axis=(0, 1)) + slack
        if (point < low).any() or (point > high).any():
            return False
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        solid = np.abs(_cross2(b - a, c - a)) > _MIN_AREA
        d1 = _cross2(b - a, point - a)
        d2 = _cross2(c - b, point - b)
        d3 = _cross2(a - c, point - c)
        inside = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
        if (inside & solid).any():
            return True
        # Edge-on or thin parts: accept the cursor within ``slack`` of an edge.
        starts = tris.reshape(-1, 2)
        ends = np.roll(tris, -1, axis=1).reshape(-1, 2)
        edges = ends - starts
        t = ((point - starts) * edges).sum(axis=1) / np.maximum((edges * edges).sum(axis=1), _MIN_AREA)
        nearest = starts + edges * np.clip(t, 0.0, 1.0)[:, None]
        return bool((((point - nearest) ** 2).sum(axis=1) <= slack * slack).any())
