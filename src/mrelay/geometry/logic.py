# SPDX-License-Identifier: GPL-3.0-only
"""Primitive checks, torus topology and layout planning. Pure Python."""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

SHAPES = ("box", "sphere", "cylinder", "cone", "torus")
MODIFIERS = ("MIRROR", "SOLIDIFY", "BEVEL", "ARRAY", "BOOLEAN")
AXES = ("X", "Y", "Z")
LAYOUT_MODES = ("GRID", "ROW", "COLUMN", "SCATTER", "GROUND", "X", "Y", "Z")
_MIN_OCCUPANCY = 1e-4


def _vector(name: str, values: Sequence[float]) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"{name} 需要三个分量")
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or abs(value) > 1e6
        ):
            raise ValueError(f"{name} 含有无效数值")
    return float(values[0]), float(values[1]), float(values[2])


@dataclass(frozen=True)
class Primitive:
    shape: str
    size: tuple[float, float, float]
    position: tuple[float, float, float]
    rotation_deg: tuple[float, float, float]
    color: tuple[float, float, float]


def check_primitive(shape: str, size, position, rotation_deg, color) -> Primitive:
    if shape not in SHAPES:
        raise ValueError("未知几何形状")
    size = _vector("size", size)
    if min(size) <= 0:
        raise ValueError("尺寸必须大于零")
    color = _vector("color", color)
    if min(color) < 0 or max(color) > 1:
        raise ValueError("颜色分量需在 0 到 1 之间")
    return Primitive(shape, size, _vector("position", position), _vector("rotation", rotation_deg), color)


def torus_mesh(
    rings: int = 40, sides: int = 16
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int, int]]]:
    vertices = []
    for i in range(rings):
        u = math.tau * i / rings
        for j in range(sides):
            v = math.tau * j / sides
            radius = 0.375 + 0.125 * math.cos(v)
            vertices.append((radius * math.cos(u), radius * math.sin(u), 0.5 * math.sin(v)))
    faces = []
    for i in range(rings):
        for j in range(sides):
            before, after = (i - 1) % rings, i
            faces.append(
                (
                    before * sides + (j - 1) % sides,
                    after * sides + (j - 1) % sides,
                    after * sides + j,
                    before * sides + j,
                )
            )
    return vertices, faces


def mirror_mask(axis: str) -> tuple[bool, bool, bool]:
    return tuple(name == axis for name in AXES)


def array_offset(axis: str, offset: float) -> tuple[float, float, float]:
    return tuple(offset if name == axis else 0.0 for name in AXES)


@dataclass(frozen=True)
class RelayBounds:
    key: str
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]


def _finite(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _midpoint(low: float, high: float) -> float:
    return low * 0.5 + high * 0.5


def _cell_centers(sizes: Sequence[float], gap: float) -> list[float]:
    centers: list[float] = []
    edge = 0.0
    for index, size in enumerate(sizes):
        centers.append(_finite(edge + size * 0.5, "Layout extent"))
        edge = _finite(edge + size, "Layout extent")
        if index + 1 < len(sizes):
            edge = _finite(edge + gap, "Layout extent")
    return centers


def plan_offsets(
    bounds: Sequence[RelayBounds],
    *,
    mode: str = "GRID",
    columns: int = 0,
    gap: float = 0.2,
    anchor: tuple[float, float, float] | None = None,
    depth_align: str = "MIN",
    cell_align: str = "CENTER",
) -> dict[str, tuple[float, float, float]]:
    """Translations that arrange bounds in XY without changing size or orientation."""
    if mode not in ("GRID", "ROW", "COLUMN"):
        raise ValueError("mode must be GRID, ROW or COLUMN")
    if depth_align not in ("MIN", "CENTER"):
        raise ValueError("depth_align must be MIN or CENTER")
    if cell_align not in ("CENTER", "TOP_LEFT"):
        raise ValueError("cell_align must be CENTER or TOP_LEFT")
    if isinstance(columns, bool) or not isinstance(columns, int) or columns < 0:
        raise ValueError("columns must be a nonnegative integer")
    gap = _finite(gap, "gap")
    if gap < 0:
        raise ValueError("gap must be nonnegative")
    if anchor is not None:
        anchor = tuple(_finite(v, "anchor") for v in anchor)
        if len(anchor) != 3:
            raise ValueError("anchor must contain three coordinates")

    checked: list[RelayBounds] = []
    dimensions: list[tuple[float, float, float]] = []
    seen: set[str] = set()
    for item in bounds:
        if not isinstance(item, RelayBounds):
            raise ValueError("bounds must contain RelayBounds instances")
        if not isinstance(item.key, str):
            raise ValueError("Each bounds key must be a string")
        if item.key in seen:
            raise ValueError(f"Duplicate bounds key: {item.key}")
        seen.add(item.key)
        low = tuple(_finite(v, "minimum") for v in item.minimum)
        high = tuple(_finite(v, "maximum") for v in item.maximum)
        if len(low) != 3 or len(high) != 3:
            raise ValueError("minimum and maximum must contain three coordinates")
        if any(low[axis] > high[axis] for axis in range(3)):
            raise ValueError("minimum must not exceed maximum")
        checked.append(RelayBounds(item.key, low, high))
        dimensions.append(tuple(_finite(high[a] - low[a], "Bounds extent") for a in range(3)))
    if not checked:
        return {}

    if anchor is None:
        low = tuple(min(item.minimum[a] for item in checked) for a in range(3))
        high = tuple(max(item.maximum[a] for item in checked) for a in range(3))
        anchor = (
            _midpoint(low[0], high[0]),
            _midpoint(low[1], high[1]),
            low[2] if depth_align == "MIN" else _midpoint(low[2], high[2]),
        )

    count = len(checked)
    if mode == "ROW":
        column_count = count
    elif mode == "COLUMN":
        column_count = 1
    else:
        column_count = min(columns, count) if columns else math.isqrt(count - 1) + 1
    row_count = (count + column_count - 1) // column_count
    widths = [0.0] * column_count
    heights = [0.0] * row_count
    for index, size in enumerate(dimensions):
        row, column = divmod(index, column_count)
        widths[column] = max(widths[column], size[0] or _MIN_OCCUPANCY)
        heights[row] = max(heights[row], size[1] or _MIN_OCCUPANCY)
    x_centers = _cell_centers(widths, gap)
    y_centers = _cell_centers(heights, gap)
    destinations: list[tuple[float, float]] = []
    for index, size in enumerate(dimensions):
        row, column = divmod(index, column_count)
        x, y = x_centers[column], -y_centers[row]
        if cell_align == "TOP_LEFT":
            x -= (widths[column] - size[0]) * 0.5
            y += (heights[row] - size[1]) * 0.5
        destinations.append((x, y))
    layout_center = tuple(
        _midpoint(
            min(d[a] - s[a] * 0.5 for d, s in zip(destinations, dimensions, strict=True)),
            max(d[a] + s[a] * 0.5 for d, s in zip(destinations, dimensions, strict=True)),
        )
        for a in range(2)
    )

    offsets: dict[str, tuple[float, float, float]] = {}
    for item, destination in zip(checked, destinations, strict=True):
        center_x = _midpoint(item.minimum[0], item.maximum[0])
        center_y = _midpoint(item.minimum[1], item.maximum[1])
        source_z = item.minimum[2] if depth_align == "MIN" else _midpoint(item.minimum[2], item.maximum[2])
        offsets[item.key] = (
            _finite(anchor[0] + (destination[0] - layout_center[0]) - center_x, "X translation"),
            _finite(anchor[1] + (destination[1] - layout_center[1]) - center_y, "Y translation"),
            _finite(anchor[2] - source_z, "Z translation"),
        )
    return offsets


def layout_moves(
    items: list[RelayBounds],
    *,
    mode: str,
    columns: int,
    gap: float,
    jitter: float,
    seed: int,
    active: str | None,
    plane: str = "GROUND",
) -> dict[str, tuple[float, float, float]]:
    if plane == "WALL" and mode in ("GRID", "ROW", "COLUMN"):
        return wall_offsets(items, mode=mode, columns=columns, gap=gap)
    if mode == "GROUND":
        return {b.key: (0.0, 0.0, -b.minimum[2]) for b in items}
    if mode in AXES:
        axis = AXES.index(mode)
        centers = {b.key: _midpoint(b.minimum[axis], b.maximum[axis]) for b in items}
        if active not in centers:
            raise ValueError("请将参照物设为活动物体并选中")
        return {
            key: tuple(centers[active] - center if i == axis else 0.0 for i in range(3))
            for key, center in centers.items()
        }
    if mode == "SCATTER":
        rng = random.Random(seed)
        shuffled = list(items)
        rng.shuffle(shuffled)
        plan = plan_offsets(shuffled, columns=columns, gap=gap + 2 * jitter)
        return {
            key: (x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter), z)
            for key, (x, y, z) in plan.items()
        }
    return plan_offsets(items, mode=mode, columns=columns, gap=gap)


def wall_offsets(
    bounds: Sequence[RelayBounds], *, mode: str = "GRID", columns: int = 0, gap: float = 0.2
) -> dict[str, tuple[float, float, float]]:
    """Stand boards side by side in their XZ plane, like a wall (ported from InfHeartOS
    src/utils/asset_arrangement_layout.py wall_layout_offsets).

    Input order runs left to right, then top to bottom; the union stays centred in X, every
    item's Y midpoint lands on the selection's, and the bottom row rests on the lowest bottom.
    """
    if not bounds:
        return {}
    projected = [
        RelayBounds(
            b.key, (b.minimum[0], b.minimum[2], b.minimum[1]), (b.maximum[0], b.maximum[2], b.maximum[1])
        )
        for b in bounds
    ]
    center_x = _midpoint(min(b.minimum[0] for b in bounds), max(b.maximum[0] for b in bounds))
    center_y = _midpoint(min(b.minimum[1] for b in bounds), max(b.maximum[1] for b in bounds))
    floor = min(b.minimum[2] for b in bounds)
    planar = plan_offsets(
        projected, mode=mode, columns=columns, gap=gap, anchor=(center_x, 0.0, center_y), depth_align="CENTER"
    )
    lowest = min(b.minimum[2] + planar[b.key][1] for b in bounds)
    lift = _finite(floor - lowest, "Z translation")
    return {key: (x, depth, _finite(z + lift, "Z translation")) for key, (x, z, depth) in planar.items()}


Vec = tuple[float, float, float]
Matrix3 = tuple[Vec, Vec, Vec]
_IDENTITY: Matrix3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
MAX_SCATTER = 5000


def _sub(a: Vec, b: Vec) -> Vec:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _add(a: Vec, b: Vec) -> Vec:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _scale(a: Vec, k: float) -> Vec:
    return a[0] * k, a[1] * k, a[2] * k


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _unit(a: Vec) -> Vec:
    length = math.sqrt(_dot(a, a))
    if length < 1e-12:
        raise ValueError("方向向量为零")
    return _scale(a, 1.0 / length)


def _apply(m: Matrix3, v: Vec) -> Vec:
    return tuple(_dot(row, v) for row in m)


def _matmul(a: Matrix3, b: Matrix3) -> Matrix3:
    cols = [tuple(b[r][c] for r in range(3)) for c in range(3)]
    return tuple(tuple(_dot(a[i], cols[j]) for j in range(3)) for i in range(3))


def align_matrix(normal: Vec) -> Matrix3:
    """Rotation that takes +Z to the given direction along the shortest arc."""
    n = _unit(normal)
    axis = _cross((0.0, 0.0, 1.0), n)
    sin = math.sqrt(_dot(axis, axis))
    cos = n[2]
    if sin < 1e-12:
        return _IDENTITY if cos > 0 else ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
    ax, ay, az = axis
    k = ((0.0, -az, ay), (az, 0.0, -ax), (-ay, ax, 0.0))
    k2 = _matmul(k, k)
    factor = (1 - cos) / (sin * sin)
    return tuple(tuple(_IDENTITY[i][j] + k[i][j] + k2[i][j] * factor for j in range(3)) for i in range(3))


def place_on_surface(
    points: Sequence[Vec],
    pivot: Vec,
    hit: Vec,
    normal: Vec,
    *,
    offset: float = 0.0,
    align: bool = False,
    rotation: Matrix3 | None = None,
) -> tuple[Matrix3, Vec]:
    """Rotation and translation that stand points on the plane through hit with the given normal.

    A point x moves to pivot + t + R (x - pivot). The lowest point along the normal ends
    up at hit + offset * normal, so nothing in points sinks below the surface. With ``align`` the
    rotation is ``rotation`` when given (the place tool's up axis and turn), else +Z onto the normal.
    """
    if not points:
        raise ValueError("没有可放置的几何")
    n = _unit(_vector("normal", normal))
    pivot = _vector("pivot", pivot)
    hit = _vector("hit", hit)
    offset = _finite(offset, "offset")
    rotation = (rotation or align_matrix(n)) if align else _IDENTITY
    lowest = min(_dot(n, _apply(rotation, _sub(_vector("point", p), pivot))) for p in points)
    shift = _dot(n, hit) + offset - _dot(n, pivot) - lowest
    return rotation, _scale(n, shift)


def footprint_offset(center: Vec, hit: Vec, normal: Vec) -> Vec:
    """The part of hit - center that lies in the plane through hit with the given normal.

    Adding it to a translation puts center over the hit without changing its height above the plane.
    """
    n = _unit(_vector("normal", normal))
    d = _sub(_vector("hit", hit), _vector("center", center))
    return _sub(d, _scale(n, _dot(n, d)))


def ray_plane_hit(origin: Sequence[float], direction: Sequence[float], height: float = 0.0):
    """Where the ray from origin along direction meets the horizontal plane z = height, or None.

    None when the ray runs parallel to the plane or points away from it.
    """
    o = _vector("origin", origin)
    d = _vector("direction", direction)
    level = _finite(height, "height")
    if abs(d[2]) < 1e-12:
        return None
    t = (level - o[2]) / d[2]
    if t < 0:
        return None
    return (o[0] + t * d[0], o[1] + t * d[1], level)


def _rotation_z(yaw: float) -> Matrix3:
    c, s = math.cos(yaw), math.sin(yaw)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def _random_rotation(rng: random.Random) -> Matrix3:
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    w = math.sqrt(1 - u1) * math.sin(math.tau * u2)
    x = math.sqrt(1 - u1) * math.cos(math.tau * u2)
    y = math.sqrt(u1) * math.sin(math.tau * u3)
    z = math.sqrt(u1) * math.cos(math.tau * u3)
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


@dataclass(frozen=True)
class Instance:
    triangle: int
    position: Vec
    normal: Vec
    scale: float
    rotation: Matrix3


def _triangle_point(rng: random.Random, a: Vec, b: Vec, c: Vec) -> Vec:
    r1, r2 = rng.random(), rng.random()
    root = math.sqrt(r1)
    wa, wb, wc = 1 - root, root * (1 - r2), root * r2
    return _add(_add(_scale(a, wa), _scale(b, wb)), _scale(c, wc))


def scatter(
    triangles: Sequence[tuple[Vec, Vec, Vec]],
    *,
    count: int = 0,
    density: float = 0.0,
    seed: int = 0,
    scale_min: float = 1.0,
    scale_max: float = 1.0,
    rotation: str = "Z",
    min_distance: float = 0.0,
    align: bool = True,
) -> list[Instance]:
    """Area-weighted random points on triangles with Poisson-style rejection.

    Gives up after a bounded number of attempts, so it may return fewer than the target.
    """
    if rotation not in ("NONE", "Z", "FULL"):
        raise ValueError("rotation 只能为 NONE、Z 或 FULL")
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= MAX_SCATTER:
        raise ValueError(f"数量需在 0 到 {MAX_SCATTER} 之间")
    density = _finite(density, "density")
    scale_min, scale_max = _finite(scale_min, "scale_min"), _finite(scale_max, "scale_max")
    min_distance = _finite(min_distance, "min_distance")
    if min(scale_min, scale_max) <= 0 or scale_min > scale_max:
        raise ValueError("缩放范围需为正数且最小不超过最大")
    if min_distance < 0 or density < 0:
        raise ValueError("间距和密度不能为负")
    if not triangles:
        raise ValueError("目标网格没有三角面")
    corners = [tuple(_vector("vertex", v) for v in tri) for tri in triangles]
    areas = [math.sqrt(_dot(n, n)) * 0.5 for n in (_cross(_sub(b, a), _sub(c, a)) for a, b, c in corners)]
    keep = [i for i, area in enumerate(areas) if area > 1e-12]
    if not keep:
        raise ValueError("目标网格面积为零")
    total = sum(areas[i] for i in keep)
    target = count if count else min(MAX_SCATTER, round(total * density))
    if target == 0:
        return []
    cumulative, running = [], 0.0
    for i in keep:
        running += areas[i]
        cumulative.append(running)

    rng = random.Random(seed)
    cell = min_distance
    grid: dict[tuple[int, int, int], list[Vec]] = {}
    placed: list[Instance] = []
    attempts = 0
    limit = max(64, target * 50)
    while len(placed) < target and attempts < limit:
        attempts += 1
        pick = min(bisect.bisect_left(cumulative, rng.random() * total), len(keep) - 1)
        index = keep[pick]
        a, b, c = corners[index]
        point = _triangle_point(rng, a, b, c)
        if min_distance > 0:
            key = tuple(math.floor(x / cell) for x in point)
            if any(
                _dot(_sub(q, point), _sub(q, point)) < min_distance * min_distance
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
                for q in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ())
            ):
                continue
            grid.setdefault(key, []).append(point)
        normal = _unit(_cross(_sub(b, a), _sub(c, a)))
        scale = rng.uniform(scale_min, scale_max)
        if rotation == "FULL":
            orient = _random_rotation(rng)
        else:
            orient = align_matrix(normal) if align else _IDENTITY
            if rotation == "Z":
                orient = _matmul(orient, _rotation_z(rng.uniform(0.0, math.tau)))
        placed.append(Instance(index, point, normal, scale, orient))
    return placed
