# SPDX-License-Identifier: GPL-3.0-only
"""Primitive checks, torus topology and layout planning. Pure Python."""

from __future__ import annotations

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
) -> dict[str, tuple[float, float, float]]:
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
