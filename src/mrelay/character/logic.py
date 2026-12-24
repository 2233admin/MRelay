# SPDX-License-Identifier: GPL-3.0-only
"""All-quad tubes with quad caps, for subdivision. No bpy."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

Vec = tuple[float, float, float]
Face = tuple[int, ...]


@dataclass
class Cage:
    verts: list[Vec] = field(default_factory=list)
    faces: list[Face] = field(default_factory=list)

    def grid(self, points: list[list[Vec]]) -> list[list[int]]:
        out = []
        for row in points:
            out.append(list(range(len(self.verts), len(self.verts) + len(row))))
            self.verts.extend(row)
        return out

    def cap(self, grid: list[list[int]], keep=lambda i, j: True, flip: bool = False) -> None:
        for i in range(len(grid) - 1):
            for j in range(len(grid[0]) - 1):
                if keep(i, j):
                    face = (grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j])
                    self.faces.append(face[::-1] if flip else face)

    def bridge(self, a: Sequence[int], b: Sequence[int], keep=lambda k: True) -> None:
        n = len(a)
        for k in range(n):
            if keep(k):
                self.faces.append((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))

    def compact(self) -> tuple[list[Vec], list[Face]]:
        used = sorted({i for f in self.faces for i in f})
        index = {old: new for new, old in enumerate(used)}
        return [self.verts[i] for i in used], [tuple(index[i] for i in f) for f in self.faces]


def rim(grid: Sequence[Sequence[int]]) -> list[int]:
    """The outline of a grid, once around."""
    top, bottom = list(grid[0]), list(grid[-1])
    right = [row[-1] for row in grid[1:-1]]
    left = [row[0] for row in grid[1:-1]]
    return top + right + bottom[::-1] + left[::-1]


def section(nu: int, nv: int) -> list[list[tuple[float, float]]]:
    """A grid of nu by nv quads spread over the unit disc, so caps stay all quads."""
    out = []
    for i in range(nv + 1):
        v = 2 * i / nv - 1
        row = [2 * j / nu - 1 for j in range(nu + 1)]
        out.append([(u * math.sqrt(1 - v * v / 2), v * math.sqrt(1 - u * u / 2)) for u in row])
    return out


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a):
    length = math.hypot(*a)
    if length < 1e-9:
        raise ValueError("相邻路径点不能重合，方向也不能与 up 平行")
    return (a[0] / length, a[1] / length, a[2] / length)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def fit(sides: int) -> float:
    """How much wider a ring must be for its subdivided surface to land on the wanted radius."""
    return 3 / (2 + math.cos(math.tau / sides))


def placed(
    center: Vec, right: Vec, up: Vec, radii: tuple[float, float], nu=2, nv=2, grow=True
) -> list[list[Vec]]:
    scale = fit(2 * (nu + nv)) if grow else 1.0
    a, b = radii[0] * scale, radii[1] * scale
    return [
        [tuple(center[k] + right[k] * u * a + up[k] * v * b for k in range(3)) for u, v in row]
        for row in section(nu, nv)
    ]


def tube(
    path: Sequence[Vec],
    radii: Sequence[tuple[float, float]],
    sides=8,
    up: Vec | None = None,
    caps=True,
    closed_loop=False,
    grow=True,
):
    """A quad tube along a path. radii are (width, depth) after subdivision; depth points along `up`."""
    if len(path) != len(radii) or len(path) < 2:
        raise ValueError("points 与 radii 数量必须相同，且至少 2 个")
    if sides not in (8, 12, 16, 24, 32):
        raise ValueError("sides 只能是 8、12、16、24 或 32")
    if any(min(r) <= 0 for r in radii):
        raise ValueError("radii 必须大于 0，尖端用很小的值")
    n, cage = sides // 4, Cage()
    first = _unit(_sub(path[1], path[0]))
    normal = up or ((0.0, 1.0, 0.0) if abs(first[1]) < 0.9 else (0.0, 0.0, 1.0))
    rings, grids = [], []
    for i, point in enumerate(path):
        before = path[i - 1] if i or closed_loop else path[0]
        after = path[(i + 1) % len(path)] if i + 1 < len(path) or closed_loop else path[-1]
        axis = _unit(_sub(after, before))
        d = _dot(normal, axis)
        normal = _unit((normal[0] - d * axis[0], normal[1] - d * axis[1], normal[2] - d * axis[2]))
        grid = cage.grid(placed(point, _cross(normal, axis), normal, radii[i], n, n, grow))
        grids.append(grid)
        rings.append(rim(grid))
    for a, b in pairwise(rings):
        cage.bridge(a, b)
    if closed_loop:
        cage.bridge(rings[-1], rings[0])
    elif caps:
        cage.cap(grids[0], flip=True)
        cage.cap(grids[-1])
    return cage.compact()
