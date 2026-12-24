# Ported from InfHeartOS src/scatter_tool/op.py, src/scatter_tool/tool.py
# SPDX-License-Identifier: GPL-3.0-only
"""The scatter brush's numbers: radius, density, spacing, scale, height and pose of each copy. Pure Python.

Priority for radius, density and scale: pen pressure, then random, then the fixed value. A stamp
places ``density × π r²`` copies (at most ``MAX_PER_STAMP``); with spacing or overlap limits it tries
up to six times as many samples so a large minimum distance does not starve the result.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, fields

from .logic import Matrix3, Vec, _add, _cross, _dot, _matmul, _scale, _unit
from .placement import axis_angle, rotation_between

MAX_PER_STAMP = 300
ATTEMPT_FACTOR = 6
MAX_ATTEMPTS = 2000
UP: Vec = (0.0, 0.0, 1.0)
DUPLICATE = ("INSTANCE", "COPY")


@dataclass
class BrushSettings:
    """The brush's settings, as the tool header shows them (distances in world units, angles in degrees)."""

    radius: float = 1.0
    use_random_radius: bool = False
    radius_max: float = 2.0
    use_pressure_radius: bool = False
    pressure_radius_min: float = 0.2
    pressure_radius_max: float = 2.0
    density: float = 5.0
    use_random_density: bool = False
    density_max: float = 10.0
    use_pressure_density: bool = False
    pressure_density_min: float = 0.5
    pressure_density_max: float = 10.0
    min_dist: float = 0.0
    use_random_min_dist: bool = False
    min_dist_max: float = 0.5
    use_stacking: bool = False
    avoid_overlap: bool = False
    overlap_factor: float = 0.8
    scale_min: float = 0.8
    scale_max: float = 1.2
    use_random_scale: bool = True
    use_pressure_scale: bool = False
    random_scale_axis: bool = False
    z_offset: float = 0.0
    use_random_height: bool = False
    z_offset_max: float = 0.5
    align_normal: bool = True
    random_rotation: bool = True
    tilt_max: float = 0.0
    limit_to_surface: bool = True
    use_slope_limit: bool = False
    slope_limit: float = 30.0
    use_height_limit: bool = False
    height_min: float = 0.0
    height_max: float = 10.0
    duplicate: str = "INSTANCE"

    @classmethod
    def from_object(cls, source) -> BrushSettings:
        """Read the same-named attributes (a scene's settings group); angles there are radians."""
        values = {f.name: getattr(source, f.name) for f in fields(cls) if hasattr(source, f.name)}
        for name in ("tilt_max", "slope_limit"):
            if name in values:
                values[name] = math.degrees(values[name])
        return cls(**values)

    @property
    def uses_pressure(self) -> bool:
        return self.use_pressure_density or self.use_pressure_scale or self.use_pressure_radius


def _ordered(lo: float, hi: float) -> tuple[float, float]:
    return (hi, lo) if hi < lo else (lo, hi)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def effective_radius(s: BrushSettings, pressure: float, rng: random.Random) -> float:
    if s.use_pressure_radius:
        lo, hi = _ordered(s.pressure_radius_min, s.pressure_radius_max)
        return max(0.001, lo + (hi - lo) * _clamp01(pressure))
    if s.use_random_radius:
        lo, hi = _ordered(s.radius, s.radius_max)
        return max(0.001, rng.uniform(lo, hi))
    return s.radius


def stamp_density(s: BrushSettings, pressure: float, rng: random.Random) -> float:
    if s.use_pressure_density:
        lo, hi = _ordered(s.pressure_density_min, s.pressure_density_max)
        return lo + (hi - lo) * _clamp01(pressure)
    if s.use_random_density:
        lo, hi = _ordered(s.density, s.density_max)
        return rng.uniform(lo, hi)
    return s.density


def stamp_target(density: float, radius: float, *, pressure_density: bool) -> int:
    """How many copies one stamp aims for; a light pressure may place none."""
    target = round(density * math.pi * radius * radius)
    if pressure_density:
        return max(0, min(target, MAX_PER_STAMP))
    return max(1, min(target, MAX_PER_STAMP))


def spacing_active(s: BrushSettings) -> bool:
    md = s.min_dist > 0.0 or (s.use_random_min_dist and s.min_dist_max > 0.0)
    return md or s.avoid_overlap


def stamp_attempts(target: int, s: BrushSettings) -> int:
    return min(target * ATTEMPT_FACTOR, MAX_ATTEMPTS) if spacing_active(s) else target


def stroke_step(radius: float) -> float:
    """A stroke stamps again once the brush moved this far from the last stamp."""
    return max(radius * 0.4, 1e-4)


def random_scale(s: BrushSettings, pressure: float, rng: random.Random) -> Vec:
    lo, hi = _ordered(s.scale_min, s.scale_max)
    if s.use_pressure_scale:
        f = lo + (hi - lo) * _clamp01(pressure)
        return f, f, f
    if not s.use_random_scale:
        return s.scale_min, s.scale_min, s.scale_min
    if s.random_scale_axis:
        return rng.uniform(lo, hi), rng.uniform(lo, hi), rng.uniform(lo, hi)
    f = rng.uniform(lo, hi)
    return f, f, f


def height(s: BrushSettings, rng: random.Random) -> float:
    if s.use_random_height:
        lo, hi = _ordered(s.z_offset, s.z_offset_max)
        return rng.uniform(lo, hi)
    return s.z_offset


def slope_degrees(normal: Vec) -> float:
    n = _unit(normal)
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(UP, n)))))


def passes_filters(s: BrushSettings, location: Vec, normal: Vec) -> bool:
    if s.use_slope_limit and slope_degrees(normal) > s.slope_limit:
        return False
    return not (s.use_height_limit and (location[2] < s.height_min or location[2] > s.height_max))


def tangent_basis(normal: Vec) -> tuple[Vec, Vec]:
    n = _unit(normal)
    up = UP if abs(_dot(n, UP)) <= 0.999 else (1.0, 0.0, 0.0)
    t1 = _unit(_cross(n, up))
    t2 = _unit(_cross(n, t1))
    return t1, t2


def circle_points(center: Vec, normal: Vec, radius: float, segments: int = 48) -> list[Vec]:
    """The brush ring in LINES order."""
    t1, t2 = tangent_basis(normal)
    points: list[Vec] = []
    prev = None
    for i in range(segments + 1):
        a = math.tau * i / segments
        p = _add(center, _scale(_add(_scale(t1, math.cos(a)), _scale(t2, math.sin(a))), radius))
        if prev is not None:
            points.extend((prev, p))
        prev = p
    return points


def disk_sample(center: Vec, normal: Vec, radius: float, rng: random.Random) -> Vec:
    """A uniform point on the brush disk."""
    t1, t2 = tangent_basis(normal)
    a = rng.uniform(0.0, math.tau)
    r = radius * math.sqrt(rng.random())
    return _add(center, _scale(_add(_scale(t1, math.cos(a)), _scale(t2, math.sin(a))), r))


def instance_radius(dimensions: Vec, scale: Vec) -> float:
    return math.sqrt(_dot(dimensions, dimensions)) * 0.5 * max(scale)


def grid_cell(s: BrushSettings, source_dimensions: list[Vec]) -> float:
    """The spacing grid's cell: as large as the largest spacing any two copies can ask for."""
    max_r = max((math.sqrt(_dot(d, d)) * 0.5 * s.scale_max for d in source_dimensions), default=0.0)
    factor = max(s.overlap_factor, 1.0)
    min_dist = max(s.min_dist, s.min_dist_max) if s.use_random_min_dist else s.min_dist
    return max(min_dist, max_r * 2.0 * factor, 1e-4)


class SpacingGrid:
    """Accepts a point unless it falls within the spacing of one already accepted."""

    def __init__(self, cell: float):
        self.cell = cell
        self.cells: dict[tuple[int, int, int], list[tuple[Vec, float]]] = {}

    def accept(self, location: Vec, radius: float, s: BrushSettings, rng: random.Random) -> bool:
        if s.use_random_min_dist:
            lo, hi = _ordered(s.min_dist, s.min_dist_max)
            md = rng.uniform(lo, hi)
        else:
            md = s.min_dist
        if md <= 0 and not s.avoid_overlap:
            return True
        key = tuple(int(c // self.cell) for c in location)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for point, other in self.cells.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        sep = md
                        if s.avoid_overlap:
                            sep = max(sep, (radius + other) * s.overlap_factor)
                        d = (point[0] - location[0], point[1] - location[1], point[2] - location[2])
                        if math.sqrt(_dot(d, d)) < sep:
                            return False
        self.cells.setdefault(key, []).append((location, radius))
        return True


def instance_rotation(s: BrushSettings, normal: Vec, rng: random.Random) -> Matrix3:
    """Up along the normal (if aligned), a random turn about it, then a random tilt off it."""
    align = (
        rotation_between(UP, normal)
        if s.align_normal
        else ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )
    angle = rng.uniform(0.0, math.tau) if s.random_rotation else 0.0
    rotation = _matmul(align, axis_angle(UP, angle))
    if s.tilt_max > 0.0:
        tilt = math.radians(rng.uniform(0.0, s.tilt_max))
        ta = rng.uniform(0.0, math.tau)
        t1, t2 = tangent_basis(normal)
        tilt_axis = _add(_scale(t1, math.cos(ta)), _scale(t2, math.sin(ta)))
        rotation = _matmul(axis_angle(tilt_axis, tilt), rotation)
    return rotation


def pick_weighted(weights: list[float], rng: random.Random) -> int:
    """The index of a source by weight; all-zero weights count as equal."""
    weights = [max(0.0, w) for w in weights]
    if sum(weights) <= 0:
        weights = [1.0] * len(weights)
    return rng.choices(range(len(weights)), weights=weights, k=1)[0]


def mask_value(pixels, width: int, height_px: int, u: float, v: float, *, invert: bool) -> float:
    """The density mask's luminance at UV (u, v), wrapping; RGBA floats row by row from the bottom."""
    x = int((u % 1.0) * width) % width
    y = int((v % 1.0) * height_px) % height_px
    index = (y * width + x) * 4
    r, g, b = pixels[index], pixels[index + 1], pixels[index + 2]
    value = 0.2126 * r + 0.7152 * g + 0.0722 * b
    if invert:
        value = 1.0 - value
    return max(0.0, min(1.0, value))


def radius_after_key(radius: float, key: str) -> float:
    """[ shrinks the brush, ] grows it."""
    return max(0.001, radius * (0.85 if key == "LEFT_BRACKET" else 1.18))


def radius_after_wheel(radius: float, up: bool) -> float:
    return max(0.001, radius * (1.12 if up else 0.88))


def hud_keys(*, alt_picks: bool) -> str:
    keys = ["拖拽 散布", "Ctrl 擦除"]
    if alt_picks:
        keys += ["Alt+点击 换源", "Shift+Alt+点击 加/减源", "Alt+拖拽 替换已散布的物体"]
    keys += ["P 拾取", "[ / ] 笔刷大小", "Esc 退出"]
    return "  ·  ".join(keys)


def pick_caption(hit: str, sources: tuple[str, ...], *, extend: bool) -> str:
    if not hit:
        return "请指向一个物体"
    if not extend:
        return f"把散布源换成「{hit}」"
    if hit in sources:
        return f"移除散布源「{hit}」"
    return f"追加散布源「{hit}」"
