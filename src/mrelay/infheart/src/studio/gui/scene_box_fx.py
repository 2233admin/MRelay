"""Boxes and boards drawn in 3D over the viewport: edges, corner brackets and a working effect.

Shared by the generation placeholder (a box where a generating model or splat will land, an upright board where a
generating picture or clip will) and local recognition (the scan through a model and the boxes on the parts it
found). Projection lives with the caller, which passes the shape's corners already on screen (a box's eight in
Blender's ``bound_box`` order, a board's four from its bottom left, counterclockwise), ``None`` for a corner behind
the view. Everything else here is arithmetic and ImGui drawing, so the geometry can be tested without Blender.

Box corner ``index`` follows Blender's ``bound_box``: bit 0 is the far side on Z, bit 1 on Y, bit 2 on X
(0 = (-x, -y, -z), 1 = (-x, -y, +z), 2 = (-x, +y, +z), 3 = (-x, +y, -z), 4 = (+x, -y, -z), ...).

The working effects (``EFFECTS``) are what a placeholder shows while its generation runs:

* ``sweep`` (the default): a soft band of light sweeps across the shape at a slant and lights the edges it
  crosses; a faint tint fills the box up to its progress.
* ``holo``: horizontal scan lines climb the sides, which flicker a little; the edges split into cyan and magenta.
* ``gather``: points of light fly in from around the shape and settle on it; more arrive as progress grows.
* ``wire``: the outline is drawn stroke by stroke as far as the progress, with a bright pen tip.
* ``voxel``: small cubes (tiles on a board) fill the shape layer by layer as far as the progress.
* ``breath``: the edges glow softly, brightening and dimming: the quietest.
* ``solid``: the earlier solid scan plane moving up and down.

``random`` picks one of these per placeholder (``effect_for``), the same one for the placeholder's whole life.
Every effect stands still under reduced motion: the shape and its progress only.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from math import cos, exp, floor, hypot, isfinite, sin, tau
import random
from zlib import crc32

from slimgui import imgui

Point = tuple[float, float]
Vec3 = tuple[float, float, float]
Color = tuple[float, float, float, float]
Corners = tuple[Point | None, ...]

# Blender's bound_box corners, as (x, y, z) signs: the order its eight corners come in.
BOX_SIGNS: tuple[tuple[int, int, int], ...] = (
    (-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (1, -1, -1), (1, -1, 1), (1, 1, 1), (1, 1, -1))
# The twelve edges between those corners.
EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
# The four corners of each horizontal (Z) level, bottom then top, in order around the box.
LEVELS: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] = ((0, 4, 7, 3), (1, 5, 6, 2))
# The six faces of a box: bottom, top, then the sides; each wound counterclockwise seen from outside, so a face
# turned toward the viewer runs clockwise on screen (ImGui's Y points down) and one turned away does not.
FACES: tuple[tuple[int, int, int, int], ...] = (
    (0, 3, 7, 4), (1, 5, 6, 2), (0, 4, 5, 1), (3, 2, 6, 7), (0, 1, 2, 3), (4, 7, 6, 5))
# The four upright faces of a box, each from its bottom left going round, bottom edge first.
SIDES: tuple[tuple[int, int, int, int], ...] = ((0, 4, 5, 1), (4, 7, 6, 5), (7, 3, 2, 6), (3, 0, 1, 2))
# A board's four corners: bottom left, bottom right, top right, top left; its edges go around them.
BOARD_EDGES: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3), (3, 0))
# The order the "wire" effect draws a box's edges in: the bottom, the four uprights, then the top.
WIRE_ORDER: tuple[tuple[int, int], ...] = (
    (0, 4), (4, 7), (7, 3), (3, 0), (0, 1), (4, 5), (7, 6), (3, 2), (1, 5), (5, 6), (6, 2), (2, 1))
BOARD_WIRE_ORDER: tuple[tuple[int, int], ...] = ((0, 1), (0, 3), (1, 2), (3, 2))
# A corner bracket covers this fraction of each edge from the corner.
BRACKET = .22

# The placeholder effects, the default first; "random" picks one of them per placeholder.
EFFECTS: tuple[str, ...] = ("sweep", "holo", "gather", "wire", "voxel", "breath", "solid")
DEFAULT_EFFECT = "sweep"
RANDOM_EFFECT = "random"
EFFECT_CHOICES: tuple[str, ...] = EFFECTS + (RANDOM_EFFECT,)

# How long one sweep crosses the shape, and the whole cycle with its pause (seconds).
SWEEP_CROSS = 1.5
SWEEP_PERIOD = 2.6
# The sweep band: its width as a share of the shape, its slices and its peak brightness.
SWEEP_WIDTH = .2
SWEEP_SLICES = 9
SWEEP_PEAK = .3
# Points of light the "gather" effect brings in, and the cubes the "voxel" effect stacks (per side).
GATHER_POINTS = 120
VOXEL_SIDE = 4


@dataclass(frozen=True)
class SceneBoxStyle:
    """How a box draws: its color, how strong its edges and fill are, brackets, and a scan plane at ``scan``
    (0 = bottom, 1 = top; negative for none)."""

    color: Color
    edge_alpha: float = .55
    fill_alpha: float = .0
    width: float = 1.4
    brackets: bool = True
    scan: float = -1.


@dataclass(frozen=True)
class EffectFrame:
    """One frame of a working effect: which one, how far the work is (0–1), the time (seconds) and the
    shape's seed (so each placeholder's points and cubes stay put); ``still`` under reduced motion."""

    effect: str
    progress: float
    now: float
    seed: int = 0
    still: bool = False


def effect_for(choice: str, identifier: str) -> str:
    """The effect a placeholder shows: the chosen one, or one picked from the placeholder's id for "random"
    (the same id always gets the same effect, so it never changes while the placeholder lives)."""
    if choice in EFFECTS:
        return choice
    if choice == RANDOM_EFFECT:
        return EFFECTS[crc32(identifier.encode("utf-8")) % len(EFFECTS)]
    return DEFAULT_EFFECT


def box_corners(center: Vec3, half: Vec3) -> tuple[Vec3, ...]:
    """The eight corners of an axis-aligned box, in ``bound_box`` order."""
    return tuple((center[0] + sx * half[0], center[1] + sy * half[1], center[2] + sz * half[2])
                 for sx, sy, sz in BOX_SIGNS)


# A box fitted to surface points keeps the points between these quantiles on every axis, so a stray point (a ray
# that slipped past an edge onto the back of a model) does not stretch it, and grows by this fraction on each side.
FIT_TRIM = .08
FIT_PAD = .06


def fit_box(points: list[Vec3] | tuple[Vec3, ...]) -> tuple[list[float], list[float]] | None:
    """An axis-aligned box (centre, half size) around points, trimmed of outliers; None for fewer than four or
    for points that all coincide. A flat set (a decal, a panel) still gets a thin box."""
    if len(points) < 4:
        return None
    lows, highs = [], []
    for axis in range(3):
        values = sorted(point[axis] for point in points)
        cut = int(len(values) * FIT_TRIM)
        kept = values[cut:len(values) - cut] or values
        lows.append(kept[0])
        highs.append(kept[-1])
    span = max(high - low for low, high in zip(lows, highs))
    if span <= 1e-9:
        return None
    floor = span * .04
    centre, half = [], []
    for low, high in zip(lows, highs):
        size = max(high - low, floor)
        centre.append(round((low + high) * .5, 6))
        half.append(round(size * .5 * (1. + 2. * FIT_PAD), 6))
    return centre, half


def scan_phase(now: float, period: float, offset: float = 0.) -> float:
    """Where a scan plane is, 0 (bottom) to 1 (top) and back, eased at the turns, ``period`` seconds a cycle."""
    if period <= 0:
        return .5
    t = ((now + offset) / period) % 1.
    t = t * 2. if t < .5 else 2. - t * 2.
    return t * t * (3. - 2. * t)


def sweep_phase(now: float) -> float | None:
    """Where the sweep band is, 0 (before the shape) to 1 (past it), eased; None during the pause between."""
    t = (now % SWEEP_PERIOD) / SWEEP_CROSS
    if t > 1.:
        return None
    return 2. * t * t if t < .5 else 1. - (-2. * t + 2.) ** 2 * .5


def level_points(corners: Corners, level: float) -> tuple[Point, ...] | None:
    """The four on-screen corners of the box's horizontal cut at ``level`` (0 bottom, 1 top), or None when a
    corner is behind the view."""
    if len(corners) != 8:
        return None
    points = []
    for low, high in zip(LEVELS[0], LEVELS[1]):
        a, b = corners[low], corners[high]
        if a is None or b is None:
            return None
        points.append((a[0] + (b[0] - a[0]) * level, a[1] + (b[1] - a[1]) * level))
    return tuple(points)


def screen_bounds(corners: Corners) -> tuple[float, float, float, float] | None:
    """The on-screen rectangle (x0, y0, x1, y1) around the visible corners; None when none is visible."""
    visible = [point for point in corners if point is not None]
    if not visible:
        return None
    xs, ys = [point[0] for point in visible], [point[1] for point in visible]
    return min(xs), min(ys), max(xs), max(ys)


def top_center(corners: Corners) -> Point | None:
    """The middle of the shape's top on screen (where a label sits), or None."""
    if len(corners) == 4:
        top = corners[2], corners[3]
        if top[0] is None or top[1] is None:
            return None
        return (top[0][0] + top[1][0]) * .5, min(top[0][1], top[1][1])
    points = level_points(corners, 1.)
    if points is None:
        return None
    return sum(point[0] for point in points) * .25, min(point[1] for point in points)


# ---------------------------------------------------------------------------- 2D helpers

def _alpha(color: Color, alpha: float) -> Color:
    return color[0], color[1], color[2], color[3] * max(0., min(1., alpha))


def _whiter(color: Color, share: float) -> Color:
    return (color[0] + (1. - color[0]) * share, color[1] + (1. - color[1]) * share,
            color[2] + (1. - color[2]) * share, color[3])


def _lerp(a: Point, b: Point, t: float) -> Point:
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def _dot(point: Point, axis: Point) -> float:
    return point[0] * axis[0] + point[1] * axis[1]


def clip_band(polygon: tuple[Point, ...], axis: Point, low: float, high: float) -> tuple[Point, ...]:
    """The part of a convex on-screen polygon whose projection on ``axis`` lies between ``low`` and ``high``."""
    def cut(points: list[Point], inside: Callable[[Point], float]) -> list[Point]:
        result: list[Point] = []
        for index, a in enumerate(points):
            b = points[(index + 1) % len(points)]
            da, db = inside(a), inside(b)
            if da >= 0:
                result.append(a)
            if (da >= 0) != (db >= 0):
                result.append(_lerp(a, b, da / (da - db)))
        return result

    kept = cut(list(polygon), lambda point: _dot(point, axis) - low)
    if len(kept) >= 3:
        kept = cut(kept, lambda point: high - _dot(point, axis))
    return tuple(kept) if len(kept) >= 3 else ()


def _area(points: tuple[Point, ...]) -> float:
    """Twice the signed area of a polygon on screen; below zero when it runs clockwise (ImGui's Y points down)."""
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))


def _front(corners: Corners, faces: tuple[tuple[int, ...], ...]) -> tuple[tuple[Point, ...], ...]:
    """The faces turned toward the viewer, on screen; a face with a corner behind the view is left out."""
    result = []
    for face in faces:
        points = tuple(corners[index] for index in face)
        if all(point is not None for point in points) and _area(points) < 0:
            result.append(points)
    return tuple(result)


def _faces(corners: Corners) -> tuple[tuple[Point, ...], ...]:
    """The shape's faces on screen that face the viewer: up to three of a box, a board's one (both sides)."""
    if len(corners) == 4:
        return (tuple(corners),) if all(point is not None for point in corners) else ()
    return _front(corners, FACES)


def _edges(corners: Corners) -> tuple[tuple[Point, Point], ...]:
    pairs = BOARD_EDGES if len(corners) == 4 else EDGES
    return tuple((corners[a], corners[b]) for a, b in pairs if corners[a] is not None and corners[b] is not None)


def _sides(corners: Corners) -> tuple[tuple[Point, ...], ...]:
    """The upright faces that face the viewer (a board is one)."""
    if len(corners) == 4:
        return _faces(corners)
    return _front(corners, SIDES)


def _height_axis(corners: Corners) -> tuple[Point, float, float] | None:
    """The shape's up direction on screen (unit) and where its bottom and top lie along it."""
    if len(corners) == 4:
        bottom, top = corners[0:2], corners[2:4]
    else:
        bottom = tuple(corners[index] for index in LEVELS[0])
        top = tuple(corners[index] for index in LEVELS[1])
    if any(point is None for point in bottom + top):
        return None
    low = (sum(point[0] for point in bottom) / len(bottom), sum(point[1] for point in bottom) / len(bottom))
    high = (sum(point[0] for point in top) / len(top), sum(point[1] for point in top) / len(top))
    dx, dy = high[0] - low[0], high[1] - low[1]
    length = (dx * dx + dy * dy) ** .5
    if length < 1e-6:
        return None
    axis = (dx / length, dy / length)
    return axis, _dot(low, axis), _dot(high, axis)


def _stroke(dl: imgui.DrawList, a: Point, b: Point, color: Color, width: float) -> None:
    dl.add_line(a, b, imgui.get_color_u32(color), width)


def _fill(dl: imgui.DrawList, points: tuple[Point, ...], color: Color) -> None:
    if len(points) >= 3:
        dl.add_convex_poly_filled(points, imgui.get_color_u32(color))


# ---------------------------------------------------------------------------- outline and brackets

def draw_outline(dl: imgui.DrawList, corners: Corners, color: Color, *, unit: float, edge_alpha: float = .5,
                 width: float = 1.3, brackets: bool = True) -> bool:
    """The shape's edges and its corner brackets; False when it is behind the view."""
    if len(corners) not in {4, 8} or all(point is None for point in corners):
        return False
    # Hundreds of placeholders each draw a box a frame: its two colours are made once, its 36 lines drawn directly.
    add_line = dl.add_line
    edges = _edges(corners)
    faint, thin = imgui.get_color_u32(_alpha(color, edge_alpha)), width * unit
    for a, b in edges:
        add_line(a, b, faint, thin)
    if brackets:
        strong, thick = imgui.get_color_u32(_alpha(color, 1.)), 3. * unit
        if len(corners) == 8:
            for a, b in edges:
                dx, dy = (b[0] - a[0]) * BRACKET, (b[1] - a[1]) * BRACKET
                add_line(a, (a[0] + dx, a[1] + dy), strong, thick)
                add_line(b, (b[0] - dx, b[1] - dy), strong, thick)
        else:
            for index, corner in enumerate(corners):
                for other in (corners[(index + 1) % 4], corners[(index + 3) % 4]):
                    if corner is not None and other is not None:
                        add_line(corner, _lerp(corner, other, BRACKET * .7), strong, thick)
    return True


def draw_scene_box(dl: imgui.DrawList, corners: Corners, style: SceneBoxStyle, *, unit: float) -> bool:
    """Draw the box from its projected corners; False when it is behind the view and nothing was drawn."""
    if len(corners) != 8 or all(point is None for point in corners):
        return False
    color = style.color
    if style.fill_alpha > 0:
        for level in (0., 1.):
            points = level_points(corners, level)
            if points is not None:
                _fill(dl, points, _alpha(color, style.fill_alpha))
    draw_outline(dl, corners, color, unit=unit, edge_alpha=style.edge_alpha, width=style.width,
                 brackets=style.brackets)
    if style.scan >= 0:
        points = level_points(corners, max(0., min(1., style.scan)))
        if points is not None:
            _fill(dl, points, _alpha(color, .22))
            dl.add_polyline(points, imgui.get_color_u32(_alpha(color, .95)), imgui.DrawFlags.CLOSED, 2. * unit)
    return True


# ---------------------------------------------------------------------------- the working effects

def draw_effect(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame, *, unit: float) -> bool:
    """A placeholder's working effect over its shape (the outline is drawn separately); False when the shape is
    behind the view. Reduced motion keeps every effect still: its progress, no movement."""
    if len(corners) not in {4, 8} or all(point is None for point in corners):
        return False
    _DRAWERS.get(frame.effect, _sweep)(dl, corners, color, frame, unit)
    return True


def _progress_tint(dl: imgui.DrawList, corners: Corners, color: Color, progress: float, alpha: float) -> None:
    """The sides filled from the bottom up to ``progress``: how far the work is, at a glance."""
    axis = _height_axis(corners)
    if axis is None:
        return
    direction, low, high = axis
    level = low + (high - low) * max(0., min(1., progress))
    for side in _sides(corners):
        _fill(dl, clip_band(side, direction, low - 1., level), _alpha(color, alpha))


def _sweep(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame, unit: float) -> None:
    for face in _faces(corners):
        _fill(dl, face, _alpha(color, .04))
    _progress_tint(dl, corners, color, frame.progress, .07)
    phase = .5 if frame.still else sweep_phase(frame.now)
    if phase is None:
        return
    visible = [point for point in corners if point is not None]
    # The band runs across the shape at a slant, from the lower left to the upper right on screen.
    axis = (.6, -.8)
    spread = [_dot(point, axis) for point in visible]
    low, high = min(spread), max(spread)
    width = max(4. * unit, (high - low) * SWEEP_WIDTH)
    centre = low - width + (high - low + 2. * width) * phase
    glow = _whiter(color, .6)
    peak = SWEEP_PEAK * (.35 if frame.still else 1.)
    for face in _faces(corners):
        for index in range(SWEEP_SLICES):
            start = -width + 2. * width * index / SWEEP_SLICES
            middle = (start + width / SWEEP_SLICES) / width
            band = clip_band(face, axis, centre + start, centre + start + 2. * width / SWEEP_SLICES)
            _fill(dl, band, _alpha(glow, peak * exp(-middle * middle * 3.5)))
    if frame.still:
        return
    # Edges flash where the band crosses them.
    for a, b in _edges(corners):
        da, db = _dot(a, axis), _dot(b, axis)
        if abs(db - da) < 1e-6:
            if abs(da - centre) > width * .5:
                continue
            t0, t1 = 0., 1.
        else:
            t0, t1 = sorted(((centre - width * .5 - da) / (db - da), (centre + width * .5 - da) / (db - da)))
            t0, t1 = max(0., t0), min(1., t1)
            if t0 >= t1:
                continue
        start, end = _lerp(a, b, t0), _lerp(a, b, t1)
        _stroke(dl, start, end, _alpha(glow, .25), 6. * unit)
        _stroke(dl, start, end, (1., 1., 1., .9 * color[3]), 1.8 * unit)


def _holo(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame, unit: float) -> None:
    flicker = 1. if frame.still else max(.35, min(1., .84 + .12 * sin(frame.now * 21.) * sin(frame.now * 6.7)
                                                 - (.4 if sin(frame.now * 1.9 + frame.seed) > .985 else 0.)))
    axis = _height_axis(corners)
    if axis is None:
        return
    direction, low, high = axis
    sides = _sides(corners)
    for index in range(6):
        a, b = low + (high - low) * index / 6., low + (high - low) * (index + 1) / 6.
        for side in sides:
            _fill(dl, clip_band(side, direction, a, b), _alpha(color, (.13 - .018 * index) * flicker))
    gap = (high - low) / 9.
    offset = gap * .5 if frame.still else (frame.now * .3 * (high - low)) % gap
    line = _whiter(color, .5)
    level = low + offset
    while level < high:
        for side in sides:
            cut = clip_band(side, direction, level - .5 * unit, level + .5 * unit)
            if cut:
                _fill(dl, cut, _alpha(line, .45 * flicker))
        level += gap
    _holo_edges(dl, corners, color, flicker, unit)


def _holo_edges(dl: imgui.DrawList, corners: Corners, color: Color, flicker: float, unit: float) -> None:
    """The holo's edges, split into cyan and magenta."""
    split = 1.4 * unit
    for a, b in _edges(corners):
        _stroke(dl, (a[0] - split, a[1]), (b[0] - split, b[1]), (.133, .827, .933, .45 * flicker * color[3]),
                1.3 * unit)
        _stroke(dl, (a[0] + split, a[1]), (b[0] + split, b[1]), (.957, .447, .714, .45 * flicker * color[3]),
                1.3 * unit)


def _shape_point(corners: Corners, u: float, v: float, w: float) -> Point:
    """A point inside the shape on screen from coordinates 0–1: across (``u``), up (``v``) and, in a box, deep
    (``w``). Every corner must be on screen."""
    if len(corners) == 4:
        a, b, c, d = corners
        bottom = (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
        top = (d[0] + (c[0] - d[0]) * u, d[1] + (c[1] - d[1]) * u)
        return bottom[0] + (top[0] - bottom[0]) * v, bottom[1] + (top[1] - bottom[1]) * v
    c = corners
    # Along X first (corners 0→4, 1→5, 2→6, 3→7), then Y (near → far), then up.
    x0 = (c[0][0] + (c[4][0] - c[0][0]) * u, c[0][1] + (c[4][1] - c[0][1]) * u)
    x1 = (c[1][0] + (c[5][0] - c[1][0]) * u, c[1][1] + (c[5][1] - c[1][1]) * u)
    x2 = (c[2][0] + (c[6][0] - c[2][0]) * u, c[2][1] + (c[6][1] - c[2][1]) * u)
    x3 = (c[3][0] + (c[7][0] - c[3][0]) * u, c[3][1] + (c[7][1] - c[3][1]) * u)
    low = (x0[0] + (x3[0] - x0[0]) * w, x0[1] + (x3[1] - x0[1]) * w)
    high = (x1[0] + (x2[0] - x1[0]) * w, x1[1] + (x2[1] - x1[1]) * w)
    return low[0] + (high[0] - low[0]) * v, low[1] + (high[1] - low[1]) * v


@lru_cache(maxsize=64)
def _particles(seed: int) -> tuple[tuple[float, float, float, float, float, float], ...]:
    """Where each point of light of a "gather" placeholder settles (u, v, w toward the middle), the direction and
    reach it comes from, and its twinkle: fixed per seed, so the points stay put frame to frame."""
    rng = random.Random(seed or 7)
    return tuple((sum(rng.random() for _ in range(3)) / 3., sum(rng.random() for _ in range(3)) / 3.,
                  sum(rng.random() for _ in range(3)) / 3., rng.random() * tau, .6 + rng.random() * .9,
                  rng.random() * tau) for _point in range(GATHER_POINTS))


@lru_cache(maxsize=64)
def _cubes(seed: int, board: bool) -> tuple[tuple[int, int, int], ...]:
    """The order the "voxel" effect fills its cells in: layer by layer from the bottom, shuffled within a layer
    (a board's tiles all at once, shuffled); fixed per seed."""
    rng = random.Random(seed or 3)
    if board:
        tiles = [(column, row, 0) for row in range(10) for column in range(8)]
        rng.shuffle(tiles)
        return tuple(tiles)
    cells: list[tuple[int, int, int]] = []
    for layer in range(VOXEL_SIDE):
        level = [(x, layer, z) for x in range(VOXEL_SIDE) for z in range(VOXEL_SIDE)]
        rng.shuffle(level)
        cells += level
    return tuple(cells)


def _gather(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame, unit: float) -> None:
    bounds = screen_bounds(corners)
    if bounds is None or any(point is None for point in corners):
        return
    size = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    landed = int(GATHER_POINTS * max(0., min(1., frame.progress)))
    glow = _whiter(color, .55)
    for index, (u, v, w, angle, reach, twinkle) in enumerate(_particles(frame.seed)):
        if index < landed:
            # A point that has landed stays, twinkling.
            travel, strength = 1., 1.
        elif not frame.still and index % 12 == 0:
            # A few points are always on their way in.
            travel, strength = ((frame.now * .45 + twinkle / tau) % 1.) ** .5, .6
        else:
            continue
        target = _shape_point(corners, u, v, w)
        away = reach * size * (1. - travel)
        point = (target[0] + cos(angle) * away, target[1] - abs(sin(angle)) * away)
        shine = strength * (1. if frame.still else .7 + .3 * sin(frame.now * 3. + twinkle))
        dl.add_circle_filled(point, 4.2 * unit, imgui.get_color_u32(_alpha(color, .16 * shine)), 10)
        dl.add_circle_filled(point, 1.6 * unit, imgui.get_color_u32(_alpha(glow, .95 * shine)), 8)


def _wire(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame, unit: float) -> None:
    head = _wire_strokes(dl, corners, color, frame, unit)
    axis = _height_axis(corners)
    if axis is not None:
        direction, low, high = axis
        level = low + (high - low) * max(0., min(1., frame.progress))
        for side in _sides(corners):
            for step in (1, 2, 3):
                at = low + (high - low) * step / 4.
                if at > level:
                    break
                cut = clip_band(side, direction, at - .5 * unit, at + .5 * unit)
                _fill(dl, cut, _alpha(color, .35))
    _wire_head(dl, head, color, frame, unit)


def _wire_strokes(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame,
                  unit: float) -> Point | None:
    """The wire's strokes as far as the progress; where the pen is, None when every stroke is done."""
    order = BOARD_WIRE_ORDER if len(corners) == 4 else WIRE_ORDER
    strokes = [(corners[a], corners[b]) for a, b in order if corners[a] is not None and corners[b] is not None]
    lengths = [((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** .5 for a, b in strokes]
    remaining = (.1 + .9 * max(0., min(1., frame.progress))) * sum(lengths)
    head = None
    for (a, b), length in zip(strokes, lengths):
        if remaining <= 0:
            break
        share = min(1., remaining / length) if length > 1e-6 else 1.
        end = _lerp(a, b, share)
        _stroke(dl, a, end, _alpha(color, .95), 1.9 * unit)
        if share < 1.:
            head = end
        remaining -= length
    return head


def _wire_head(dl: imgui.DrawList, head: Point | None, color: Color, frame: EffectFrame, unit: float) -> None:
    if head is not None:
        pulse = .6 if frame.still else .6 + .4 * sin(frame.now * 8.)
        dl.add_circle_filled(head, 9. * unit, imgui.get_color_u32(_alpha(color, .3 * pulse)), 16)
        dl.add_circle_filled(head, 2.6 * unit, imgui.get_color_u32((1., 1., 1., .95 * color[3])), 10)


def _voxel(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame, unit: float) -> None:
    if any(point is None for point in corners):
        return
    progress = max(0., min(1., frame.progress))
    board = len(corners) == 4
    cells = _cubes(frame.seed, board)
    count = int(len(cells) * progress)
    if board:
        margin = .08
        for column, row, _layer in cells[:count]:
            quad = tuple(_shape_point(corners, (column + du) / 8., (row + dv) / 10., 0.)
                         for du, dv in ((margin, margin), (1. - margin, margin), (1. - margin, 1. - margin),
                                        (margin, 1. - margin)))
            _fill(dl, quad, _alpha(color, .2 + .22 * ((column * 7 + row * 3) % 5) / 4.))
        return
    side = float(VOXEL_SIDE)
    for x, layer, z in cells[:count]:
        cube = tuple(_shape_point(corners, (x + (.9 if sx > 0 else .1)) / side, (layer + (.9 if sz > 0 else .1)) / side,
                                  (z + (.9 if sy > 0 else .1)) / side) for sx, sy, sz in BOX_SIGNS)
        for face in _front(cube, FACES):
            _fill(dl, face, _alpha(color, .3))
        for a, b in EDGES:
            _stroke(dl, cube[a], cube[b], _alpha(color, .65), 1. * unit)


def _breath(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame, unit: float) -> None:
    pulse = .6 if frame.still else .5 + .5 * sin(frame.now * 2.2)
    for face in _faces(corners):
        _fill(dl, face, _alpha(color, .03 + .05 * pulse))
    _progress_tint(dl, corners, color, frame.progress, .05)
    for width, alpha in ((10., .06), (5., .13)):
        for a, b in _edges(corners):
            _stroke(dl, a, b, _alpha(color, alpha * (.4 + .6 * pulse)), width * unit)


def _solid(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame, unit: float) -> None:
    for face in _faces(corners):
        _fill(dl, face, _alpha(color, .04))
    _solid_scan(dl, corners, color, frame, unit)


def _solid_scan(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame, unit: float) -> None:
    level = .5 if frame.still else scan_phase(frame.now, 2.2)
    if len(corners) == 8:
        points = level_points(corners, level)
        if points is not None:
            _fill(dl, points, _alpha(color, .22))
            dl.add_polyline(points, imgui.get_color_u32(_alpha(color, .95)), imgui.DrawFlags.CLOSED, 2. * unit)
        return
    a, b, c, d = corners
    if a is not None and b is not None and c is not None and d is not None:
        _stroke(dl, _lerp(a, d, level), _lerp(b, c, level), _alpha(color, .95), 2. * unit)


_DRAWERS: dict[str, Callable[[imgui.DrawList, Corners, Color, EffectFrame, float], None]] = {
    "sweep": _sweep, "holo": _holo, "gather": _gather, "wire": _wire, "voxel": _voxel, "breath": _breath,
    "solid": _solid}


def draw_effect_strokes(dl: imgui.DrawList, corners: Corners, color: Color, frame: EffectFrame, *,
                        unit: float, flicker: float = 1.) -> bool:
    """The strokes of a working effect whose fills the GPU draws (``gui/scene_box_batch.py``): the holo's split
    edges, the wire's pen and the solid scan plane; the other effects need none. False when the shape is behind the
    view."""
    if len(corners) not in {4, 8} or all(point is None for point in corners):
        return False
    if frame.effect == "holo":
        _holo_edges(dl, corners, color, flicker, unit)
    elif frame.effect == "wire":
        _wire_head(dl, _wire_strokes(dl, corners, color, frame, unit), color, frame, unit)
    elif frame.effect == "solid":
        _solid_scan(dl, corners, color, frame, unit)
    return True


def draw_spinner(dl: imgui.DrawList, centre: Point, radius: float, color: Color, now: float, *, unit: float) -> None:
    """A short arc turning around ``centre``: something is still working."""
    start = (now * 4.) % tau
    dl.path_clear()
    dl.path_arc_to(centre, radius, start, start + 2.2, 18)
    dl.path_stroke(imgui.get_color_u32(color), imgui.DrawFlags.NONE, 2. * unit)


# ---------------------------------------------------------------------------- build placeholders

# A build placeholder's light: a bright head with a fading tail running round its edges while its route works.
# A box's run is a closed walk over all twelve edges (the uprights twice): up, across the top, down, across the bottom
# and round again the other way; a board's run goes round its four edges.
COMET_WALK: tuple[int, ...] = (0, 1, 5, 4, 7, 6, 2, 3, 0, 4, 5, 6, 7, 3, 2, 1)
BOARD_COMET_WALK: tuple[int, ...] = (0, 1, 2, 3)
# Edges a second, the tail's length in edges, and how many pieces it fades over.
COMET_SPEED = 2.4
COMET_TAIL = .9
COMET_PIECES = 18
# The quiet solid edges under the light, as a share of the build's colour.
BUILD_EDGE_ALPHA = .55

# Size lines: a checked dimension is green, an unchecked one near white, the extension lines faint.
DIM_GOOD: Color = (.184, .749, .443, 1.)
DIM_LINE: Color = (.91, .91, .957, .85)
DIM_EXTENSION: Color = (.863, .863, .922, .45)


def comet_head(now: float, alive: bool) -> float | None:
    """How far round its walk a build's light is at ``now``, in edges; None while the build waits or stands still."""
    return now * COMET_SPEED if alive else None


def _walk_point(corners: Corners, walk: tuple[int, ...], at: float) -> Point | None:
    count = len(walk)
    at %= count
    step = int(at)
    a, b = corners[walk[step]], corners[walk[(step + 1) % count]]
    if a is None or b is None:
        return None
    return _lerp(a, b, at - step)


def comet_pieces(corners: Corners, head: float) -> tuple[tuple[Point, Point, float], ...]:
    """The light's tail on screen, head first: pieces with their brightness 1 → 0. A piece that crosses a corner of
    the walk is split there, so the tail bends round it; a piece with an end behind the view is left out."""
    walk = COMET_WALK if len(corners) == 8 else BOARD_COMET_WALK
    step = COMET_TAIL / COMET_PIECES
    pieces = []
    for index in range(COMET_PIECES):
        near, far = head - index * step, head - (index + 1) * step
        turn = floor(near)
        spans = ((far, near),) if floor(far) == turn or near == turn else ((far, turn - 1e-6), (turn, near))
        light = 1. - index / COMET_PIECES
        for low, high in spans:
            a, b = _walk_point(corners, walk, low), _walk_point(corners, walk, high)
            if a is not None and b is not None:
                pieces.append((b, a, light))
    return tuple(pieces)


def draw_build_outline(dl: imgui.DrawList, corners: Corners, color: Color, *, unit: float,
                       head: float | None = None) -> bool:
    """A build placeholder's solid edges and, while its route works (``head`` set), a light running round them.
    False when the shape is behind the view."""
    if len(corners) not in {4, 8} or all(point is None for point in corners):
        return False
    add_line = dl.add_line
    quiet, thin = imgui.get_color_u32(_alpha(color, color[3] * BUILD_EDGE_ALPHA)), 1.4 * unit
    for a, b in _edges(corners):
        add_line(a, b, quiet, thin)
    if head is None:
        return True
    for a, b, light in comet_pieces(corners, head):
        add_line(a, b, imgui.get_color_u32(_whiter(_alpha(color, color[3] * light), .75)), (1.2 + 2.2 * light) * unit)
    tip = _walk_point(corners, COMET_WALK if len(corners) == 8 else BOARD_COMET_WALK, head)
    if tip is not None:
        dl.add_circle_filled(tip, 5. * unit, imgui.get_color_u32(_alpha(color, color[3] * .35)), 16)
        dl.add_circle_filled(tip, 2.6 * unit, imgui.get_color_u32((1., 1., 1., color[3])), 12)
    return True


def draw_corner_crosses(dl: imgui.DrawList, corners: Corners, color: Color, *, unit: float,
                        reach: float = 6.) -> bool:
    """CAD crosshairs at a box's four bottom corners: a build placeholder pinned to the floor."""
    if len(corners) != 8:
        return False
    packed, thin, arm = imgui.get_color_u32(color), 1.2 * unit, reach * unit
    add_line, drawn = dl.add_line, False
    for index in (0, 3, 4, 7):
        point = corners[index]
        if point is not None:
            drawn = True
            add_line((point[0] - arm, point[1]), (point[0] + arm, point[1]), packed, thin)
            add_line((point[0], point[1] - arm), (point[0], point[1] + arm), packed, thin)
    return drawn


def _clamp01(value: float) -> float:
    return max(0., min(1., value))


def _mid(a: Point, b: Point) -> Point:
    return (a[0] + b[0]) * .5, (a[1] + b[1]) * .5


def part_corners(corners: Corners, dims: Vec3, low: Vec3, high: Vec3) -> Corners | None:
    """One part's box on screen: ``low``/``high`` in metres from the bottom centre of the placeholder, along its
    own axes. None unless the whole placeholder is on screen and its size is known."""
    if len(corners) != 8 or any(point is None for point in corners) or min(dims) <= 0.:
        return None
    result = []
    for sign_x, sign_y, sign_z in BOX_SIGNS:
        u = _clamp01((high[0] if sign_x > 0 else low[0]) / dims[0] + .5)
        v = _clamp01((high[2] if sign_z > 0 else low[2]) / dims[2])
        w = _clamp01((high[1] if sign_y > 0 else low[1]) / dims[1] + .5)
        result.append(_shape_point(corners, u, v, w))
    return tuple(result)


def draw_part_ghost(dl: imgui.DrawList, part: Corners, color: Color, *, flash: float, unit: float) -> bool:
    """A part of a draft: its visible faces filled and its edges lit, brighter while it just arrived (``flash``
    runs 1 → 0 over about 0.65 s). False when the part is behind the view."""
    if len(part) != 8 or any(point is None for point in part):
        return False
    light = max(0., min(1., flash))
    for face in _front(part, FACES):
        _fill(dl, face, _alpha(color, .07 + .25 * light))
    edge, thick = _alpha(color, .5 + .5 * light), (1. + 1.4 * light) * unit
    for a, b in _edges(part):
        _stroke(dl, a, b, edge, thick)
    return True


@dataclass(frozen=True)
class DimensionLine:
    """One size label: the edge it measures (``start``–``end``), its own ends pushed out by the offset (``a``–``b``)
    and its text; ``ok`` is a checked dimension."""
    start: Point
    end: Point
    a: Point
    b: Point
    label: str
    ok: bool


def _mm(value: float) -> str:
    return f"{round(value * 1000)} mm"


def _outward(centre: Point, point: Point) -> Point:
    dx, dy = point[0] - centre[0], point[1] - centre[1]
    length = hypot(dx, dy)
    return (dx / length, dy / length) if length > 1e-6 else (0., 1.)


def dimension_lines(corners: Corners, dims: Vec3, *, offset: float = 17.,
                    checked: bool = False) -> tuple[DimensionLine, ...]:
    """A build placeholder's three size lines on screen: width along the front bottom X edge, depth along the
    right bottom Y edge and height along the left upright, each pushed outward; empty unless fully on screen."""
    if len(corners) != 8 or any(point is None for point in corners) or min(dims) <= 0.:
        return ()
    points = corners
    centre = (sum(point[0] for point in points) / 8., sum(point[1] for point in points) / 8.)

    def build(a_index: int, b_index: int, value: float, direction: Point) -> DimensionLine:
        start, end = points[a_index], points[b_index]
        dx, dy = direction[0] * offset, direction[1] * offset
        return DimensionLine(start, end, (start[0] + dx, start[1] + dy), (end[0] + dx, end[1] + dy),
                             _mm(value), checked)

    x_edges = ((0, 4), (3, 7))
    pick = max(x_edges, key=lambda pair: (points[pair[0]][1] + points[pair[1]][1]) * .5)
    width = build(*pick, dims[0], _outward(centre, _mid(points[pick[0]], points[pick[1]])))
    y_edges = ((0, 3), (4, 7))
    pick = max(y_edges, key=lambda pair: (points[pair[0]][0] + points[pair[1]][0]) * .5)
    depth = build(*pick, dims[1], _outward(centre, _mid(points[pick[0]], points[pick[1]])))
    up_edges = ((0, 1), (3, 2), (4, 5), (7, 6))
    pick = min(up_edges, key=lambda pair: (points[pair[0]][0] + points[pair[1]][0]) * .5)
    height = build(*pick, dims[2], _outward(centre, _mid(points[pick[0]], points[pick[1]])))
    return width, depth, height


def draw_dimensions(dl: imgui.DrawList, lines: tuple[DimensionLine, ...], *, unit: float,
                    alpha: float = 1.) -> tuple[tuple[Point, str, bool], ...]:
    """Draw size lines, their extension lines and end ticks; returns each label's anchor (middle of its line), its
    text and whether it was checked, for the caller to plate in place."""
    anchors: list[tuple[Point, str, bool]] = []
    add_line = dl.add_line
    extension, thin, thick, tick = imgui.get_color_u32(_alpha(DIM_EXTENSION, alpha)), 1. * unit, 1.3 * unit, 5. * unit
    for item in lines:
        color = imgui.get_color_u32(_alpha(DIM_GOOD if item.ok else DIM_LINE, alpha))
        dx, dy = item.a[0] - item.start[0], item.a[1] - item.start[1]
        add_line(item.start, (item.start[0] + dx * 1.25, item.start[1] + dy * 1.25), extension, thin)
        dx, dy = item.b[0] - item.end[0], item.b[1] - item.end[1]
        add_line(item.end, (item.end[0] + dx * 1.25, item.end[1] + dy * 1.25), extension, thin)
        add_line(item.a, item.b, color, thick)
        length = hypot(item.b[0] - item.a[0], item.b[1] - item.a[1])
        if length > 1e-6:
            nx, ny = -(item.b[1] - item.a[1]) / length * tick, (item.b[0] - item.a[0]) / length * tick
            for point in (item.a, item.b):
                add_line((point[0] - nx, point[1] - ny), (point[0] + nx, point[1] + ny), color, thick)
        anchors.append((_mid(item.a, item.b), item.label, item.ok))
    return tuple(anchors)


def floor_grid(corners: Corners, dims: Vec3, *, step: float = .1, most: int = 24) -> tuple[tuple[Point, Point], ...]:
    """Lines across a build placeholder's floor every ``step`` metres (coarsened until at most ``most`` each way);
    empty unless the box is fully on screen."""
    if len(corners) != 8 or any(point is None for point in corners) or min(dims) <= 0.:
        return ()
    if not all(isfinite(value) for value in dims):
        return ()
    lines: list[tuple[Point, Point]] = []
    for axis, cross in ((0, 1), (1, 0)):
        face = max(step, dims[axis] / most)
        count = int(dims[axis] / face)
        for index in range(1, count + 1):
            share = index * face / dims[axis]
            if share >= 1.:
                break
            if axis == 0:
                lines.append((_shape_point(corners, share, 0., 0.), _shape_point(corners, share, 0., 1.)))
            else:
                lines.append((_shape_point(corners, 0., 0., share), _shape_point(corners, 1., 0., share)))
    return tuple(lines)


def draw_floor_grid(dl: imgui.DrawList, corners: Corners, dims: Vec3, color: Color, *, unit: float, step: float = .1,
                    alpha: float = .16) -> bool:
    """The floor grid under a build placeholder; False when it is behind the view."""
    lines = floor_grid(corners, dims, step=step)
    if not lines:
        return False
    faint = _alpha(color, alpha)
    for a, b in lines:
        _stroke(dl, a, b, faint, 1. * unit)
    return True


__all__ = ["BOARD_COMET_WALK", "BOARD_EDGES", "BOX_SIGNS", "BRACKET", "BUILD_EDGE_ALPHA", "COMET_PIECES", "COMET_SPEED",
           "COMET_TAIL", "COMET_WALK", "DEFAULT_EFFECT",
           "DIM_EXTENSION", "DIM_GOOD", "DIM_LINE", "DimensionLine", "EDGES", "EFFECTS", "EFFECT_CHOICES", "FACES",
           "FIT_PAD", "FIT_TRIM", "LEVELS", "RANDOM_EFFECT", "SIDES", "EffectFrame", "SceneBoxStyle", "box_corners",
           "clip_band", "comet_head", "comet_pieces", "dimension_lines", "draw_build_outline", "draw_corner_crosses",
           "draw_dimensions", "draw_effect", "draw_effect_strokes", "draw_floor_grid",
           "draw_outline", "draw_part_ghost", "draw_scene_box", "draw_spinner", "effect_for", "fit_box",
           "floor_grid", "level_points", "part_corners", "scan_phase", "screen_bounds", "sweep_phase", "top_center"]
