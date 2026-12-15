# Ported from InfHeartOS src/utils/placement_alignment.py, src/place_tool/op.py, src/utils/move_event.py, src/utils/ground_place.py
# SPDX-License-Identifier: GPL-3.0-only
"""Where a placed object rests, how a drag snaps, and what the pointer caption says. Pure Python.

``AUTO`` follows model surfaces and keeps objects upright on boards and the ground; ``ALWAYS``
follows every surface; ``OFF`` keeps everything upright. A board under the pointer never
swallows an upright object: it stands in front of the board.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .logic import _IDENTITY, Matrix3, Vec, _add, _cross, _dot, _matmul, _scale, _sub

SURFACE_GROUND = "ground"
SURFACE_MODEL = "model"
SURFACE_BOARD = "board"
ALIGN_MODES = ("AUTO", "ALWAYS", "OFF")
UP: Vec = (0.0, 0.0, 1.0)
# Clearance between an upright object and the board it stands in front of.
BOARD_CLEARANCE = 0.01
# A view closer to level than this (the sine of its angle to the ground) slides in an upright plane instead.
LEVEL_SINE = 0.1736
AXES = ("X", "Y", "Z")

# Wheel steps (degrees, and tenths of a unit for the raise): plain, Shift (fine), Alt (coarse).
ANGLE_STEPS = {"normal": 15, "shift": 1, "alt": 45}
OFFSET_STEPS = {"normal": 1.0, "shift": 0.1, "alt": 5.0}


def _length(a: Vec) -> float:
    return math.sqrt(_dot(a, a))


def _normalized(a: Vec, fallback: Vec = UP) -> Vec:
    length = _length(a)
    return _scale(a, 1.0 / length) if length > 1e-12 else fallback


def follows_surface(mode: str, kind: str, *, flipped: bool = False) -> bool:
    """Whether the up axis follows the hit normal; ``flipped`` is the one-drag C toggle."""
    follow = mode == "ALWAYS" or (mode == "AUTO" and kind == SURFACE_MODEL)
    return follow != flipped


def facing_normal(normal: Vec, ray_direction: Vec) -> Vec:
    """The hit face's normal turned toward the viewer (single-sided faces report either side)."""
    normal = _normalized(normal) if _dot(normal, normal) > 1e-12 else UP
    return _scale(normal, -1.0) if _dot(normal, ray_direction) > 0.0 else normal


def half_depth(points, direction: Vec) -> float:
    """Half the extent of ``points`` along ``direction`` (a unit vector)."""
    values = [_dot(point, direction) for point in points]
    return (max(values) - min(values)) * 0.5 if values else 0.0


def slide_normal(view_direction: Vec) -> Vec:
    """The plane a plain drag slides in: the ground, or an upright plane facing the view when nearly level."""
    flat = (view_direction[0], view_direction[1], 0.0)
    if abs(view_direction[2]) >= LEVEL_SINE or _dot(flat, flat) < 1e-12:
        return UP
    return _scale(_normalized(flat), -1.0)


def ray_plane(origin: Vec, direction: Vec, point: Vec, normal: Vec) -> Vec | None:
    """Where the ray meets the plane through ``point``; None along it or behind the view."""
    facing = _dot(direction, normal)
    if abs(facing) < 1e-4:
        return None
    distance = _dot(_sub(point, origin), normal) / facing
    if distance <= 0.0 or distance > 1e5:
        return None
    return _add(origin, _scale(direction, distance))


def ground_point(origin: Vec, direction: Vec) -> Vec | None:
    """Where a pointer ray over empty space meets the ground (Z = 0)."""
    return ray_plane(origin, direction, (0.0, 0.0, 0.0), UP)


@dataclass(frozen=True)
class Rest:
    """``location`` is the anchor point; ``normal`` the up axis; ``push`` moves the object out by its depth."""

    location: Vec
    normal: Vec
    follows: bool
    kind: str
    push: Vec | None = None


def resolve_rest(
    kind: str,
    follows: bool,
    location: Vec,
    normal: Vec,
    ray_direction: Vec,
    *,
    floor: Vec | None = None,
    board_mode: bool = False,
) -> Rest:
    """Resolve where an object rests from one ray hit.

    For an upright object over a board, ``floor`` is the surface point found under the board's front
    (None: the world floor at Z = 0 is used if the board is above it). Board mode keeps the pointer's height.
    """
    front = facing_normal(normal, ray_direction)
    if kind == SURFACE_BOARD and abs(front[2]) > 0.7:
        # A board lying flat is a floor: objects rest on it like on the ground.
        kind = SURFACE_GROUND if not follows else SURFACE_MODEL
    if kind == SURFACE_BOARD and not follows:
        flat = (front[0], front[1], 0.0)
        push = _normalized(flat) if _dot(flat, flat) > 1e-8 else front
        anchor = list(location)
        if not board_mode:
            if floor is not None:
                anchor[2] = floor[2]
            elif anchor[2] > 0.0:
                anchor[2] = 0.0
        return Rest(tuple(anchor), UP, False, kind, push)
    up = front if follows and kind != SURFACE_GROUND else UP
    return Rest(tuple(location), up, follows and kind != SURFACE_GROUND, kind)


def axis_vector(axis: str, invert: bool) -> Vec:
    value = -1.0 if invert else 1.0
    return tuple(value if name == axis else 0.0 for name in AXES)


def axis_angle(axis: Vec, angle: float) -> Matrix3:
    """Rotation by ``angle`` radians about the unit ``axis`` (Rodrigues)."""
    x, y, z = _normalized(axis)
    c, s = math.cos(angle), math.sin(angle)
    t = 1 - c
    return (
        (t * x * x + c, t * x * y - s * z, t * x * z + s * y),
        (t * x * y + s * z, t * y * y + c, t * y * z - s * x),
        (t * x * z - s * y, t * y * z + s * x, t * z * z + c),
    )


def orthogonal(a: Vec) -> Vec:
    """Some unit vector perpendicular to ``a``."""
    helper = (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0)
    return _normalized(_cross(a, helper))


def rotation_between(a: Vec, b: Vec) -> Matrix3:
    """The shortest-arc rotation taking direction ``a`` onto ``b``; a half turn about a perpendicular if opposite."""
    a, b = _normalized(a), _normalized(b)
    cos = max(-1.0, min(1.0, _dot(a, b)))
    axis = _cross(a, b)
    if _length(axis) < 1e-9:
        return _IDENTITY if cos > 0 else axis_angle(orthogonal(a), math.pi)
    return axis_angle(axis, math.acos(cos))


def transpose(m: Matrix3) -> Matrix3:
    return tuple(tuple(m[r][c] for r in range(3)) for c in range(3))


def apply(m: Matrix3, v: Vec) -> Vec:
    return tuple(_dot(row, v) for row in m)


def up_frame(axis: str, invert: bool, normal: Vec, turn: float) -> Matrix3:
    """Rotation that stands the object's up axis on ``normal`` and turns it ``turn`` radians about it."""
    up = axis_vector(axis, invert)
    align = rotation_between(up, normal)
    return _matmul(axis_angle(apply(align, up), turn), align)


def current_yaw(rotation: Matrix3, axis: str, invert: bool) -> float:
    """The turn of ``rotation`` about its up axis, measured the way ``up_frame`` applies it."""
    up = axis_vector(axis, invert)
    align = rotation_between(up, apply(rotation, up))
    residual = _matmul(transpose(align), rotation)
    start = orthogonal(up)
    turned = apply(residual, start)
    return math.atan2(_dot(up, _cross(start, turned)), _dot(start, turned))


def quantize_object_scale(value: float, base_decimals: int = 3, max_decimals: int = 12) -> float:
    """Round a scale without turning a tiny one into 0, which would make the matrix singular."""
    if value == 0.0:
        return 0.0
    r = round(value, base_decimals)
    if r != 0.0:
        return r
    d = base_decimals
    while d < max_decimals:
        d += 1
        r = round(value, d)
        if r != 0.0:
            return r
    return value


class Snapper:
    """The running total of a rotate or scale drag; Ctrl snaps the total to whole steps.

    ``amount`` is the total shown beside the pointer: radians for a turn, a factor for a scale.
    """

    def __init__(self, initial: float):
        self.amount = initial
        self.raw = initial

    def step(self, change: float, *, snap: bool, step: float, scale: bool) -> float:
        """The change to apply for this event: the pointer's, or with ``snap`` what reaches the nearest step."""
        if scale:
            self.raw *= change
            target = max(step, round(self.raw / step) * step) if snap else self.raw
            applied = target / self.amount if abs(self.amount) > 1e-9 else 1.0
        else:
            self.raw += change
            target = round(self.raw / step) * step if snap else self.raw
            applied = target - self.amount
        self.amount = target
        return applied


def snap_quarter_turn(current: float, wheel_up: bool) -> float:
    """Shift+Alt+wheel: the next whole 90° from ``current`` (radians), stepping on if already on one."""
    step = 90.0
    degrees = math.degrees(current)
    grid = round(degrees / step)
    on_grid = math.isclose(degrees, grid * step, rel_tol=0, abs_tol=1e-4)
    if wheel_up:
        new = degrees + step if on_grid else math.ceil(degrees / step) * step
    else:
        new = degrees - step if on_grid else math.floor(degrees / step) * step
    return math.radians(new)


def wheel_step(*, raise_mode: bool, shift: bool, alt: bool, wheel_up: bool, steps=None) -> float:
    """One wheel notch: an angle in radians, or with D held a raise in units (tenths of the step setting)."""
    table = steps or (OFFSET_STEPS if raise_mode else ANGLE_STEPS)
    value = table["shift"] if shift else table["alt"] if alt else table["normal"]
    value = value if wheel_up else -value
    return value * 0.1 if raise_mode else math.radians(value)


def ground_lift(min_z: float | None, ground_z: float = 0.0) -> float:
    """How far to raise a selection whose lowest point is ``min_z`` so it does not sink below the ground."""
    if min_z is None or min_z >= ground_z:
        return 0.0
    return ground_z - min_z


def radial_change(previous: float, current: float, *, fine: bool) -> float:
    """A scale drag's factor for one event: the change of the pointer's distance from the pivot.

    Shift (``fine``) takes the square root, halving the rate in log terms.
    """
    change = current / previous
    return change**0.5 if fine else change


@dataclass(frozen=True)
class Caption:
    title: str
    badge: str = ""
    detail: str = ""


def placement_caption(
    surface: str,
    name: str,
    follows: bool,
    *,
    board_front: bool,
    board_mode: bool,
    flipped: bool,
    rotation: float,
    offset: float,
    above_ground: bool,
) -> Caption:
    """The pointer caption while placing on a surface."""
    if surface == SURFACE_GROUND or not name:
        title = "放到地面"
    elif board_front:
        title = (f"放在「{name}」前面") if board_mode else f"放在「{name}」前的地面上"
    elif follows:
        title = f"贴到「{name}」上" if surface == SURFACE_BOARD else f"贴合到「{name}」"
    else:
        title = f"放到「{name}」上"
    details = []
    if flipped:
        details.append("C：仅本次拖动")
    degrees = round(math.degrees(rotation))
    if degrees:
        details.append(f"已旋转 {degrees}°")
    if abs(offset) > 1e-6:
        details.append(f"抬高 {abs(offset):.2f} 米" if offset > 0 else f"下沉 {abs(offset):.2f} 米")
    if above_ground:
        details.append("不低于地面")
    return Caption(title, "贴合表面" if follows else "保持直立", " · ".join(details))


def move_caption(height: float, turned: float, *, level: bool) -> Caption:
    """The pointer caption of a plain drag: it slides at its height, or facing a nearly level view."""
    details = []
    if height > 0.005:
        details.append(f"离地 {height:.2f} 米")
    degrees = round(math.degrees(turned))
    if degrees:
        details.append(f"已旋转 {degrees}°")
    return Caption("移动", "平行于视图" if level else "保持高度", " · ".join(details))


def move_keys(*, place: bool, magnet: bool) -> str:
    """The status bar's keys of a move drag; Ctrl names what holding it switches to."""
    switch = "移动" if magnet else "放置"
    keys = [f"Ctrl {switch}", "滚轮 旋转", "D+滚轮 抬高"]
    if place:
        keys += ["C 本次贴合反转", "G 不低于地面", "R 复位", "Z 清零抬高"]
    keys += ["Shift 精细", "Alt 加快", "Esc 取消"]
    return "  ·  ".join(keys)


def turn_caption(amount: float) -> str:
    degrees = math.degrees(amount)
    return f"旋转 {degrees:+.0f}°" if round(degrees) else "旋转 0°"


def scale_caption(amount: float) -> str:
    return f"缩放 {round(amount * 100)}%"
