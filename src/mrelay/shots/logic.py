# SPDX-License-Identifier: GPL-3.0-or-later. Migrated from MRelay/production/shots.py.
"""Camera framing, move tracks and cut rules. Pure math: lengths in scene units, angles in radians."""

from __future__ import annotations

import math
from dataclasses import dataclass

MODES = {"static": "定机", "orbit": "环绕", "dolly": "推拉", "truck": "横移"}
MAX_FRAME = 1048574
MIN_RADIUS = 1e-6
STILL_SIDE = 1280


@dataclass(frozen=True)
class Track:
    target: str
    prop: str
    axis: int
    keys: tuple[tuple[int, float], ...]


def shot_range(start: int, frames: int) -> tuple[int, int]:
    end = start + frames - 1
    if end > MAX_FRAME:
        raise ValueError("镜头结束帧超出 Blender 范围")
    return start, end


def shot_title(mode: str, start: int) -> str:
    return f"{MODES[mode]} · {start:04d}"


def check_radius(radius: float) -> None:
    if radius < MIN_RADIUS:
        raise ValueError("选中主体的尺寸过小")


def half_slope(x: float, y: float, z: float) -> float:
    return min(abs(x), abs(y)) / abs(z)


def clearance(radius: float, slope: float, margin: float) -> float:
    return radius / math.sin(math.atan(slope * (1 - margin / 100)))


def move_distance(mode: str, base: float, travel: float) -> float:
    return base * (1 + travel / 100) if mode == "truck" else base


def clip_planes(radius: float, distance: float, travel: float) -> tuple[float, float]:
    start = max(0.00001, min(radius * 0.01, (distance - radius) / 2))
    end = max(100.0, distance * (1 + travel / 100) + radius * 3)
    return start, end


def move_tracks(
    mode: str,
    start: int,
    end: int,
    *,
    distance: float,
    radius: float,
    azimuth: float,
    arc: float,
    travel: float,
    reverse: bool,
) -> tuple[Track, ...]:
    fraction = travel / 100
    if mode == "static":
        return ()
    if mode == "orbit":
        return (Track("pivot", "rotation_euler", 2, ((start, azimuth), (end, azimuth + arc))),)
    if mode == "dolly":
        near, far = -distance, -distance * (1 + fraction)
        first, last = (near, far) if reverse else (far, near)
        return (Track("camera", "location", 1, ((start, first), (end, last))),)
    if mode == "truck":
        delta = radius * fraction * (-1 if reverse else 1)
        return (Track("camera", "location", 0, ((start, -delta), (end, delta))),)
    raise ValueError("未知运镜模式")


def cut_needed(existing: dict[int, str], frame: int, camera: str) -> bool:
    current = existing.get(frame)
    if current is None:
        return True
    if current == camera:
        return False
    raise ValueError("该帧已有其他切镜，请移动时间线或先移除旧标记")


def still_percentage(res_x: int, res_y: int, percentage: int, max_side: int = STILL_SIDE) -> int:
    return min(percentage, max(1, int(100 * max_side / max(res_x, res_y))))


def even_size(width: int, height: int) -> tuple[int, int]:
    if width % 2 or height % 2:
        raise ValueError("MP4 的宽和高必须都是偶数")
    return width, height
