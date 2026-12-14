# SPDX-License-Identifier: GPL-3.0-only. Migrated from MRelay/interaction/{__init__,motion}.py (InfHeartOS, Tripo).
"""Walkthrough timing, step selection and pointer geometry. No bpy."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import hypot

ROLES = ("建模", "摄影", "灯光", "复核", "导出")
DEFAULT_ROLE = "复核"
MAX_STEPS = 1024
MESSAGE_LIMIT = 239
SPEEDS = {"0.5": 0.5, "1": 1.0, "2": 2.0, "4": 4.0, "step": 1.0}


def speed_factor(setting: str) -> tuple[float, bool]:
    return SPEEDS.get(setting, 1.0), setting == "step"


def role_or_default(role: str) -> str:
    return role if role in ROLES else DEFAULT_ROLE


def clean_message(text: str, fallback: str) -> str:
    return " ".join(str(text).split())[:MESSAGE_LIMIT] or fallback


def clamp_index(index: int, count: int) -> int:
    return min(max(index, 0), max(count - 1, 0))


def advance_phase(phase: float, elapsed: float, speed: float, duration: float) -> float:
    return min(1.0, phase + elapsed * speed / duration)


def next_step(index: int, count: int, phase: float, playing: bool, single: bool) -> int | None:
    """Step to move to once the current step's phase completes; None stops playback."""
    if phase < 1 or not playing or single or index + 1 >= count:
        return None
    return index + 1


def new_objects(previous: set[int], current: dict[int, str]) -> list[int]:
    return sorted((key for key in current if key not in previous), key=lambda key: current[key])


def visible_steps(roles: Sequence[str], index: int) -> list[int]:
    """Latest step index for each role up to ``index``, ascending."""
    latest: dict[str, int] = {}
    for position in range(min(index, len(roles) - 1), -1, -1):
        role = roles[position]
        if role not in latest:
            latest[role] = position
        if len(latest) == len(ROLES):
            break
    return sorted(latest.values())


def drag_point(start: Iterable[float], end: Iterable[float], progress: float) -> tuple[float, float]:
    t = max(0.0, min(1.0, progress))
    eased = t * t * (3.0 - 2.0 * t)
    sx, sy = start
    ex, ey = end
    return sx + (ex - sx) * eased, sy + (ey - sy) * eased


def pointer(tip: tuple[float, float], label: tuple[float, float]) -> list[tuple[float, float]]:
    x, y = tip
    dx, dy = label[0] - x, label[1] - y
    length = max(1.0, hypot(dx, dy))
    dx, dy = dx / length, dy / length
    return [tip, (x + 19 * dx - 7 * dy, y + 19 * dy + 7 * dx), (x + 19 * dx + 7 * dy, y + 19 * dy - 7 * dx)]
