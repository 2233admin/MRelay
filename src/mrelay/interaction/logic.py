# SPDX-License-Identifier: GPL-3.0-only. Migrated from MRelay/interaction/{__init__,motion}.py (InfHeartOS, Tripo).
"""Walkthrough timing, step selection, pointer geometry, label fitting and drop physics. No bpy."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import hypot

ROLES = ("建模", "摄影", "灯光", "复核", "导出")
DEFAULT_ROLE = "复核"
MAX_STEPS = 1024
CUE_ACTORS = ("agent", "mcp", "schedule")
MAX_CUES_PER_OP = 4
MESSAGE_LIMIT = 239
NARRATION_LIMIT = 120
SPEEDS = {"0.5": 0.5, "1": 1.0, "2": 2.0, "4": 4.0, "step": 1.0}
ELLIPSIS = "…"


@dataclass
class Playback:
    phase: float = 1.0
    playing: bool = False
    last: float = 0.0


_PLAYBACK: dict[int, Playback] = {}


def playback(key: int) -> Playback:
    """Transient playback state of one scene, keyed by ``scene.as_pointer()``; never stored in RNA."""
    state = _PLAYBACK.get(key)
    if state is None:
        state = _PLAYBACK[key] = Playback()
    return state


def forget() -> None:
    _PLAYBACK.clear()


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


def should_cue(op_id: str, actor: str, ok: bool, display_on: bool) -> bool:
    """Only finished, successful work by a non-human actor is shown, and never the walkthrough's own ops."""
    return actor in CUE_ACTORS and ok and display_on and not op_id.startswith("interaction.")


def cue_targets(outputs: Mapping[str, object], selected: Sequence[str]) -> list[str]:
    """Objects named in the result (outputs `objects` or `object`), else the current selection."""
    named = outputs.get("objects")
    if not isinstance(named, (list, tuple)):
        named = [outputs["object"]] if isinstance(outputs.get("object"), str) else []
    picked = [name for name in named if isinstance(name, str) and name] or list(selected)
    return list(dict.fromkeys(picked))[:MAX_CUES_PER_OP]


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


def choreograph(points: Sequence[Iterable[float]], progress: float) -> tuple[float, float]:
    """Pointer position along a path of waypoints. Each leg takes an equal share of ``progress`` and is
    eased on its own, so the pointer slows into every waypoint. Two points reduce to ``drag_point``."""
    path = [tuple(float(c) for c in point) for point in points]
    if not path:
        raise ValueError("pointer path needs at least one point")
    if len(path) == 1:
        return path[0]
    t = max(0.0, min(1.0, progress))
    legs = len(path) - 1
    scaled = t * legs
    leg = min(int(scaled), legs - 1)
    return drag_point(path[leg], path[leg + 1], scaled - leg)


def narration(label: str, ok: bool, message: str) -> str:
    """One line of narration built from a real operation result: what ran, and whether it finished.
    The status stays whole; only the label is shortened to fit NARRATION_LIMIT."""
    head = (label or "操作").strip() or "操作"
    if ok:
        tail = "：完成"
    else:
        reason = " ".join((message or "").split())[:60]
        tail = "：未完成" + (f"，{reason}" if reason else "")
    room = NARRATION_LIMIT - len(tail)
    if len(head) > room:
        head = head[: max(room - 1, 0)] + ELLIPSIS
    return head + tail


def should_narrate(op_id: str, actor: str) -> bool:
    """Narrate what non-human actors do, never the demo's own controls (that would feed back into itself)."""
    return actor in CUE_ACTORS and not op_id.startswith("interaction.")


def pointer(tip: tuple[float, float], label: tuple[float, float]) -> list[tuple[float, float]]:
    x, y = tip
    dx, dy = label[0] - x, label[1] - y
    length = max(1.0, hypot(dx, dy))
    dx, dy = dx / length, dy / length
    return [tip, (x + 19 * dx - 7 * dy, y + 19 * dy + 7 * dx), (x + 19 * dx + 7 * dy, y + 19 * dy - 7 * dx)]


def truncate(text: str, width: float, measure: Callable[[str], float]) -> str:
    """Longest prefix of ``text`` plus an ellipsis that measures within ``width``; O(log n) measure calls."""
    if measure(text) <= width:
        return text
    low, high, best = 0, len(text) - 1, 0
    while low <= high:
        mid = (low + high) // 2
        if measure(text[:mid] + ELLIPSIS) <= width:
            best, low = mid, mid + 1
        else:
            high = mid - 1
    if best == 0 and measure(ELLIPSIS) > width:
        return ""
    return text[:best] + ELLIPSIS


def _check_drop(height: float, fall_time: float, restitution: float, max_bounces: int, settle: float) -> None:
    if not (math.isfinite(height) and height > 0):
        raise ValueError("height must be a positive finite number")
    if not (math.isfinite(fall_time) and fall_time > 0):
        raise ValueError("fall_time must be a positive finite number")
    if not 0 <= restitution < 1:
        raise ValueError("restitution must be in [0, 1)")
    if not isinstance(max_bounces, int) or max_bounces < 0:
        raise ValueError("max_bounces must be a non-negative integer")
    if not 0 < settle < 1:
        raise ValueError("settle must be in (0, 1)")


def drop_plan(
    height: float, fall_time: float, restitution: float, max_bounces: int = 3, settle: float = 0.01
) -> tuple[list[float], list[float]]:
    """Impact times (s) and bounce peaks (m) of a drop. Peak k is height * restitution ** (2k)."""
    _check_drop(height, fall_time, restitution, max_bounces, settle)
    peaks: list[float] = []
    peak = height
    for _ in range(max_bounces):
        peak *= restitution * restitution
        if peak < settle * height:
            break
        peaks.append(peak)
    impacts = [fall_time]
    for peak in peaks:
        impacts.append(impacts[-1] + 2 * fall_time * math.sqrt(peak / height))
    return impacts, peaks


def drop_offsets(
    height: float,
    fps: float,
    fall_time: float,
    restitution: float,
    max_bounces: int = 3,
    settle: float = 0.01,
) -> list[float]:
    """Per-frame height above rest, from frame 0 to the last impact, which is exactly 0.0."""
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError("fps must be a positive finite number")
    if fall_time * fps < 1:
        raise ValueError("fall_time must span at least one frame")
    impacts, peaks = drop_plan(height, fall_time, restitution, max_bounces, settle)
    gravity = 2 * height / fall_time**2
    snapped = {round(moment * fps) for moment in impacts}
    values: list[float] = []
    for frame in range(round(impacts[-1] * fps) + 1):
        moment = frame / fps
        if frame in snapped:
            values.append(0.0)
        elif moment <= fall_time:
            values.append(max(0.0, height - 0.5 * gravity * moment * moment))
        else:
            index = min(bisect_left(impacts, moment), len(impacts) - 1)
            start, end = impacts[index - 1], impacts[index]
            tau = min(max((moment - start) / (end - start), 0.0), 1.0)
            values.append(4 * peaks[index - 1] * tau * (1 - tau))
    return values
