# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/scheduled/service.py and calculator.py: per-task timezone,
# skip-and-record for occurrences that passed while Blender was closed (skip_past_occurrences), and a
# claim written before the side effect so a restart never repeats a draft.
"""Scheduled plan briefs in <project>/.mrelay/schedules.json; a due task drafts a plan, never runs steps."""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import calculator, models, timezone

MAX_TASKS = 64
KINDS = ("once", "interval", "daily", "weekly")
MAX_SKIP_COUNT = 1000
STATUSES = ("never", "claimed", "drafted", "missed", "failed")


def _file(root: Path) -> Path:
    return Path(root) / ".mrelay" / "schedules.json"


def _load(root: Path) -> dict[str, Any]:
    path = _file(root)
    if not path.is_file():
        return {"enabled": True, "tasks": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("tasks"), list)
        or len(data["tasks"]) > MAX_TASKS
    ):
        raise ValueError("定时规划文件无效")
    return data


def _save(root: Path, data: dict[str, Any]) -> None:
    path = _file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, path)


def _find(tasks: list[dict[str, Any]], ident: str) -> dict[str, Any]:
    for row in tasks:
        if row["id"] == ident:
            return row
    raise ValueError(f"没有定时规划 {ident}")


def _zone_of(row: dict[str, Any], fallback: str | None = None) -> str:
    """The zone a task was created in; older tasks without one use the fallback, then the local zone."""
    return row.get("zone") or fallback or timezone.local_timezone_name()


def rule_from(kind: str, at: str, minutes: int, date: str, day: int, now: float) -> dict[str, Any]:
    """Build and validate a schedule from the panel's fields."""
    if kind == "once":
        rule = {"kind": "once", "local_datetime": f"{date}T{at}"}
    elif kind == "interval":
        rule = {"kind": "interval", "minutes": minutes, "anchor_at": now}
    elif kind == "daily":
        rule = {"kind": "daily", "local_time": at}
    elif kind == "weekly":
        rule = {"kind": "weekly", "weekdays": [day], "local_time": at}
    else:
        raise ValueError("调度类型必须是 once、interval、daily 或 weekly")
    models.schedule_from_dict(rule)
    return rule


def add(root: Path, brief: str, rule: dict[str, Any], zone: str = "") -> str:
    data = _load(root)
    if len(data["tasks"]) >= MAX_TASKS:
        raise ValueError(f"定时规划最多 {MAX_TASKS} 条")
    ident = uuid.uuid4().hex
    data["tasks"].append(
        {
            "id": ident,
            "brief": brief.strip()[:200],
            "rule": rule,
            "zone": timezone.validate_timezone(zone) if zone.strip() else timezone.local_timezone_name(),
            "created_at": time.time(),
            "last_fire": None,
            "last_status": "never",
            "missed_count": 0,
            "last_missed_at": None,
        }
    )
    _save(root, data)
    return ident


def toggle(root: Path) -> bool:
    """The scheduler as a whole: on or paused."""
    data = _load(root)
    data["enabled"] = not data["enabled"]
    _save(root, data)
    return data["enabled"]


def remove(root: Path, ident: str) -> None:
    data = _load(root)
    _find(data["tasks"], ident)
    data["tasks"] = [row for row in data["tasks"] if row["id"] != ident]
    _save(root, data)


def tasks(root: Path) -> list[dict[str, Any]]:
    return _load(root)["tasks"]


def brief_of(root: Path, ident: str) -> str:
    return _find(_load(root)["tasks"], ident)["brief"]


def claim(root: Path, ident: str, when: float) -> None:
    """Record that an occurrence has been taken, before the draft runs. A crash cannot repeat it."""
    data = _load(root)
    row = _find(data["tasks"], ident)
    row["last_fire"] = when
    row["last_status"] = "claimed"
    _save(root, data)


def record(root: Path, ident: str, ok: bool) -> None:
    data = _load(root)
    _find(data["tasks"], ident)["last_status"] = "drafted" if ok else "failed"
    _save(root, data)


def mark_fired(root: Path, ident: str, when: float) -> None:
    """Claim and mark as drafted in one step, for callers that do their own work before recording."""
    data = _load(root)
    row = _find(data["tasks"], ident)
    row["last_fire"] = when
    row["last_status"] = "drafted"
    _save(root, data)


def skip_missed(root: Path, now: float) -> list[dict[str, Any]]:
    """Occurrences that passed while Blender was closed are skipped, not drafted, and recorded as missed.

    Called once when the project opens. Returns the skipped tasks so the caller can say so.
    """
    data = _load(root)
    if not data["enabled"]:
        return []
    skipped: list[dict[str, Any]] = []
    for row in data["tasks"]:
        rule = models.schedule_from_dict(row["rule"])
        zone = _zone_of(row)
        after = row["last_fire"] if row.get("last_fire") is not None else row["created_at"]
        first = calculator.next_fire_at(rule, zone, strictly_after=after)
        if first is None or first > now:
            continue
        count, cursor = 0, first
        while cursor is not None and cursor <= now and count < MAX_SKIP_COUNT:
            count += 1
            cursor = calculator.next_fire_at(rule, zone, strictly_after=cursor)
        row["last_fire"] = now
        row["last_status"] = "missed"
        row["missed_count"] = int(row.get("missed_count", 0)) + count
        row["last_missed_at"] = first
        skipped.append({"id": row["id"], "brief": row["brief"], "count": count, "missed_at": first})
    if skipped:
        _save(root, data)
    return skipped


def due(tasks: list[dict[str, Any]], now: float, zone: str | None = None) -> list[str]:
    """Tasks whose next occurrence after their last fire (or creation) has arrived."""
    found = []
    for row in tasks:
        rule = models.schedule_from_dict(row["rule"])
        after = row["last_fire"] if row.get("last_fire") is not None else row.get("created_at", now)
        nxt = calculator.next_fire_at(rule, _zone_of(row, zone), strictly_after=after)
        if nxt is not None and nxt <= now:
            found.append(row["id"])
    return found


def list_schedules(root: Path, now: float | None = None) -> list[dict[str, Any]]:
    """Read-only rows for the panel: id, brief, due now, enabled, last fire (ISO), status, zone, missed."""
    data = _load(root)
    now = time.time() if now is None else now
    due_ids = set(due(data["tasks"], now)) if data["enabled"] else set()
    rows = []
    for row in reversed(data["tasks"]):
        last = row.get("last_fire")
        rows.append(
            {
                "id": row["id"],
                "brief": row["brief"],
                "due": row["id"] in due_ids,
                "enabled": data["enabled"],
                "last": datetime.fromtimestamp(last, UTC).isoformat() if last is not None else None,
                "status": row.get("last_status", "never"),
                "zone": _zone_of(row),
                "missed": int(row.get("missed_count", 0)),
            }
        )
    return rows


def enabled(root: Path) -> bool:
    return _load(root)["enabled"]


def due_now(root: Path, now: float) -> list[str]:
    """Ids the scheduler should act on now; empty while paused."""
    data = _load(root)
    return due(data["tasks"], now) if data["enabled"] else []


MIN_DELAY = 1.0
MAX_DELAY = 3600.0


def next_delay(root: Path, now: float | None = None, zone: str | None = None) -> float | None:
    """Seconds until the earliest enabled task is due, clamped to [1, 3600]; None when none is scheduled."""
    data = _load(root)
    if not data["enabled"] or not data["tasks"]:
        return None
    now = time.time() if now is None else now
    best = None
    for row in data["tasks"]:
        rule = models.schedule_from_dict(row["rule"])
        after = row["last_fire"] if row.get("last_fire") is not None else row["created_at"]
        upcoming = calculator.next_fire_at(rule, _zone_of(row, zone), strictly_after=after)
        if upcoming is not None and (best is None or upcoming < best):
            best = upcoming
    if best is None:
        return None
    return min(MAX_DELAY, max(MIN_DELAY, best - now))
