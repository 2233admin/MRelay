# SPDX-License-Identifier: GPL-3.0-only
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


def add(root: Path, brief: str, rule: dict[str, Any]) -> str:
    data = _load(root)
    if len(data["tasks"]) >= MAX_TASKS:
        raise ValueError(f"定时规划最多 {MAX_TASKS} 条")
    ident = uuid.uuid4().hex
    data["tasks"].append(
        {
            "id": ident,
            "brief": brief.strip()[:200],
            "rule": rule,
            "created_at": time.time(),
            "last_fire": None,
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


def mark_fired(root: Path, ident: str, when: float) -> None:
    data = _load(root)
    _find(data["tasks"], ident)["last_fire"] = when
    _save(root, data)


def due(tasks: list[dict[str, Any]], now: float, zone: str | None = None) -> list[str]:
    """Tasks whose next occurrence after their last fire (or creation) has arrived."""
    zone = zone or timezone.local_timezone_name()
    found = []
    for row in tasks:
        rule = models.schedule_from_dict(row["rule"])
        after = row["last_fire"] if row.get("last_fire") is not None else row.get("created_at", now)
        nxt = calculator.next_fire_at(rule, zone, strictly_after=after)
        if nxt is not None and nxt <= now:
            found.append(row["id"])
    return found


def list_schedules(root: Path, now: float | None = None) -> list[dict[str, Any]]:
    """Read-only rows for the panel: id, brief, due now, enabled, last fire (ISO) or None."""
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
    zone = zone or timezone.local_timezone_name()
    best = None
    for row in data["tasks"]:
        rule = models.schedule_from_dict(row["rule"])
        after = row["last_fire"] if row.get("last_fire") is not None else row["created_at"]
        upcoming = calculator.next_fire_at(rule, zone, strictly_after=after)
        if upcoming is not None and (best is None or upcoming < best):
            best = upcoming
    if best is None:
        return None
    return min(MAX_DELAY, max(MIN_DELAY, best - now))
