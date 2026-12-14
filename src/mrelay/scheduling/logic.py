# SPDX-License-Identifier: GPL-3.0-only
"""Scheduled plans in <project>/.mrelay/schedules.json. A due task proposes a plan; it never runs steps."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from ..agent import logic as plan_logic
from . import calculator, models, timezone

MAX_TASKS = 64


def _file(root: Path) -> Path:
    return Path(root) / ".mrelay" / "schedules.json"


def tasks(root: Path) -> list[dict[str, Any]]:
    path = _file(root)
    if not path.is_file():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) > MAX_TASKS:
        raise ValueError("定时规划文件无效")
    return rows


def _write(root: Path, rows: list[dict[str, Any]]) -> None:
    path = _file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, path)


def _find(rows: list[dict[str, Any]], ident: str) -> dict[str, Any]:
    for row in rows:
        if row["id"] == ident:
            return row
    raise ValueError(f"没有定时规划 {ident}")


def add(root: Path, rule_json: str, brief: str, steps_json: str) -> str:
    rows = tasks(root)
    if len(rows) >= MAX_TASKS:
        raise ValueError(f"定时规划最多 {MAX_TASKS} 条")
    rule = models.schedule_from_dict(json.loads(rule_json))
    steps = plan_logic.parse_steps(steps_json)
    ident = uuid.uuid4().hex
    rows.append(
        {
            "id": ident,
            "brief": brief.strip()[:200],
            "rule": models.schedule_to_dict(rule),
            "steps": steps,
            "enabled": True,
            "created_at": time.time(),
            "last_fire": None,
        }
    )
    _write(root, rows)
    return ident


def toggle(root: Path, ident: str) -> bool:
    rows = tasks(root)
    row = _find(rows, ident)
    row["enabled"] = not row["enabled"]
    _write(root, rows)
    return row["enabled"]


def remove(root: Path, ident: str) -> None:
    rows = tasks(root)
    _find(rows, ident)
    _write(root, [row for row in rows if row["id"] != ident])


def mark_fired(root: Path, ident: str, when: float) -> None:
    rows = tasks(root)
    _find(rows, ident)["last_fire"] = when
    _write(root, rows)


def due(rows: list[dict[str, Any]], now: float, zone: str | None = None) -> list[str]:
    """Enabled tasks whose next occurrence after their last fire (or now) has arrived."""
    zone = zone or timezone.local_timezone_name()
    found = []
    for row in rows:
        if not row.get("enabled"):
            continue
        rule = models.schedule_from_dict(row["rule"])
        after = row["last_fire"] if row.get("last_fire") is not None else row.get("created_at", now)
        nxt = calculator.next_fire_at(rule, zone, strictly_after=after)
        if nxt is not None and nxt <= now:
            found.append(row["id"])
    return found


def steps_of(root: Path, ident: str) -> tuple[str, str]:
    row = _find(tasks(root), ident)
    return row["brief"], json.dumps(row["steps"], ensure_ascii=False)


def views(root: Path) -> list[dict[str, Any]]:
    """Read-only rows for the UI."""
    return [
        {"id": row["id"], "brief": row["brief"], "enabled": row["enabled"], "last_fire": row["last_fire"]}
        for row in reversed(tasks(root))
    ]
