# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/tools/notification_tools.py: severities, keyed updates and
# bounded payloads. The activity island becomes a local log under .mrelay, shown in the agent panel.
"""Local notifications. Pure: no bpy, no network. The webhook body is built here and sent by ops."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

SEVERITIES = ("info", "success", "warning", "error")
MAX_TITLE = 120
MAX_BODY = 1000
MAX_SOURCE = 60
MAX_KEY = 64
MAX_LINES = 500


def log_path(root: Path) -> Path:
    return Path(root) / ".mrelay" / "notifications.jsonl"


def validate(title: str, body: str, severity: str, source: str, key: str) -> dict[str, str]:
    if not isinstance(title, str) or not title.strip():
        raise ValueError("通知标题不能为空")
    if severity not in SEVERITIES:
        raise ValueError("severity 须为 " + "、".join(SEVERITIES))
    return {
        "title": title.strip()[:MAX_TITLE],
        "body": str(body or "").strip()[:MAX_BODY],
        "severity": severity,
        "source": str(source or "")[:MAX_SOURCE],
        "key": str(key or "")[:MAX_KEY],
    }


def append(path: Path, fields: dict[str, str], now: float | None = None) -> dict[str, Any]:
    """Append one entry. A bounded log: the oldest lines beyond MAX_LINES are dropped."""
    entry = {
        "id": uuid.uuid4().hex[:12],
        "time": time.time() if now is None else now,
        **fields,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()[-(MAX_LINES - 1) :]
    lines.append(json.dumps(entry, ensure_ascii=False))
    temp = path.with_suffix(".tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temp, path)
    return entry


def latest(path: Path, limit: int = 20) -> list[dict[str, Any]]:
    """Newest first. A later entry with the same non-empty key replaces the earlier one in the list."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for raw in reversed(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(row, dict) or not isinstance(row.get("title"), str):
            continue
        key = str(row.get("key") or "")
        if key:
            if key in seen_keys:
                continue
            seen_keys.add(key)
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows


def clear(path: Path) -> int:
    if not path.is_file():
        return 0
    count = len(path.read_text(encoding="utf-8").splitlines())
    path.unlink()
    return count


def webhook_body(entry: dict[str, Any]) -> bytes:
    """What leaves the machine: the fields the user saw, nothing from the project or the settings."""
    keys = ("title", "body", "severity", "source", "time")
    return json.dumps({k: entry.get(k) for k in keys}, ensure_ascii=False).encode("utf-8")
