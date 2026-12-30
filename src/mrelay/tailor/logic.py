# SPDX-License-Identifier: GPL-3.0-only
"""Files of one cloth solve. No bpy here."""

from __future__ import annotations

import json
import re
from pathlib import Path

WORKER = "solve_worker.py"
_NAME = re.compile(r"[\w\-]{1,40}")


def folder(root: Path, name: str) -> Path:
    if not _NAME.fullmatch(name):
        raise ValueError("name 只能用文字、数字、- 和 _，最多 40 个字")
    return root / "tailor" / name


def argv(binary: str, worker: Path, blend: Path, solver: Path, device: str) -> list[str]:
    """A small window, not --background: the solver's add-on follows the run with window timers."""
    window = ["--window-geometry", "0", "0", "480", "320", "--no-window-focus"]
    return [binary, *window, str(blend), "--python", str(worker), "--", str(solver), device]


def report(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def state(code: int | None, told: dict) -> str:
    if told.get("error"):
        return "failed"
    if told.get("done"):
        return "done"
    return "running" if code is None else "failed"
