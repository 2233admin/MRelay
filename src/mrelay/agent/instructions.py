# SPDX-License-Identifier: GPL-3.0-only
"""Project-level agent instructions in <project>/.mrelay/AGENT.md. Plain file I/O, no bpy."""

from __future__ import annotations

import os
from pathlib import Path

FILE = "AGENT.md"
MAX_CHARS = 8000


def path(root: Path) -> Path:
    return Path(root) / ".mrelay" / FILE


def read(root: Path) -> str:
    target = path(root)
    return target.read_text(encoding="utf-8").strip() if target.is_file() else ""


def create(root: Path) -> Path:
    target = path(root)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")
    return target


def write(root: Path, text: str) -> Path:
    if len(text) > MAX_CHARS:
        raise ValueError(f"项目说明最多 {MAX_CHARS} 字")
    target = path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".md.tmp")
    tmp.write_text(text.strip() + "\n" if text.strip() else "", encoding="utf-8")
    os.replace(tmp, target)
    return target
