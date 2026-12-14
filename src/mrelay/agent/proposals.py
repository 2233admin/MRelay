# SPDX-License-Identifier: GPL-3.0-only
"""Proposals queued by the MCP server. Reading and archiving only; they are never executed here."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

PROPOSALS = Path(".mrelay") / "proposals"
REPORTS = Path(".mrelay") / "reports"
_NAME = re.compile(r"\d{8}-\d{6}-\d{6}-[0-9a-f]{32}\.json")
MAX_BYTES = 65536


def _folder(root: Path) -> Path:
    folder = root / PROPOSALS
    if folder.is_symlink():
        raise ValueError("proposal folder is a link")
    return folder


def names(root: Path) -> list[str]:
    folder = _folder(root)
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir() if _NAME.fullmatch(p.name))


def read(root: Path, name: str) -> dict[str, Any]:
    if not _NAME.fullmatch(name):
        raise ValueError("proposal name is not valid")
    path = _folder(root) / name
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("proposal is missing or too large")
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("op"), str)
        or not isinstance(data.get("params"), dict)
    ):
        raise ValueError("proposal has an unsupported format")
    return data


def archive(root: Path, name: str) -> Path:
    if not _NAME.fullmatch(name):
        raise ValueError("proposal name is not valid")
    source = _folder(root) / name
    target = source.with_suffix(".applied")
    source.replace(target)
    return target
