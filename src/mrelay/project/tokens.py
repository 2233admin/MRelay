# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/descriptors/prompt_token.py (@ references in prompts) and the count rule
# of src/studio/descriptors/reference_limits.py. Per-provider rules and the token editor are not ported.
"""@ references in prompt text and the reference count limit. Pure Python."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TOKEN = re.compile(r"@(?:\{([^{}\n]{1,120})\}|([^\s@{}]{1,120}))")
REFERENCE_LIMIT_MAX = 64


@dataclass(frozen=True)
class Token:
    name: str
    start: int
    end: int


def find(text: str) -> list[Token]:
    """``@name`` or ``@{name with spaces}`` tokens, in order."""
    out = []
    for match in _TOKEN.finditer(text or ""):
        name = (match.group(1) or match.group(2) or "").strip()
        if name:
            out.append(Token(name, match.start(), match.end()))
    return out


def resolve(text: str, records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Maps tokens to live assets by name or name without extension (case-insensitive, first match wins)."""
    index: dict[str, dict[str, Any]] = {}
    for record in records:
        if record.get("removed_at"):
            continue
        for key in {record["name"].casefold(), Path(record["name"]).stem.casefold()}:
            index.setdefault(key, record)
    refs: list[dict[str, Any]] = []
    unresolved: list[str] = []
    seen: set[str] = set()
    for token in find(text):
        record = index.get(token.name.casefold())
        if record is None:
            unresolved.append(token.name)
        elif record["id"] not in seen:
            seen.add(record["id"])
            refs.append({"id": record["id"], "name": record["name"], "media": record["media"]})
    return refs, unresolved


def check_limit(count: int, limit: int | None) -> str:
    """``ok`` when the reference count fits, ``over`` when it does not, ``none`` when no limit applies."""
    if limit is None:
        return "none"
    if not 1 <= limit <= REFERENCE_LIMIT_MAX:
        raise ValueError(f"参考数量上限须在 1–{REFERENCE_LIMIT_MAX} 之间")
    if count < 0:
        raise ValueError("参考数量不能为负")
    return "ok" if count <= limit else "over"
