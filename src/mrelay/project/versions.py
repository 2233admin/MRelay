# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/ops/history.py (history entries and their reuse) and the version fields of
# src/studio/assets/models.py. Generation history is one group of versions: each version keeps the parameters
# that produced it, so it can be reused, retried, compared or saved as a new version of its group.
"""Version groups for assets: save as version, history, compare and reuse parameters. Pure Python."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import library, logic


def group_of(record: dict[str, Any]) -> str:
    return record["group"] or record["id"]


def history(root: Path, ident: str) -> list[dict[str, Any]]:
    """Every version of the asset's group, oldest first. Removed versions are included and flagged."""
    seed = library.get(root, ident)
    wanted = group_of(seed)
    members = [r for r in library.records(root, removed=None) if group_of(r) == wanted or r["id"] == wanted]
    return sorted(members, key=lambda r: (int(r["version"]), r["created"]))


def save_as_version(
    root: Path, source: str, file: Path, *, params: dict[str, Any], op: str, guard: logic.Guard | None
) -> dict[str, Any]:
    """Stores ``file`` as the next version of ``source``'s group, keeping the parameters that made it."""
    _ensure_json(params)
    base = library.get(root, source)
    chain = history(root, source)
    newest = max(int(r["version"]) for r in chain)
    stored = logic.store_asset(root, file, guard)
    fields = {
        "group": group_of(base),
        "version": newest + 1,
        "params": dict(params),
        "op": op,
    }
    return library.normalize(library.update(root, stored["id"], fields))


def _ensure_json(params: dict[str, Any]) -> None:
    try:
        json.dumps(params)
    except (TypeError, ValueError) as error:
        raise ValueError("参数必须可保存为 JSON") from error


def reuse_params(root: Path, ident: str) -> dict[str, Any]:
    """The parameters the asset was made with, for a new run or a manual edit."""
    return dict(library.get(root, ident)["params"])


def compare(root: Path, first: str, second: str) -> dict[str, Any]:
    """What differs between two assets: file, name, size, tags, favourite and parameters."""
    a, b = library.get(root, first), library.get(root, second)
    keys = sorted(set(a["params"]) | set(b["params"]))
    changed = {
        k: {"before": a["params"].get(k), "after": b["params"].get(k)}
        for k in keys
        if a["params"].get(k) != b["params"].get(k)
    }
    return {
        "same_file": a["sha256"] == b["sha256"],
        "name": [a["name"], b["name"]],
        "media": [a["media"], b["media"]],
        "size_bytes": [_size(a), _size(b)],
        "tags_only_before": sorted(set(a["tags"]) - set(b["tags"]), key=str.casefold),
        "tags_only_after": sorted(set(b["tags"]) - set(a["tags"]), key=str.casefold),
        "favorite": [a["favorite"], b["favorite"]],
        "params_changed": changed,
        "version": [int(a["version"]), int(b["version"])],
    }


def _size(record: dict[str, Any]) -> int:
    path = Path(str(record.get("result", "")))
    try:
        return path.stat().st_size
    except OSError:
        return -1
