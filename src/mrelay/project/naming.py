# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/assets/naming.py (reviewable names, conflict checks, batch undo).
# The model-suggested naming of the original is not ported: names here come from a pattern or find/replace.
"""Batch rename: plan, conflict check, apply and undo as one batch. Pure Python."""

from __future__ import annotations

import string
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any

from . import library

NAME_MAX = 120
_FIELDS = frozenset({"name", "n"})


def clean_name(value: str) -> str:
    name = unicodedata.normalize("NFC", value).strip()
    if not name or len(name) > NAME_MAX or any(unicodedata.category(c).startswith("C") for c in name):
        raise ValueError("名称 1–120 个字符，不含控制字符")
    return " ".join(name.split())


def _check_pattern(pattern: str) -> None:
    try:
        fields = list(string.Formatter().parse(pattern))
    except ValueError as error:
        raise ValueError("命名模板无效，使用 {name} 与 {n:03d} 这样的占位符") from error
    for _text, field, _spec, _conv in fields:
        if field is None:
            continue
        if field not in _FIELDS:
            raise ValueError("命名模板只能使用 {name} 与 {n}")


def render(name: str, index: int, pattern: str = "", find: str = "", replace_with: str = "") -> str:
    """The new name for one asset: find/replace first, then the pattern with ``n`` counting from 1."""
    _check_pattern(pattern)
    current = name.replace(find, replace_with) if find else name
    if pattern:
        try:
            current = pattern.format(name=current, n=index)
        except (ValueError, KeyError, IndexError) as error:
            raise ValueError("命名模板无效") from error
    return clean_name(current)


def plan(
    records: list[dict[str, Any]], pattern: str = "", find: str = "", replace_with: str = ""
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Proposed renames for records in the given order, and the reasons any of them cannot be applied."""
    if not pattern and not find:
        raise ValueError("请给出命名模板或查找替换")
    changes = []
    ordered = sorted(records, key=lambda r: (str(r["created"]), r["id"]))
    for index, record in enumerate(ordered, start=1):
        after = render(record["name"], index, pattern, find, replace_with)
        if after != record["name"]:
            changes.append(
                {
                    "id": record["id"],
                    "before": record["name"],
                    "after": after,
                    "revision": int(record.get("name_revision", 0)),
                }
            )
    return changes, conflicts(changes, records)


def conflicts(changes: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, str]:
    """Names stay unique (case-insensitive) among live assets; a planned change must still be current."""
    by_id = {r["id"]: r for r in records}
    targets = {c["id"] for c in changes}
    taken = {r["name"].casefold() for r in records if r["id"] not in targets and not r["removed_at"]}
    reasons: dict[str, str] = {}
    seen: dict[str, str] = {}
    for change in changes:
        current = by_id.get(change["id"])
        if current is None or current["name"] != change["before"]:
            reasons[change["id"]] = "资产已变化，请重新预览"
            continue
        try:
            key = clean_name(change["after"]).casefold()
        except ValueError as error:
            reasons[change["id"]] = str(error)
            continue
        if key in taken or key in seen:
            reasons[change["id"]] = "名称已被使用"
            if key in seen:
                reasons[seen[key]] = "名称已被使用"
        seen[key] = change["id"]
    return reasons


def apply(root: Path, changes: list[dict[str, Any]]) -> str:
    """Writes the changes as one undoable batch. Refuses while any change conflicts."""
    if not changes:
        raise ValueError("没有需要改名的资产")
    with library.locked(root):
        live = library.records(root, removed=None)
        reasons = conflicts(changes, live)
        if reasons:
            raise ValueError("；".join(sorted(set(reasons.values()))))
        entries = []
        for change in changes:
            record = next(r for r in live if r["id"] == change["id"])
            after = clean_name(change["after"])
            revision = int(record.get("name_revision", 0)) + 1
            library.update(root, change["id"], {"name": after, "name_revision": revision})
            entries.append(
                {
                    "asset_id": change["id"],
                    "before": change["before"],
                    "after": after,
                    "revision": revision,
                    "undone": False,
                }
            )
        batch = {"id": uuid.uuid4().hex, "created": time.time(), "entries": entries}
        store = library.read_store(root)
        store["batches"].append(batch)
        library._write_store(root, store)
    return batch["id"]


def undo(root: Path, batch_id: str) -> list[str]:
    """Restores earlier names. Entries whose asset changed since, or whose old name is taken, are skipped."""
    with library.locked(root):
        store = library.read_store(root)
        batch = next((b for b in store["batches"] if b["id"] == batch_id), None)
        if batch is None:
            raise ValueError("这次改名记录已不可用")
        live = library.records(root, removed=None)
        pending = [e for e in batch["entries"] if not e["undone"]]
        current = {r["id"]: r for r in live}
        eligible = {
            e["asset_id"]
            for e in pending
            if e["asset_id"] in current
            and current[e["asset_id"]]["name"] == e["after"]
            and int(current[e["asset_id"]].get("name_revision", 0)) == e["revision"]
        }
        while True:
            taken = {r["name"].casefold() for r in live if r["id"] not in eligible and not r["removed_at"]}
            stable = {
                e["asset_id"]
                for e in pending
                if e["asset_id"] in eligible and e["before"].casefold() not in taken
            }
            if stable == eligible:
                break
            eligible = stable
        skipped = []
        for entry in pending:
            if entry["asset_id"] not in eligible:
                skipped.append(entry["asset_id"])
                continue
            revision = int(current[entry["asset_id"]].get("name_revision", 0)) + 1
            library.update(root, entry["asset_id"], {"name": entry["before"], "name_revision": revision})
            entry["undone"] = True
        library._write_store(root, store)
    return skipped


def latest_batch(root: Path) -> str:
    """The newest batch that still has changes to undo, or an empty string."""
    store = library.read_store(root)
    open_batches = [b for b in store["batches"] if any(not e["undone"] for e in b["entries"])]
    return open_batches[-1]["id"] if open_batches else ""
