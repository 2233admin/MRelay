# SPDX-License-Identifier: GPL-3.0-only
"""Approval cards for operations the tier held back. Derived from runs.jsonl; no bpy here.

A held-back run is recorded with pending=True (core/ops.py). Approving runs it again as the human,
and the decision is a record of its own, so the same card is never offered twice.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any

DECISIONS = ("approval.approve", "approval.reject")


def ref_of(record: Mapping[str, Any]) -> str:
    """A stable reference for one held-back run: its time, operation and parameters."""
    body = json.dumps(
        {"ts": record.get("ts", ""), "op": record.get("op", ""), "params": record.get("params", {})},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def _resolved(records: Iterable[Mapping[str, Any]]) -> set[str]:
    done: set[str] = set()
    for record in records:
        if record.get("op") in DECISIONS and record.get("ok") is True:
            ref = (record.get("params") or {}).get("ref")
            if isinstance(ref, str):
                done.add(ref)
    return done


def pending(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Held-back runs without a decision, oldest first."""
    rows = list(records)
    done = _resolved(rows)
    cards = []
    for record in rows:
        if record.get("pending") is not True or record.get("actor") == "human":
            continue
        ref = ref_of(record)
        if ref in done:
            continue
        cards.append(
            {
                "ref": ref,
                "op": str(record.get("op", "")),
                "params": dict(record.get("params") or {}),
                "tier": str(record.get("tier", "")),
                "effect": str(record.get("effect", "")),
                "actor": str(record.get("actor", "")),
                "ts": str(record.get("ts", "")),
            }
        )
    return cards


def find(records: Iterable[Mapping[str, Any]], ref: str) -> dict[str, Any]:
    for card in pending(records):
        if card["ref"] == ref:
            return card
    raise ValueError("这条审批已处理或不存在")
