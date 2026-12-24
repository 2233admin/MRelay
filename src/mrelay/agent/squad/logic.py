# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/runtime/squad_plan.py (MAX_CREW)
# and src/studio/agent/runtime/squad_runtime.py
"""Squad rules: split plan steps into roles, per-object input versions, handoff acceptance, merge checks.

Pure Python. Roles run in sandbox copies; a handoff is merged back only if every object it changed
still matches the version it started from, and no earlier accepted handoff changed the same object."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

MAX_ROLES = 8
MAX_AT_ONCE = 3
# Target keys: a step naming one of these works on that object, collection or object list.
TARGET_KEYS = ("object", "objects", "name", "collection")
# Parameters that name scene objects; a sandbox copy renames its objects, so these are translated.
OBJECT_KEYS = ("object", "objects")
# Only edits inside a sandbox may run in a squad; anything that writes files or merges is refused.
ALLOWED_EFFECTS = ("readonly", "undoable")
_RUN = re.compile(r"[0-9a-f]{12}")


def new_run_id() -> str:
    return secrets.token_hex(6)


def valid_run_id(value: str) -> bool:
    return bool(_RUN.fullmatch(value))


def target_of(step: Mapping[str, Any]) -> str:
    params = step.get("params", {}) or {}
    for key in TARGET_KEYS:
        value = params.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def assign(steps: Sequence[Mapping[str, Any]], roles: int) -> list[list[dict[str, Any]]]:
    """Group steps by target (first appearance order), then deal the groups to roles round-robin.

    Steps that name no target share one group. Within a role the original order is kept, and every
    step lands in exactly one role."""
    if not 1 <= roles <= MAX_ROLES:
        raise ValueError(f"roles must be 1 to {MAX_ROLES}")
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, step in enumerate(steps):
        groups.setdefault(target_of(step), []).append((index, dict(step)))
    count = min(roles, len(groups))
    buckets: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(count)]
    for position, members in enumerate(groups.values()):
        buckets[position % count].extend(members)
    return [[step for _, step in sorted(bucket, key=lambda pair: pair[0])] for bucket in buckets if bucket]


def translate(params: Mapping[str, Any], names: Mapping[str, str]) -> dict[str, Any]:
    """Step params with origin object names replaced by the names they have in the sandbox."""
    out = dict(params)
    for key in OBJECT_KEYS:
        value = out.get(key)
        if isinstance(value, str) and value.strip():
            out[key] = ", ".join(names.get(part.strip(), part.strip()) for part in value.split(","))
    return out


def digest(record: Mapping[str, Any]) -> str:
    """Stable 16-hex digest of one object's record."""
    text = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def versions(records: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Object name -> digest of its record."""
    return {str(record["name"]): digest(record) for record in records}


def changed_versions(old: Mapping[str, str], new: Mapping[str, str]) -> list[str]:
    """Names whose digest differs, appears on one side only, or is missing: the handoff's changed set."""
    return sorted(name for name in set(old) | set(new) if old.get(name) != new.get(name))


def verify_ok(evidence: Sequence[Mapping[str, Any]]) -> tuple[bool, str]:
    """Verify evidence is required: at least one check, and every check passed."""
    if not evidence:
        return False, "没有验证证据"
    failed = [item["op"] for item in evidence if not item.get("ok")]
    if failed:
        return False, f"验证未通过：{', '.join(failed)}"
    return True, ""


def stale_reason(expected: Mapping[str, str | None], current: Mapping[str, str]) -> str:
    """Why a handoff can no longer merge, or '' when it can. expected maps each changed name to the
    digest it started from (None for objects it added)."""
    for name, start in sorted(expected.items()):
        now = current.get(name)
        if start is None and now is not None:
            return f"{name} 已在工作场景中出现"
        if start is not None and now != start:
            return f"{name} 在沙盒启动后被修改或删除"
    return ""


def conflicts(accepted: Sequence[Iterable[str]]) -> list[int]:
    """Indices of handoffs whose changed names overlap an earlier accepted handoff."""
    seen: set[str] = set()
    clashed: list[int] = []
    for index, names in enumerate(accepted):
        names = set(names)
        if names & seen:
            clashed.append(index)
        else:
            seen |= names
    return clashed


@dataclass
class Handoff:
    role: str
    sandbox: str
    input_version: str
    input_objects: dict[str, str]
    steps: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    accepted: bool = False
    reason: str = ""
    status: str = "ready"
    preset: str = ""
    planned: list[dict[str, Any]] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "sandbox": self.sandbox,
            "input_version": self.input_version,
            "input_objects": dict(self.input_objects),
            "steps": list(self.steps),
            "evidence": list(self.evidence),
            "changed": list(self.changed),
            "accepted": self.accepted,
            "reason": self.reason,
            "status": self.status,
            "preset": self.preset,
            "planned": list(self.planned),
            "checks": list(self.checks),
        }

    @staticmethod
    def from_dict(data: Mapping[str, Any]) -> Handoff:
        return Handoff(
            role=data["role"],
            sandbox=data["sandbox"],
            input_version=data["input_version"],
            input_objects=dict(data["input_objects"]),
            steps=list(data["steps"]),
            evidence=list(data["evidence"]),
            changed=list(data["changed"]),
            accepted=bool(data["accepted"]),
            reason=data["reason"],
            status=data["status"],
            preset=data.get("preset", ""),
            planned=list(data.get("planned", [])),
            checks=list(data.get("checks", [])),
        )


def input_version(objects: Mapping[str, str]) -> str:
    """One version for a whole scene: the digest of its object digests in name order."""
    text = json.dumps(sorted(objects.items()))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def judge(handoff: Handoff, step_ok: bool, evidence: Sequence[Mapping[str, Any]]) -> Handoff:
    """Accept only when every step ran and the verify evidence passes."""
    handoff.evidence = [dict(item) for item in evidence]
    if not step_ok:
        handoff.accepted, handoff.reason = False, "有步骤失败"
    else:
        handoff.accepted, handoff.reason = verify_ok(handoff.evidence)
    handoff.status = "accepted" if handoff.accepted else "rejected"
    return handoff
