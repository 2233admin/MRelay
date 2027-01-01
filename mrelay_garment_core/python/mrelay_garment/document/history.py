"""Deterministic SHA-256 state hashing and deep-copy undo/redo/rollback history stack.

Strict DAG Layer L2 (`document`): zero imports from `harness/`, `agent/`, `server/`, or `studio/`.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def canonical_state_hash(spec: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a canonical JSON GarmentSpecV2."""
    canonical = json.dumps(
        spec,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


state_hash = canonical_state_hash


@dataclass(frozen=True)
class HistoryEntry:
    """Immutable metadata record for one snapshot in a `HistoryStack`."""

    index: int
    label: str
    command_kind: str
    timestamp: str
    state_hash: str
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "label": self.label,
            "command_kind": self.command_kind,
            "timestamp": self.timestamp,
            "state_hash": self.state_hash,
            "summary": copy.deepcopy(self.summary),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HistoryEntry:
        return cls(
            index=int(data["index"]),
            label=str(data["label"]),
            command_kind=str(data.get("command_kind", "edit")),
            timestamp=str(data.get("timestamp", "")),
            state_hash=str(data["state_hash"]),
            summary=copy.deepcopy(data.get("summary") or {}),
        )


class HistoryStack:
    """Linear branching-truncating undo/redo/rollback stack storing bit-exact deep-copied specs."""

    def __init__(self) -> None:
        self._entries: list[HistoryEntry] = []
        self._snapshots: list[dict[str, Any]] = []
        self._cursor: int = -1

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def can_undo(self) -> bool:
        return self._cursor > 0

    @property
    def can_redo(self) -> bool:
        return 0 <= self._cursor < (len(self._entries) - 1)

    @property
    def current_hash(self) -> str | None:
        if 0 <= self._cursor < len(self._entries):
            return self._entries[self._cursor].state_hash
        return None

    def __len__(self) -> int:
        return len(self._entries)

    def push(
        self,
        spec: dict[str, Any],
        label: str,
        command_kind: str = "edit",
        summary: dict[str, Any] | None = None,
    ) -> HistoryEntry:
        """Push a deep copy of `spec`, truncating any forward redo branch beyond `cursor`."""
        if self._cursor < len(self._entries) - 1:
            self._entries = self._entries[: self._cursor + 1]
            self._snapshots = self._snapshots[: self._cursor + 1]

        snap = copy.deepcopy(spec)
        h = canonical_state_hash(snap)
        entry = HistoryEntry(
            index=len(self._entries),
            label=str(label),
            command_kind=str(command_kind),
            timestamp=datetime.now(timezone.utc).isoformat(),
            state_hash=h,
            summary=copy.deepcopy(summary) if summary else {},
        )
        self._entries.append(entry)
        self._snapshots.append(snap)
        self._cursor = entry.index
        return entry

    def current_spec(self) -> dict[str, Any]:
        if self._cursor < 0 or self._cursor >= len(self._snapshots):
            raise IndexError("HistoryStack is empty.")
        return copy.deepcopy(self._snapshots[self._cursor])

    def undo(self) -> dict[str, Any]:
        """Step backward one entry and return a deep copy of the restored spec."""
        if not self.can_undo:
            raise IndexError("Nothing to undo (already at initial history entry).")
        self._cursor -= 1
        return copy.deepcopy(self._snapshots[self._cursor])

    def redo(self) -> dict[str, Any]:
        """Step forward one entry and return a deep copy of the restored spec."""
        if not self.can_redo:
            raise IndexError("Nothing to redo (already at latest history entry).")
        self._cursor += 1
        return copy.deepcopy(self._snapshots[self._cursor])

    def rollback_to(self, index: int) -> dict[str, Any]:
        """Jump cursor to an exact history entry index and return a deep copy of its spec."""
        idx = int(index)
        if idx < 0 or idx >= len(self._entries):
            raise IndexError(
                f"History index {idx} out of range [0, {max(0, len(self._entries) - 1)}]."
            )
        self._cursor = idx
        return copy.deepcopy(self._snapshots[idx])

    def find_index_by_hash(self, hash_prefix: str) -> int:
        """Resolve a full or prefix SHA-256 hash to its latest matching history index."""
        prefix = str(hash_prefix).strip().lower()
        if not prefix:
            raise ValueError("hash_prefix must be non-empty.")
        for entry in reversed(self._entries):
            if entry.state_hash.lower().startswith(prefix):
                return entry.index
        raise KeyError(f"No history entry matching state_hash prefix '{hash_prefix}'.")

    def entries(self) -> list[dict[str, Any]]:
        """Return serialized metadata for all history entries."""
        out: list[dict[str, Any]] = []
        for e in self._entries:
            d = e.to_dict()
            d["is_current"] = e.index == self._cursor
            out.append(d)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full history stack (entries + snapshots) for `.mrproj` persistence."""
        return {
            "cursor": self._cursor,
            "entries": [e.to_dict() for e in self._entries],
            "snapshots": copy.deepcopy(self._snapshots),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HistoryStack:
        stack = cls()
        raw_entries = data.get("entries") or []
        raw_snaps = data.get("snapshots") or []
        if len(raw_entries) != len(raw_snaps):
            raise ValueError("Corrupted history payload: entries and snapshots length mismatch.")
        stack._entries = [HistoryEntry.from_dict(e) for e in raw_entries]
        stack._snapshots = [copy.deepcopy(s) for s in raw_snaps]
        cursor = int(data.get("cursor", len(stack._entries) - 1))
        if stack._entries:
            stack._cursor = max(0, min(cursor, len(stack._entries) - 1))
        else:
            stack._cursor = -1
        return stack


__all__ = [
    "canonical_state_hash",
    "state_hash",
    "HistoryEntry",
    "HistoryStack",
]
