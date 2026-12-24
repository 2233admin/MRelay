# SPDX-License-Identifier: GPL-3.0-only
import json
import re

# Tripo InfHeartOS src/studio/agent/visibility/replay_timeline.py
# MRelay 2026-12-14: extracted Timeline for snapshot playback.
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Timeline:
    lanes: tuple[str, ...]
    clips: tuple[str, ...]
    starts: tuple[float, ...]
    total: float

    def at(self, index: int, fraction: float = 0.0) -> float:
        """The timeline's time at entry ``index``, ``fraction`` of the way through it."""
        if not self.starts:
            return 0.0
        if index >= len(self.starts):
            return self.total
        index = max(0, index)
        end = self.starts[index + 1] if index + 1 < len(self.starts) else self.total
        return self.starts[index] + (end - self.starts[index]) * max(0.0, min(1.0, fraction))

    def index_at(self, time: float) -> int:
        """The entry playing at ``time``."""
        index = 0
        for position, start in enumerate(self.starts):
            if start <= time:
                index = position
        return index


_PLAN = re.compile(r"[0-9a-f]{32}")
_SNAPSHOT = re.compile(r"\d{4}\.blend")


def replay_folder(project_root: Path, plan_id: str) -> Path:
    if not _PLAN.fullmatch(plan_id):
        raise ValueError("plan_id is not a valid plan id")
    return Path(project_root) / ".mrelay" / "replay" / plan_id


def frames(folder: Path) -> list[dict]:
    """Recorded snapshots in playback order. File names must be the generated ones only."""
    path = Path(folder) / "frames.json"
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 16 * 1024**2:
        raise ValueError("no replay recorded for this plan")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("replay index is empty or invalid")
    for row in rows:
        if not isinstance(row, dict) or not _SNAPSHOT.fullmatch(str(row.get("file", ""))):
            raise ValueError("replay index has an invalid snapshot name")
        if not isinstance(row.get("scene"), str) or not isinstance(row.get("role"), str):
            raise ValueError("replay index has an invalid entry")
    return rows
