# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/studio/agent/visibility/replay_timeline.py
# MRelay 2026-12-14: extracted Timeline for snapshot playback.
from dataclasses import dataclass
@dataclass(frozen=True)
class Timeline:
    lanes: tuple[str, ...]
    clips: tuple[str, ...]
    starts: tuple[float, ...]
    total: float

    def at(self, index: int, fraction: float = 0.) -> float:
        """The timeline's time at entry ``index``, ``fraction`` of the way through it."""
        if not self.starts:
            return 0.
        if index >= len(self.starts):
            return self.total
        index = max(0, index)
        end = self.starts[index + 1] if index + 1 < len(self.starts) else self.total
        return self.starts[index] + (end - self.starts[index]) * max(0., min(1., fraction))

    def index_at(self, time: float) -> int:
        """The entry playing at ``time``."""
        index = 0
        for position, start in enumerate(self.starts):
            if start <= time:
                index = position
        return index


