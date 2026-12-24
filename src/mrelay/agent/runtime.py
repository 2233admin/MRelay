# SPDX-License-Identifier: GPL-3.0-only
"""The paths and policies operations need. Blender sets it on register; tests set it directly."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..core import egress, procenv


@dataclass(frozen=True)
class Runtime:
    project_root: Path
    egress: egress.Policy
    processes: procenv.Policy
    llm_port: int
    model: str = ""

    @property
    def log_path(self) -> Path:
        return self.project_root / ".mrelay" / "runs.jsonl"


_current: Runtime | None = None


def set_runtime(runtime: Runtime | None) -> None:
    global _current
    _current = runtime


def current() -> Runtime:
    if _current is None:
        raise RuntimeError("MRelay runtime is not configured; open the project in Blender first")
    return _current
