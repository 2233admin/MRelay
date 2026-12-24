# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/background_blender.py (job ids, argument list, output location).
"""Background Blender build: job ids and the fixed command line. Pure Python."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

_JOB = re.compile(r"[0-9a-f]{12}")
WORKER_NAME = "worker.py"


def new_job() -> str:
    return os.urandom(6).hex()


def valid_job(value: str) -> bool:
    return bool(_JOB.fullmatch(value))


def argv(binary: str, worker: Path, spec: Path, out: Path) -> list[str]:
    """Blender in background, a fixed script, and the two file paths after "--". No other code runs."""
    if not Path(binary).is_absolute():
        raise ValueError("Blender 路径必须是绝对路径")
    return [
        binary,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(worker),
        "--",
        str(spec),
        str(out),
    ]


def state(returncode: int | None, out_exists: bool) -> str:
    """running while there is no exit code; done only with exit 0 and a saved file; failed otherwise."""
    if returncode is None:
        return "running"
    return "done" if returncode == 0 and out_exists else "failed"


def paths(folder: Path, names: Sequence[str] = ("spec.json", "result.blend")) -> tuple[Path, Path]:
    spec, out = (folder / name for name in names)
    return spec, out
