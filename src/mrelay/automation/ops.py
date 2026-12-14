# SPDX-License-Identifier: GPL-3.0-only
"""Replay: opens the viewer in its own Blender process, launched only through core.procenv."""

from __future__ import annotations

from pathlib import Path

import bpy

from ..agent.runtime import Runtime
from ..core import procenv
from . import logic

VIEWER = Path(__file__).with_name("viewer.py")


def launch_viewer(runtime: Runtime, folder: Path) -> None:
    logic.frames(folder)
    procenv.spawn(
        runtime.processes,
        [
            bpy.app.binary_path,
            "--factory-startup",
            "--disable-autoexec",
            "--offline-mode",
            "--python",
            str(VIEWER),
            "--",
            str(folder),
        ],
        feature="replay",
        quiet=True,
    )
