# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/scatter_tool/__init__.py
# MRelay 2026-12-14: ported names, viewport and scene-scoped operations.
"""PlaceHelper scatter_tool migrated: MRelay 散布笔刷 workspace tool."""
from . import op, tool


def register():
    op.register()
    tool.register()


def unregister():
    tool.unregister()
    op.unregister()
