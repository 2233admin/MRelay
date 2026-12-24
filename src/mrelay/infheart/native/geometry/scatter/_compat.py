# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/scatter_tool/_compat.py
# MRelay 2026-12-14: ported names, viewport and scene-scoped operations.
"""Compatibility with PlaceHelper when both addons are enabled."""
from __future__ import annotations

import bpy


def is_ph_scatter_tool_active(context: bpy.types.Context) -> bool:
    tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
    return bool(tool and getattr(tool, "idname", "") == "ph.scatter_tool")


def is_mrelay_scatter_tool_active(context: bpy.types.Context) -> bool:
    tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
    return bool(tool and getattr(tool, "idname", "") == "mrelay.scatter_tool")


def poll_mrelay_scatter_operators(context: bpy.types.Context) -> bool:
    if is_ph_scatter_tool_active(context):
        return False
    if not is_mrelay_scatter_tool_active(context):
        return False
    return True
