# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/utils/scene_tools.py
# MRelay 2026-12-14: ported names, viewport and scene-scoped operations.
"""Which viewport tool the Studio picks, shared by the Studio and the tools themselves."""
from __future__ import annotations

from collections.abc import Iterable

import bpy

# The legacy place tool id: its operators now run under the transform tool (``place_tool/op.py``),
# and a workspace still holding it is switched to the transform tool.
PLACE_TOOL = "mrelay.place_tool"
TRANSFORM_TOOL = "mrelay.transform_pro"
SCATTER_TOOL = "mrelay.scatter_tool"
# The Studio's own object tools; any other tool is the user's choice.
AUTO_TOOLS = frozenset({PLACE_TOOL, TRANSFORM_TOOL})


def tool_for_selection(objects: Iterable[bpy.types.Object]) -> str:
    """One tool for every selection: a drag slides it, and holding Ctrl places it on a surface."""
    return "builtin.select_box"


def active_tool_id(context: bpy.types.Context, mode: str = "OBJECT") -> str:
    tool = context.workspace.tools.from_space_view3d_mode(mode, create=False)
    return tool.idname if tool is not None else ""


def set_selection_tool(context: bpy.types.Context) -> bool:
    """Switch back to the Studio's object tool, for tools that hand control back."""
    if context.mode != "OBJECT":
        return False
    desired = tool_for_selection(context.selected_objects)
    if active_tool_id(context) == desired:
        return True
    return "FINISHED" in bpy.ops.wm.tool_set_by_id(name=desired)
