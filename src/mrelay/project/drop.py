# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/ops/asset_drop.py and src/ops/external_asset_drop.py (file drop into view).
# Blender's FileHandler gives native drag and drop; the drop runs the registry operation library.drop.
"""Viewport drag-and-drop for library assets (Blender 5.x FileHandler)."""

from __future__ import annotations

import bpy

from ..blender import prefs
from ..core.ops import REGISTRY


class MRELAY_OT_asset_file_drop(bpy.types.Operator):
    bl_idname = "mrelay.asset_file_drop"
    bl_label = "拖入资产"
    bl_description = "把拖入视口的文件入库，并放到 3D 光标处"
    bl_options = {"INTERNAL"}  # noqa: RUF012

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE", "HIDDEN"})

    def execute(self, context):
        result = REGISTRY.invoke(
            "library.drop",
            {"source": self.filepath},
            context,
            actor="human",
            log_path=prefs.log_dir() / "runs.jsonl",
        )
        self.report({"INFO"} if result.ok else {"ERROR"}, result.message)
        return {"FINISHED"} if result.ok else {"CANCELLED"}


class MRELAY_FH_asset_drop(bpy.types.FileHandler):
    bl_idname = "MRELAY_FH_asset_drop"
    bl_label = "MRelay 资产"
    bl_import_operator = "mrelay.asset_file_drop"
    bl_file_extensions = ".png;.jpg;.jpeg;.webp;.glb;.obj;.fbx;.stl"

    @classmethod
    def poll_drop(cls, context):
        return bool(context.area and context.area.type == "VIEW_3D")


classes = (MRELAY_OT_asset_file_drop, MRELAY_FH_asset_drop)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
