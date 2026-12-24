# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/ops/asset_drop.py and src/ops/external_asset_drop.py (file drop into view).
# Blender's FileHandler gives native drag and drop; the drop runs the registry operation library.drop.
"""Viewport drag-and-drop for library assets (Blender 5.x FileHandler)."""

from __future__ import annotations

import bpy
from bpy_extras import view3d_utils

from ..blender import prefs
from ..core.ops import REGISTRY


class MRELAY_OT_asset_file_drop(bpy.types.Operator):
    bl_idname = "mrelay.asset_file_drop"
    bl_label = "拖入资产"
    bl_description = "把拖入视口的文件入库，并放到指针下的表面"
    bl_options = {"INTERNAL"}  # noqa: RUF012

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE", "HIDDEN"})

    def invoke(self, context, event):
        params: dict = {"source": self.filepath}
        region, rv3d = context.region, context.region_data
        if region is not None and rv3d is not None and context.area and context.area.type == "VIEW_3D":
            point = (event.mouse_region_x, event.mouse_region_y)
            origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, point)
            direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, point)
            params.update(
                has_ray=True,
                ox=float(origin.x),
                oy=float(origin.y),
                oz=float(origin.z),
                dx=float(direction.x),
                dy=float(direction.y),
                dz=float(direction.z),
            )
        return self._run(context, params)

    def execute(self, context):
        return self._run(context, {"source": self.filepath})

    def _run(self, context, params):
        result = REGISTRY.invoke(
            "library.drop",
            params,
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
