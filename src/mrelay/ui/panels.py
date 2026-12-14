from __future__ import annotations

import bpy

from ..blender import prefs


class MRELAY_PT_main(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"
    bl_label = "MRelay"

    def draw(self, context):
        p = prefs.get()
        col = self.layout.column()
        row = col.row(align=True)
        row.label(text=p.project_root, icon="FILE_FOLDER")
        row.operator("mrelay.project_set_root", text="", icon="FILEBROWSER")
        col.label(
            text="联网已开启" if bpy.app.online_access else "联网已关闭",
            icon="WORLD" if bpy.app.online_access else "UNLINKED",
        )


classes = (MRELAY_PT_main,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
