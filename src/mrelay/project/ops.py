from __future__ import annotations

from pathlib import Path

import bpy

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result


def _set_root(context, values):
    path = Path(bpy.path.abspath(values["root"])).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    prefs.get().project_root = str(path)
    return Result(True, f"项目目录：{path}", {"root": str(path)})


REGISTRY.add(
    Operation(
        id="project.set_root",
        label="设置项目目录",
        description="选择 MRelay 保存素材、记录和交付文件的目录",
        params=(Param("root", "path", "目录", required=True, subtype="DIR_PATH"),),
        run=_set_root,
        undo=False,
        agent=False,
    )
)
