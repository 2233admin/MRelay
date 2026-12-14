# SPDX-License-Identifier: GPL-3.0-only
"""Run in Maya's Python Script Editor. Imports into a fresh namespace, no scene save."""
from pathlib import Path
from uuid import uuid4
import maya.cmds as cmds


BUNDLED_PLUGINS = ("fbxmaya", "mayaUsdPlugin")


def _ensure_plugin(name):
    assert name in BUNDLED_PLUGINS, name
    if not cmds.pluginInfo(name, query=True, loaded=True):
        cmds.loadPlugin(name, quiet=True)


def import_fbx():
    base = Path.home() / "MRelayProjects" / "default" / "exchange" / "Maya"
    paths = cmds.fileDialog2(fileMode=1, caption="选择 MRelay 静态 FBX",
                             fileFilter="FBX (*.fbx)",
                             startingDirectory=str(base if base.is_dir() else Path.home()))
    if not paths:
        return []
    file = Path(paths[0]).resolve()
    if file.suffix.lower() != ".fbx" or not file.is_file():
        raise ValueError("请选择本地 FBX 文件")
    _ensure_plugin("fbxmaya")
    namespace = "MRelay_" + uuid4().hex[:12]
    result = cmds.file(file.as_posix(), i=True, type="FBX", namespace=namespace,
                       mergeNamespacesOnClash=False, returnNewNodes=True,
                       executeScriptNodes=False)
    print("MRelay 导入命名空间", namespace, "节点数", len(result or []))
    return result


import_fbx()
