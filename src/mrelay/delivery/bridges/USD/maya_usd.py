# SPDX-License-Identifier: GPL-3.0-only
"""Maya USD: create a new proxy, preserving existing geometry and selection."""
from pathlib import Path


def attach(path):
    from maya import cmds
    file = Path(path).expanduser().resolve(strict=True)
    if (not file.is_file() or file.suffix.lower() not in (".usd", ".usda", ".usdc")
            or any(p.endswith(".partial") for p in file.parts)):
        raise ValueError("请选择完整的 USD 文件")
    if not cmds.pluginInfo("mayaUsdPlugin", query=True, loaded=True):
        raise RuntimeError("请先在 Maya 插件管理器加载 mayaUsdPlugin")
    from pxr import Usd
    import mayaUsd.ufe
    source = Usd.Stage.Open(file.as_posix(), load=Usd.Stage.LoadNone)
    if not source or not source.GetPseudoRoot().GetChildren():
        raise ValueError("USD 没有活动的根对象")
    cmds.undoInfo(openChunk=True, chunkName="MRelay USD Stage")
    parent = None
    try:
        parent = cmds.createNode("transform", name="MRelay_USD#", skipSelect=True)
        shape = cmds.createNode("mayaUsdProxyShape", name="MRelay_USDShape#",
                                parent=parent, skipSelect=True)
        shape = cmds.ls(shape, long=True)[0]
        cmds.setAttr(shape+".filePath", file.as_posix(), type="string")
        if cmds.objExists(shape+".shareStage"):
            cmds.setAttr(shape+".shareStage", False)
        if cmds.objExists("time1.outTime") and not cmds.connectionInfo(shape+".time", isDestination=True):
            cmds.connectAttr("time1.outTime", shape+".time")
        stage = mayaUsd.ufe.getStage(shape)
        if not stage or not stage.GetPseudoRoot().GetChildren():
            raise RuntimeError("Maya USD 未装载有效场景")
        return shape
    except Exception:
        if parent and cmds.objExists(parent):
            cmds.delete(parent)
        raise
    finally:
        cmds.undoInfo(closeChunk=True)
