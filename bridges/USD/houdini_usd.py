# SPDX-License-Identifier: GPL-3.0-only
"""Houdini Solaris: new, unconnected Sublayer LOP. Call attach(path)."""
from pathlib import Path


def attach(path):
    import hou
    from pxr import Usd, UsdGeom

    file = Path(path).expanduser().resolve(strict=True)
    if (not file.is_file() or file.suffix.lower() not in (".usd", ".usda", ".usdc")
            or any(p.endswith(".partial") for p in file.parts)
            or any(char in file.as_posix() for char in "$`\r\n")):
        raise ValueError("请选择完整的 USD 文件，路径不能含表达式")
    net = hou.node("/stage")
    if net is None or not net.isEditable():
        raise RuntimeError("需要可编辑的 /stage 网络")
    source = Usd.Stage.Open(file.as_posix(), load=Usd.Stage.LoadNone)
    if not source or not source.GetPseudoRoot().GetChildren():
        raise ValueError("USD 没有活动的根对象")
    with hou.undos.group("MRelay · USD Sublayer"):
        node = net.createNode("sublayer", node_name="MRelay_USD", force_valid_node_name=True)
        try:
            node.parm("filepath1").set(file.as_posix())
            node.moveToGoodPosition()
            stage = node.stage()
            if not stage or node.errors() or not stage.GetPseudoRoot().GetChildren():
                raise RuntimeError("USD 组合失败，请检查图层及其依赖")
            for label, get in [("upAxis", UsdGeom.GetStageUpAxis),
                               ("metersPerUnit", UsdGeom.GetStageMetersPerUnit)]:
                if get(stage) != get(source):
                    print("MRelay: %s source=%s stage=%s; check transforms." %
                          (label, get(source), get(stage)))
            for warning in node.warnings():
                print("MRelay:", warning)
            return node
        except Exception:
            node.destroy()
            raise
