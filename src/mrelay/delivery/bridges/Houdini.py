# SPDX-License-Identifier: GPL-3.0-only
"""Paste into a Python shelf tool in Houdini 22."""

from pathlib import Path
from uuid import uuid4

import hou


def choose(directory=False):
    default = Path.home() / "MRelayProjects" / "default"
    if not directory and (default / "exchange" / "Houdini").is_dir():
        default = default / "exchange" / "Houdini"
    raw = hou.ui.selectFile(
        start_directory=default.as_posix() if default.is_dir() else Path.home().as_posix(),
        title="选择项目根目录或 inbox" if directory else "选择 OBJ、GLB 或 glTF",
        file_type=hou.fileType.Directory if directory else hou.fileType.Any,
        chooser_mode=hou.fileChooserMode.Read,
        collapse_sequences=False,
    )
    if raw:
        return Path(hou.text.expandString(raw)).resolve()


def export_obj():
    nodes = hou.selectedNodes()
    if len(nodes) != 1:
        raise ValueError("请选中一个 SOP 或 Geometry 对象。")
    sop = nodes[0]
    if isinstance(sop, hou.ObjNode):
        sop = sop.displayNode()
    if not isinstance(sop, hou.SopNode):
        raise ValueError("所选对象没有可用的显示 SOP。")
    root = choose(True)
    if not root:
        return
    inbox = root if root.name.lower() == "inbox" else root / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    dest = inbox / ("houdini_" + uuid4().hex + ".obj")
    staging = inbox / ".staging"
    staging.mkdir(exist_ok=True)
    temp = staging / dest.name
    try:
        geometry = sop.geometry()
        if geometry is None:
            raise ValueError("当前帧没有可用几何，请检查显示节点。")
        geometry.saveToFile(temp.as_posix())
        if not temp.stat().st_size:
            raise ValueError("导出的几何文件为空。")
        temp.rename(dest)
    finally:
        temp.unlink(missing_ok=True)
    hou.ui.displayMessage("已导出当前帧的局部几何\n" + str(dest))


def import_geometry():
    path = choose()
    if not path:
        return
    ext = path.suffix.lower()
    if not path.is_file() or ext not in {".obj", ".gltf", ".glb"}:
        raise ValueError("请选择 OBJ、GLB 或 glTF 文件。")
    if "$" in str(path) or "`" in str(path):
        raise ValueError("请移除路径中的美元符号和反引号。")
    with hou.undos.group("MRelay 导入几何"):
        obj = hou.node("/obj").createNode("geo", "mrelay", run_init_scripts=False)
        try:
            reader = obj.createNode("file" if ext == ".obj" else "gltf")
            parm = reader.parm("file") or reader.parm("filename")
            if parm is None:
                parm = next(
                    (p for p in reader.parms() if p.parmTemplate().label().lower() == "gltf file"), None
                )
            if parm is None:
                raise ValueError("找不到读取节点的文件参数。")
            parm.set(path.as_posix())
            reader.setDisplayFlag(True)
            reader.setRenderFlag(True)
            reader.cook(force=True)
            if reader.errors():
                raise ValueError("\n".join(reader.errors()))
            obj.moveToGoodPosition()
        except Exception:
            obj.destroy()
            raise


def run():
    action = hou.ui.displayMessage(
        "MRelay",
        buttons=("导出 OBJ", "导入几何", "取消"),
        default_choice=0,
        close_choice=2,
    )
    try:
        if action == 0:
            export_obj()
        elif action == 1:
            import_geometry()
    except Exception as exc:
        hou.ui.displayMessage(str(exc), severity=hou.severityType.Error)


run()
