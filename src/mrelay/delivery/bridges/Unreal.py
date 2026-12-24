# SPDX-License-Identifier: GPL-3.0-only
"""From the UE Python console, load this module and call import_fbx with a local FBX path."""

from pathlib import Path
from uuid import uuid4

import unreal


def import_fbx(filename):
    path = Path(filename).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() != ".fbx":
        raise ValueError("请选择 Blender 导出的本地 FBX 文件")
    destination = "/Game/MRelay/B_" + uuid4().hex[:12]
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", str(path))
    task.set_editor_property("destination_path", destination)
    task.set_editor_property("replace_existing", False)
    task.set_editor_property("automated", False)
    task.set_editor_property("save", False)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    paths = list(task.get_editor_property("imported_object_paths"))
    if paths:
        unreal.log("MRelay 导入结果：" + ", ".join(paths))
    else:
        unreal.log_warning("尚未返回资产路径，请检查导入窗口或输出日志：" + destination)
    return paths


if __name__ == "__main__":
    unreal.log("MRelay 已加载。请调用 import_fbx(r'完整 FBX 路径')。")
