# SPDX-License-Identifier: GPL-3.0-only
"""Update the native backend of an existing unified MRelayStudio installation."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil


def install(studio):
    studio = studio.resolve(strict=True)
    header = studio / "src/ui/internal_header.py"
    native = studio / "native"
    if (studio.name != "MRelayStudio" or not (native / "__init__.py").is_file()
            or not header.is_file() or "class MRELAY_PT_production" not in header.read_text("utf-8")
            or not (studio / "src/acp_settings.py").is_file()):
        raise ValueError("请选择已安装的统一版 MRelayStudio 目录")
    source = Path(__file__).resolve().parents[1] / "MRelay"
    if not (source / "mcp/native/bmcp_bridge.pyd").is_file():
        raise FileNotFoundError("缺少 Rust 桥接组件")
    # AddonPreferences fields must be declared before Blender registers the class.
    prefs = studio / "src/preferences/__init__.py"
    original = prefs.read_bytes()
    anchor = b"    ui_effects_profile: bpy.props.EnumProperty("
    field = b'    mrelay_full_motion_v1: bpy.props.BoolProperty(default=False, options={"HIDDEN"})'
    if original.count(anchor) != 1:
        raise ValueError("Unsupported Studio preferences layout")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    stage = studio / (".stage-" + stamp)
    backup = studio / (".native-backup-" + stamp)
    shutil.copytree(source, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    native.rename(backup)
    try:
        if field not in original:
            shutil.copy2(prefs, studio / (".preferences-backup-" + stamp))
            updated = original.replace(anchor, field + b"\n" + anchor)
            compile(updated, str(prefs), "exec")
            temp = stage / ".preferences-new"
            temp.write_bytes(updated)
            temp.replace(prefs)
        stage.rename(native)
    except (OSError, SyntaxError):
        backup.rename(native)
        raise
    print("Studio backend:", native)
    print("Previous backend:", backup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio", type=Path)
    install(parser.parse_args().studio)
