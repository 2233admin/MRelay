# SPDX-License-Identifier: GPL-3.0-only
"""Update the native backend of an existing unified MRelayStudio installation."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil


def stage_modeling_skill(stage):
    """The native panel and Studio agent use separate skill roots."""
    bundled = stage / "skills" / "bundled"
    target = stage / "agent_skills" / "mesh-workflow"
    shutil.copytree(bundled / "mesh-workflow", target)
    for skill in ("mesh-editing", "scene-health-check"):
        shutil.copyfile(bundled / skill / "SKILL.md", target / "references" / (skill + ".md"))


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
    from studio_bindings import changes
    patches = changes(studio / "src")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    stage = studio / (".stage-" + stamp)
    backup = studio / (".native-backup-" + stamp)
    shutil.copytree(source, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    stage_modeling_skill(stage)
    originals = studio / (".studio-backup-" + stamp)
    applied = []
    native.rename(backup)
    try:
        for target, data in patches.items():
            previous = originals / target.relative_to(studio)
            previous.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, previous)
            temp = stage / ".source-new"
            temp.write_bytes(data)
            temp.replace(target)
            applied.append((previous, target))
        stage.rename(native)
    except OSError:
        for previous, target in reversed(applied):
            shutil.copy2(previous, target)
        backup.rename(native)
        raise
    print("Studio backend:", native)
    print("Previous backend:", backup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio", type=Path)
    install(parser.parse_args().studio)
