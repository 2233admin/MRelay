# SPDX-License-Identifier: GPL-3.0-only
"""Copies bundled and project Skills into <project>/.claude/skills for Claude Code. No bpy."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ...core.ops import inside
from .models import SkillParseError
from .parser import parse_skill_file

BUNDLED = Path(__file__).resolve().parent / "bundled"
PROJECT_SKILLS = Path(".mrelay") / "skills"
TARGET = Path(".claude") / "skills"


@dataclass
class Export:
    written: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)


def _sources(root: Path, bundled: Path) -> list[Path]:
    """Bundled first, then project skills, so a project skill of the same name replaces the bundled copy."""
    found: list[Path] = []
    for base in (bundled, root / PROJECT_SKILLS):
        if base.is_dir():
            found.extend(
                sorted(child for child in base.iterdir() if child.is_dir() and not child.is_symlink())
            )
    return found


def export_skills(root: Path, *, bundled: Path = BUNDLED, overwrite: bool = False) -> Export:
    root = Path(root)
    target_root = inside(root / TARGET, root)
    report = Export()
    written_now: set[str] = set()
    for folder in _sources(root, bundled):
        manifest = folder / "SKILL.md"
        if not manifest.is_file():
            continue
        try:
            name = parse_skill_file(manifest, source="user").name
        except SkillParseError:
            report.invalid.append(folder.name)
            continue
        destination = inside(target_root / name, root)
        if name not in written_now and destination.exists() and not overwrite:
            report.skipped.append(name)
            continue
        if destination.exists():
            shutil.rmtree(destination)
        target_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(folder, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if name not in written_now:
            report.written.append(name)
        written_now.add(name)
    return report
