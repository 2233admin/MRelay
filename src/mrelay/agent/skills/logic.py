# SPDX-License-Identifier: GPL-3.0-only
"""Skill listing and project config for the panel. Reads Markdown only; no skill code runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .. import runtime as runtime_mod
from .actions import ACTIONS
from .registry import SkillRegistry


class ProjectConfig:
    def __init__(self, data: dict[str, Any]):
        self.data = data

    def skill_settings(self) -> dict[str, Any]:
        value = self.data.get("skills", {})
        return value if isinstance(value, dict) else {}


def load_config(root: Path) -> dict[str, Any]:
    path = Path(root) / "agent_config.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("agent_config.json must be an object")
    return data


def registry(root: Path) -> SkillRegistry:
    return SkillRegistry(ProjectConfig(load_config(root)))


def list_skills(root: Path | None = None) -> list[dict[str, str]]:
    """Read-only rows for the panel: key, name, detail, and the mapped direct action (or empty)."""
    if root is None:
        root = runtime_mod.current().project_root

    rows = []
    for skill in registry(root).definitions():
        key = skill.identifier
        rows.append(
            {
                "key": key,
                "name": skill.name,
                "detail": skill.description,
                "action": ACTIONS.get(key.removeprefix("bundled/"), ""),
            }
        )
    return rows
