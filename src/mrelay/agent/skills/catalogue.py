# SPDX-License-Identifier: GPL-3.0-only
"""Skill catalogue and project config for the UI. Reads Markdown only; no skill code runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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


def catalogue(root: Path) -> list[dict[str, Any]]:
    """Read-only rows for the UI: key, name, description, enabled."""
    rows = []
    for skill in registry(root).definitions(include_disabled=True):
        rows.append(
            {
                "key": skill.identifier,
                "name": skill.name,
                "description": skill.description,
                "enabled": skill.enabled,
            }
        )
    return rows
