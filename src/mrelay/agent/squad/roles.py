# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/roles/registry.py and roles/models.py (role presets only:
# capabilities, allowed tools, default skills). Persona dialogue, voice, outfits and companion
# features are not carried over.
"""Role presets for squad members. A role limits which operations its steps may run and which
bundled skills it starts with. Pure Python."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RolePreset:
    id: str
    label: str
    capabilities: tuple[str, ...]
    tools: tuple[str, ...]
    skills: tuple[str, ...]


PRESETS: dict[str, RolePreset] = {
    p.id: p
    for p in (
        RolePreset(
            id="builder",
            label="建造 (Builder)",
            capabilities=("基础几何", "结构化建造", "集合与场景整理"),
            tools=("geometry.", "build.", "scene.", "project.place_asset"),
            skills=("scene-layout", "mesh-editing"),
        ),
        RolePreset(
            id="materials",
            label="材质与灯光 (Materials)",
            capabilities=("节点图编辑", "材质", "灯光"),
            tools=("nodes.", "scene.settings", "scene.set_settings", "scene.find"),
            skills=("material-authoring", "lighting-setup", "node-graph-editing"),
        ),
        RolePreset(
            id="animator",
            label="动画 (Animator)",
            capabilities=("关键帧", "帧跳转", "时间线"),
            tools=("shots.", "scene.settings", "scene.set_settings"),
            skills=("animation-keyframes",),
        ),
        RolePreset(
            id="inspector",
            label="验收 (Inspector)",
            capabilities=("场景合同验证", "图片复核", "只读检查"),
            tools=("verify.", "observe.", "image.", "scene.find", "scene.context", "project.blend_summary"),
            skills=("scene-health-check", "delivery-check"),
        ),
    )
}


def preset(role: str) -> RolePreset:
    if role not in PRESETS:
        raise ValueError(f"没有角色预设：{role}（可用：{', '.join(sorted(PRESETS))}）")
    return PRESETS[role]


def allowed(role: str, op_id: str) -> bool:
    """Whether a role may run an operation: its tool entries are id prefixes or exact ids."""
    return any(
        op_id == tool or (tool.endswith(".") and op_id.startswith(tool)) for tool in preset(role).tools
    )


def catalogue() -> list[dict[str, object]]:
    return [
        {
            "id": p.id,
            "label": p.label,
            "capabilities": list(p.capabilities),
            "tools": list(p.tools),
            "skills": list(p.skills),
        }
        for p in PRESETS.values()
    ]
