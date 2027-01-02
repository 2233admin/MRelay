# SPDX-License-Identifier: GPL-3.0-only
"""Skill direct actions mapped to registered operation ids; skills without one are listed in DROPPED."""

from __future__ import annotations

ACTIONS: dict[str, str] = {
    "mmd-character": "mmd.inspect",
    "mesh-editing": "geometry.add_modifier",
    "product-rendering": "shots.still",
    "lighting-setup": "lighting.three_point",
    "scene-replication": "sheet.add_image",
    "ai-studio-asset-loader": "project.import_file",
    "create-agent-content": "skills.save_content",
    "create-role": "skills.save_content",
    "create-team": "skills.save_content",
    "create-command-set": "skills.save_content",
    "create-workflow": "skills.save_content",
    "scene-layout": "geometry.layout",
    "lookdev-turntable": "shots.create_shot",
    "model-reveal": "project.place_asset",
    "toon-rendering": "lookdev.toon_apply",
}

DROPPED = (
    "character-modeling",
    "hair-modeling",
    "hair-four-view",
    "procedural-assets",
    "scene-health-check",
    "render-troubleshooting",
    "blender-scripting-guidelines",
    "uv-and-texture-baking",
    "material-authoring",
    "animation-keyframes",
    "node-graph-editing",
    "addon-development",
    "computer-use",
    "shot-breakdown",
    "delivery-check",
    "mrelay-3d-rsi-modeling",
)


def op_for(skill: str) -> str:
    key = skill.removeprefix("bundled/")
    if key not in ACTIONS:
        raise ValueError(f"技能 {key} 没有可执行的直接动作")
    return ACTIONS[key]
