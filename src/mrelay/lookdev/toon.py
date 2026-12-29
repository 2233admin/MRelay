# SPDX-License-Identifier: GPL-3.0-only
"""Toon looks: which part a name means and the shading values of each part. No bpy here.

The feature list follows TalosShader (nekochan1122); nodes and values are our own.
"""

from __future__ import annotations

import re

PARTS = ("skin", "face", "hair", "cloth", "metal", "eye", "brow")


def _set(words: str) -> frozenset[str]:
    return frozenset(words.split())


# Checked in this order, so "eyebrow" is a brow and "face_hair" is hair.
_WORDS: tuple[tuple[str, frozenset[str], tuple[str, ...]], ...] = (
    (
        "brow",
        _set("brow brows eyebrow eyebrows lash lashes eyelash eyelashes eyeline"),
        ("眉", "睫"),
    ),
    (
        "eye",
        _set("eye eyes iris pupil pupils sclera eyeball eyeballs eyewhite"),
        ("眼", "瞳"),
    ),
    (
        "hair",
        _set("hair bangs fringe ponytail ahoge braid braids twintail"),
        ("发", "刘海", "辫"),
    ),
    (
        "metal",
        _set("metal gold silver steel iron brass buckle zipper chain"),
        ("金属", "扣", "链"),
    ),
    ("face", _set("face head mouth nose"), ("脸", "头", "嘴")),
    (
        "skin",
        _set("skin body arm arms hand hands leg legs neck torso ear ears foot feet"),
        ("皮肤", "素体", "身体", "手", "腿", "脖", "耳"),
    ),
)

# Shade Tint colours the shaded side; Round is how far the normals follow a ball round the head.
_BASE = {
    "Shade Tint": (0.62, 0.58, 0.74, 1.0),
    "Threshold": 0.5,
    "Softness": 0.03,
    "Deep Shade": 0.25,
    "Cast Shadow": 1.0,
    "Edge Glow": 0.0,
    "Specular": 0.0,
    "Specular Size": 0.3,
    "Hair Ring": 0.0,
    "Ring Width": 0.12,
    "Metal": 0.0,
    "Rim": 0.25,
    "Rim Width": 0.25,
    "Round": 0.0,
    "Flat": 0.0,
    "Fill": 1.0,
}
PRESETS: dict[str, dict] = {
    "skin": _BASE
    | {"Shade Tint": (0.86, 0.6, 0.58, 1.0), "Softness": 0.05, "Edge Glow": 0.35, "Deep Shade": 0.12},
    "face": _BASE
    | {
        "Shade Tint": (0.88, 0.62, 0.6, 1.0),
        "Softness": 0.04,
        "Edge Glow": 0.35,
        "Deep Shade": 0.0,
        "Round": 0.85,
        "Rim": 0.0,
    },
    "hair": _BASE | {"Hair Ring": 0.45, "Rim": 0.3},
    "cloth": _BASE | {"Specular": 0.08, "Specular Size": 0.45},
    "metal": _BASE | {"Metal": 1.0, "Specular": 0.9, "Specular Size": 0.2, "Rim": 0.4},
    "eye": _BASE | {"Flat": 0.85, "Rim": 0.0, "Cast Shadow": 0.5},
    "brow": _BASE | {"Flat": 1.0, "Rim": 0.0},
}
# These draw their own lines or sit flush on the face, where a hull would show as a dark blob.
NO_OUTLINE = frozenset({"eye", "brow"})


def _tokens(name: str) -> set[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return {t.lower() for t in re.split(r"[^A-Za-z]+", spaced) if t}


def detect_part(*names: str) -> str | None:
    """The part the first telling name stands for; None when none of them says."""
    for name in names:
        tokens = _tokens(name)
        for part, words, chinese in _WORDS:
            if tokens & words or any(c in name for c in chinese):
                return part
    return None


def linear(value: str) -> tuple[float, float, float, float]:
    """#RRGGBB as the linear colour Blender's sockets hold."""
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError("颜色需为 #RRGGBB")
    srgb = [int(value[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb)
    return (r, g, b, 1.0)
