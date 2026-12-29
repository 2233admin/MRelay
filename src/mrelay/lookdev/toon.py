# SPDX-License-Identifier: GPL-3.0-only
"""Toon looks: which part a name means and the shading values of each part. No bpy here.

The first features follow TalosShader (nekochan1122); lines and hatching follow what PSOFT Pencil+ offers,
light handling what Goo Engine does in its own build. Nodes and values are our own.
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
        "cloth",
        _set(
            "cloth clothes shirt skirt dress glove gloves sleeve sleeves sock socks stocking stockings shoe "
            "shoes boot boots hat cap ribbon bow belt coat jacket pants bag lace collar"
        ),
        ("衣", "裙", "裤", "袜", "鞋", "靴", "手套", "袖", "帽", "饰", "领", "腰带", "丝带", "蝴蝶结"),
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
    "Deep Step": 0.3,
    "Wobble": 0.0,
    "Wobble Scale": 8.0,
    "Hatch": 0.0,
    "Hatch Scale": 60.0,
    "Contact": 0.6,
    "Cast Shadow": 1.0,
    "Edge Glow": 0.0,
    "Specular": 0.0,
    "Specular Size": 0.3,
    "Hair Ring": 0.0,
    "Ring Width": 0.12,
    "Metal": 0.0,
    "Rim": 0.15,
    "Rim Width": 0.25,
    "Reflection": 0.0,
    "Roughness": 0.3,
    "Strand Shine": 0.0,
    "Strand Width": 0.12,
    "Sheen": 0.0,
    "Edge Light": 0.0,
    "Round": 0.0,
    "Flat": 0.0,
    "Fill": 1.0,
}
# What only the Blender material does, and its neutral value. Kept in look.json, not in the MaterialX graph.
EXTRAS = {
    "Occlusion": 1.0,
    "Shine Mask": 1.0,
    "Strand UV": 0.0,
    "Line Map": 0.0,
    "Line Map Use": 0.0,
    "Lit Gain": 1.0,
    "Keep Hue": 0.0,
    "Shade Table Use": 0.0,
    "Ramp Use": 0.0,
    "Ramp Alpha": 0.0,
    "Shine Shift": 0.0,
    "Second Shift": 0.2,
    "Shine Fade": 0.0,
    "Second Gap": 0.0,
    "Shine Ramp Use": 0.0,
    "Strand Lines": 0.0,
    "Line Scale": 90.0,
    "Strand Detail": 0.0,
    "Strand Scale": 40.0,
    "Eye Shade": 0.0,
    "Eye Glow": 0.0,
    "Eye Height": 1.0,
    "Clear": 0.0,
    "Iridescence": 0.0,
    "Iridescence Scale": 1.5,
    "Scatter": 0.0,
    "World Tint": 0.0,
    "Sky Shade": 0.0,
    "Shade Gain": 1.0,
    "Metal Range": 0.0,
    "Metal Shine": 0.0,
    "Metal Real": 0.0,
    "Metal Wide": 0.3,
    "Metal Grain": 0.0,
    "Metal Brushed": 0.0,
    "Metal Flakes": 0.0,
    "Metal Coat": 0.0,
    "Metal Worn": 0.0,
    "Metal Film": 0.0,
    "Metal Studio": 0.6,
    "Metal Scale": 40.0,
    "Self Shadow": 1.0,
    "Near Shadow": 0.0,
    "Near Shadow Length": 0.02,
    "Light Group": 0.0,
    "Face Shape": 0.0,
    "Eye Level": -0.1,
    "Sky Light": 0.0,
    "Shade Form": 0.0,
    "Shadow Fringe": 0.0,
    "Shadow Rough": 0.0,
    "Shade Wash": 0.0,
    "Thin": 0.0,
}
EXTRA_COLORS = {
    "Metal Color": (0.8, 0.5, 0.2),
    "Metal Edge": (1.0, 1.0, 1.0),
    "Shade Light": (1.0, 1.0, 1.0),
    "World Color": (1.0, 1.0, 1.0),
    "Film Shade": (1.0, 1.0, 1.0),
    "Fringe Color": (0.7, 0.2, 0.1),
    "Film Bounce": (1.0, 1.0, 1.0),
    "Shine Color": (1.0, 1.0, 1.0),
    "Second Color": (1.0, 1.0, 1.0),
}
RAMP_SOCKETS = ("Ramp", "Shine Ramp")
# From shade (0) to light (1), as #RRGGBB. Grey changes nothing; a colour tints the edge there.
RAMPS = {
    "skin": ((0.36, "#808080"), (0.48, "#E89880"), (0.55, "#FFC0A8"), (0.64, "#FFFFFF")),
    "hair": ((0.32, "#606060"), (0.48, "#C04A58"), (0.62, "#E8B4B4"), (0.75, "#FFFFFF")),
    # How the first highlight fills up: nothing, then at once a cool band, so its edge is clean.
    "shine": ((0.55, "#000000"), (0.74, "#6F86B0"), (0.86, "#8C94C4"), (1.0, "#B4B0E0")),
    "cloth": ((0.42, "#707070"), (0.485, "#B8402C"), (0.515, "#E07A50"), (0.56, "#FFFFFF")),
}
PART_RAMPS = {"skin": "skin", "face": "skin", "hair": "hair", "cloth": "cloth"}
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
        "Contact": 0.0,
        "Face Shape": 1.0,
    },
    "hair": _BASE | {"Hair Ring": 0.45, "Rim": 0.18},
    "cloth": _BASE | {"Specular": 0.08, "Specular Size": 0.45},
    "metal": _BASE
    | {
        "Metal": 1.0,
        "Specular": 0.9,
        "Specular Size": 0.2,
        "Rim": 0.4,
        "Reflection": 0.6,
        "Roughness": 0.22,
    },
    "eye": _BASE | {"Flat": 0.85, "Rim": 0.0, "Cast Shadow": 0.5, "Contact": 0.0},
    "brow": _BASE | {"Flat": 1.0, "Rim": 0.0, "Contact": 0.0},
}
# Two house styles. "cel" is the flat anime cel above. "pbr" is what Arknights: Endfield stands for: the same
# drawn shade colours over softer edges, with the metalness and roughness of the source and real reflections.
STYLES = ("cel", "pbr")
_PBR = {
    "Softness": 0.12,
    "Specular": 0.0,
    "Reflection": 1.0,
    "Roughness": 0.5,
    "Contact": 0.8,
    "Rim": 0.1,
    "Metal Shine": 1.0,
    "Sky Shade": 0.8,
    "Sky Light": 1.0,
    "Shade Gain": 1.4,
    "Metal Real": 0.25,
    "Shade Light": (0.95, 0.99, 1.08, 1.0),  # the sky fills the shade
}
_PBR_PARTS: dict[str, dict] = {
    "skin": {
        "Threshold": 0.58,
        "Sky Shade": 0.0,  # chin and collar would take the neck into the dark
        "Deep Shade": 0.0,
        "Sky Light": 0.0,
        "Shade Gain": 1.85,
        "Softness": 0.16,
        "Edge Glow": 0.2,
        "Ramp Use": 0.9,
        "Keep Hue": 0.5,
        "Lit Gain": 2.3,
        "Reflection": 0.4,
        "Roughness": 0.45,
    },
    "face": {
        "Sky Shade": 0.0,  # it would show every bump of the normals
        "Sky Light": 0.0,
        "Shade Gain": 1.85,
        "Softness": 0.1,
        "Edge Glow": 0.2,
        "Ramp Use": 0.7,
        "Keep Hue": 0.5,
        "Lit Gain": 2.7,
        "Reflection": 0.3,
        "Contact": 0.0,
        "Rim": 0.0,
    },
    "hair": {
        "Softness": 0.14,
        "Hair Ring": 0.0,
        "Lit Gain": 1.45,
        "Shade Gain": 1.75,
        "Sky Light": 0.6,
        "Line Scale": 150.0,
        "Strand Shine": 0.5,
        "Strand Width": 0.1,
        "Strand Detail": 0.12,
        "Shine Shift": 0.18,
        "Second Shift": 0.14,
        "Shine Fade": 1.0,
        "Second Gap": 1.0,
        "Shine Ramp Use": 1.0,
        "Second Color": (1.0, 0.9, 0.65, 1.0),
        "Strand Lines": 0.3,
        "Ramp Use": 0.8,
        "Shade Tint": (0.5, 0.48, 0.52, 1.0),
        "Shade Light": (0.93, 1.12, 1.3, 1.0),
        "Keep Hue": 0.7,
        "Reflection": 0.05,
        "Roughness": 0.4,
    },
    "cloth": {
        "Threshold": 0.62,
        "Reflection": 0.5,
        "Ramp Use": 0.6,
        "Keep Hue": 0.9,
        "Lit Gain": 2.2,
        "Sky Light": 0.4,
        "Sky Shade": 0.9,
        "Shade Form": 0.6,
        "Shade Gain": 0.95,
        "Deep Shade": 0.0,
        # Buttons and buckles are dark with bright edges, as drawn; toon_metal_kind brings the mirror back.
        "Metal Real": 0.1,
        "Metal Studio": 0.2,
    },
    "metal": {"Roughness": 0.25, "Rim": 0.2, "Metal Real": 0.8},
    "eye": {"Sky Light": 0.0, "Reflection": 0.6, "Roughness": 0.05, "Contact": 0.0, "Rim": 0.0},
    "brow": {"Sky Light": 0.0, "Reflection": 0.0, "Contact": 0.0, "Rim": 0.0},
}


# Measured colours of clean metal head on, linear Rec.709, and what the surface adds to it.
METALS: dict[str, dict] = {
    "gold": {"color": (1.0, 0.766, 0.336), "Metal Edge": (1.0, 0.98, 0.78), "Roughness": 0.18},
    "silver": {"color": (0.972, 0.96, 0.915), "Roughness": 0.14},
    "copper": {"color": (0.955, 0.638, 0.538), "Metal Edge": (1.0, 0.95, 0.9), "Roughness": 0.2},
    "chrome": {"color": (0.55, 0.556, 0.554), "Roughness": 0.03, "Metal Wide": 0.0},
    "steel": {
        "color": (0.56, 0.57, 0.58),
        "Roughness": 0.32,
        "Metal Grain": 0.75,
        "Metal Brushed": 0.75,
        "Metal Scale": 12.0,
    },
    "iron": {"color": (0.13, 0.13, 0.14), "Roughness": 0.42, "Metal Wide": 0.7, "Metal Worn": 0.25},
    "bronze": {
        "color": (0.71, 0.47, 0.26),
        "Metal Edge": (1.0, 0.9, 0.7),
        "Roughness": 0.3,
        "Metal Worn": 0.7,
    },
    "titanium": {"color": (0.54, 0.5, 0.45), "Roughness": 0.22, "Metal Film": 88.0},
    "paint": {
        "color": (0.45, 0.02, 0.03),
        "Roughness": 0.38,
        "Metal Flakes": 0.6,
        "Metal Coat": 1.0,
        "Metal Scale": 60.0,
    },
}


def preset(part: str, style: str = "cel") -> dict:
    """All a part sets. What only other parts or the other style set goes back to neutral."""
    every = {name for table in (*PRESETS.values(), _PBR, *_PBR_PARTS.values()) for name in table}
    neutral = {name: value for name, value in (EXTRAS | EXTRA_COLORS).items() if name in every}
    return neutral | PRESETS[part] | (_PBR | _PBR_PARTS[part] if style == "pbr" else {})


# These draw their own lines or sit flush on the face, where a hull would show as a dark blob.
NO_OUTLINE = frozenset({"eye", "brow"})


_IRIS = (_set("iris pupil eye eyes eyeball"), ("瞳", "虹膜", "眼珠"))
_WHITE = (_set("sclera white"), ("眼白", "巩膜"))
_CORNEA = (_set("cornea lens"), ("角膜",))
_SHINE = (_set("shine highlight spark sparkle glint shadow lash lashes"), ("高光", "睫", "影"))


def eye_layer(name: str) -> dict:
    """What a layer of the eye does besides its colour, told from the name of its material."""
    tokens = _tokens(name)

    def named(words):
        return bool(tokens & words[0] or any(c in name for c in words[1]))

    if named(_CORNEA):
        return {"Clear": 1.0}
    if named(_SHINE):
        return {}
    if named(_WHITE):
        return {"Eye Shade": 0.35}
    return {"Eye Shade": 0.45, "Eye Glow": 0.5} if named(_IRIS) else {}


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
