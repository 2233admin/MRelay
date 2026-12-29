# SPDX-License-Identifier: GPL-3.0-only
"""The binding standard: MetaHuman joint and control names for the doll rig. No bpy. See docs/绑定规范.md."""

from __future__ import annotations

import numpy as np

# The doll's own bone -> the MetaHuman joints that share its length, from its head to its tail.
JOINTS = {
    "hips": ("pelvis",),
    "spine": ("spine_01", "spine_02"),
    "chest": ("spine_03", "spine_04", "spine_05"),
    "neck": ("neck_01", "neck_02"),
    "head": ("head",),
    "shoulder": ("clavicle",),
    "upper_arm": ("upperarm",),
    "forearm": ("lowerarm",),
    "hand": ("hand",),
    "thigh": ("thigh",),
    "shin": ("calf",),
    "foot": ("foot", "ball"),
}
PREFIX = "CTRL_expressions."
# Shape key -> (raw control, side); side is +1 for the character's left (+X), 0 for the whole face.
CONTROLS = {
    "eyeBlink": (("eyeBlinkL", 1), ("eyeBlinkR", -1)),
    "jawOpen": (("jawOpen", 0),),
}
MAX_INFLUENCES = 8


def joints(name: str) -> tuple[str, ...]:
    """MetaHuman joints for one doll bone: upper_arm.L -> (upperarm_l,). Other names come back unchanged."""
    base, _, side = name.partition(".")
    if base not in JOINTS or side not in ("", "L", "R"):
        return (name,)
    return tuple(f"{j}_{side.lower()}" if side else j for j in JOINTS[base])


def skeleton(bones):
    """The doll skeleton cut into MetaHuman joints, under a root on the ground."""
    top = max(max(b[2][2], b[3][2]) for b in bones)
    out = [("root", None, (0.0, 0.0, 0.0), (0.0, 0.0, top * 0.05))]
    for name, parent, head, tail in bones:
        above = joints(parent)[-1] if parent else "root"
        names = joints(name)
        for i, joint in enumerate(names):
            ends = [
                tuple(
                    a * (1 - t / len(names)) + b * (t / len(names)) for a, b in zip(head, tail, strict=True)
                )
                for t in (i, i + 1)
            ]
            out.append((joint, above, *ends))
            above = joint
    return out


def controls(key: str) -> tuple[tuple[str, int], ...]:
    """Raw controls that drive one shape key. A key outside the standard gets a control of its own name."""
    return tuple((PREFIX + name, side) for name, side in CONTROLS.get(key, ((key, 0),)))


def split(key: str, across, offset):
    """(control, offsets) for each control of a shape key; across is the X of every point at rest.

    The middle belongs half to each side, so both sides together give the whole key.
    """
    for control, side in controls(key):
        share = np.ones(len(across))
        if side:
            share = np.where(across * side > 1e-6, 1.0, np.where(np.abs(across) <= 1e-6, 0.5, 0.0))
        moved = offset * share[:, None]
        if np.abs(moved).max(initial=0) > 1e-7:
            yield control, moved
