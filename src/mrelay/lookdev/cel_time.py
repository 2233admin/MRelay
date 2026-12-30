# SPDX-License-Identifier: GPL-3.0-only
"""Shooting on twos and threes: a drawing stands for two or three frames, while the camera moves in every one.

Each curve gets a Stepped modifier, so the keys stay as the animator set them and the hold comes off again.
"""

from __future__ import annotations

from bpy_extras import anim_utils

HOLD = "MRelay 拍数"


def _own(owner):
    data = getattr(owner, "animation_data", None)
    bag = anim_utils.animdata_get_channelbag_for_assigned_slot(data) if data and data.action else None
    return list(bag.fcurves) if bag else []


def curves(obj):
    """Every animation curve that moves this object: its own, its data's and its shape keys'."""
    return [c for owner in (obj, obj.data, getattr(obj.data, "shape_keys", None)) for c in _own(owner)]


def everything(obj):
    """The object with what moves it: its parents and the rigs of its modifiers and constraints."""
    out, todo = [], [obj]
    while todo:
        one = todo.pop()
        if one is None or one in out or one.type == "CAMERA":
            continue
        out.append(one)
        todo.append(one.parent)
        todo.extend(
            getattr(m, "object", None) for m in one.modifiers if m.type in {"ARMATURE", "LATTICE", "HOOK"}
        )
        todo.extend(getattr(c, "target", None) for c in one.constraints)
    return out


def hold(curve, step, start):
    """step: frames a drawing stands, 1 for a new one in each frame."""
    mod = next((m for m in curve.modifiers if m.name == HOLD), None)
    if step <= 1:
        if mod is not None:
            curve.modifiers.remove(mod)
        return
    if mod is None:
        mod = curve.modifiers.new("STEPPED")
        mod.name = HOLD
    mod.frame_step, mod.frame_offset = step, start
