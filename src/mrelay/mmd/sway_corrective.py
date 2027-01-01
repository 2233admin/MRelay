# SPDX-License-Identifier: GPL-3.0-only
"""Guarded relative shape corrections on independent NLA tracks."""

import hashlib
import uuid

import bpy
import numpy as np

from . import sway_action
from .mesh_health import _read
from .rigid_parts import _stamp, _targets

_PREFIX = "MR · 掌指支撑 "
_SKIRT = "MR · 裙摆支撑 "


def _prefix(record):
    return _SKIRT if record.get("kind") == "skirt" else _PREFIX


def _eligible(obj, arm):
    keys = obj.data.shape_keys
    if (
        obj.mode != "OBJECT"
        or obj.data.users != 1
        or obj.override_library
        or obj.library
        or obj.data.library
        or not obj.is_editable
        or not obj.data.is_editable
        or obj.show_only_shape_key
        or not obj.visible_get()
    ):
        return False
    mods = [m for m in obj.modifiers if m.show_viewport or m.show_render]
    if len(mods) != 1 or mods[0].type != "ARMATURE" or mods[0].object != arm or not mods[0].show_viewport:
        return False
    if keys:
        ad = keys.animation_data
        if (
            not keys.use_relative
            or not keys.is_editable
            or keys.library
            or keys.override_library
            or (ad and (ad.use_tweak_mode or not ad.use_nla or any(t.is_solo for t in ad.nla_tracks)))
        ):
            return False
    return True


def _shape_stamp(key):
    h = hashlib.sha256()
    h.update(_read(key.data, "co", 3, np.float32).tobytes())
    h.update(
        repr(
            (
                key.name,
                key.relative_key.name,
                key.vertex_group,
                key.slider_min,
                key.slider_max,
                key.lock_shape,
                key.mute,
                key.interpolation,
            )
        ).encode()
    )
    return h.hexdigest()


def _track(keys, record):
    return sway_action.owned(keys, record)


def _write(obj, record, plans, frames):
    first = frames[0]
    uid = record["uid"]
    if record["basis"]:
        obj.shape_key_add(name="Basis", from_mix=False)
    keys = obj.data.shape_keys
    basis = keys.reference_key
    prefix = _prefix(record) + uid[:6]
    action = bpy.data.actions.new(prefix)
    action["mr_sway_id"] = uid
    track = None
    try:
        slot = action.slots.new(id_type="KEY", name=keys.name)
        bag = (
            action.layers.new(record["kind"].title())
            .strips.new(type="KEYFRAME")
            .channelbag(slot, ensure=True)
        )
        original = _read(basis.data, "co", 3, np.float32)
        for i, (delta, factors) in enumerate(plans):
            key = obj.shape_key_add(name=prefix + f".{i + 1}", from_mix=False)
            record["keys"][key.name] = ""
            key.data.foreach_set("co", np.ascontiguousarray(original + delta, dtype="f").ravel())
            record["keys"][key.name] = _shape_stamp(key)
            f = bag.fcurves.new(data_path=key.path_from_id("value"), index=0)
            # Explicit zero guards prevent extrapolation to other shots.
            coords = np.column_stack((np.arange(first - 1, frames[-1] + 2), np.r_[0.0, factors, 0.0]))
            f.keyframe_points.add(len(coords))
            f.keyframe_points.foreach_set("co", coords.astype("f").ravel())
            for k in f.keyframe_points:
                k.interpolation = "LINEAR"
            f.update()
        track = keys.animation_data_create().nla_tracks.new()
        track.name = action.name
        strip = track.strips.new(prefix, first - 1, action)
        strip.action_slot = slot
        strip.extrapolation = "NOTHING"
        strip.blend_type = "REPLACE"
        record["action"] = sway_action.fingerprint(track)
        obj.data.update()
    except Exception:
        if track:
            keys.animation_data.nla_tracks.remove(track)
        if not action.users:
            bpy.data.actions.remove(action)
        raise
    return track


def _remove(obj, record, track):
    keys = obj.data.shape_keys
    if track:
        sway_action.detach(keys, track, True)
    if not keys:
        return
    active = obj.active_shape_key_index
    for name in reversed(record["keys"]):
        if name in keys.key_blocks:
            obj.shape_key_remove(keys.key_blocks[name])
    ad = keys.animation_data
    if not record["had_anim"] and ad and not ad.nla_tracks and not ad.action and not ad.drivers:
        keys.animation_data_clear()
    if record["basis"] and len(keys.key_blocks) == 1 and not keys.animation_data:
        obj.shape_key_remove(keys.reference_key)
    else:
        obj.active_shape_key_index = min(active, len(keys.key_blocks) - 1)
    obj.data.update()


def _checked(root, record):
    arm, meshes = _targets(root)
    obj = next((o for o in meshes if o.name == record["object"]), None)
    if (
        not obj
        or not _eligible(obj, arm)
        or _stamp(obj) != record["mesh"]
        or not obj.data.shape_keys
        or not obj.data.shape_keys.animation_data
    ):
        raise ValueError("修正所用的网格或形态键已改变")
    keys = obj.data.shape_keys
    track = _track(keys, record)
    strip = track.strips[0]
    if (
        track.lock
        or strip.mute
        or strip.action.users != 1
        or sway_action.fingerprint(track) != record["action"]
    ):
        raise ValueError("修正轨道已调整，保留手动设置")
    paths = set()
    for name, stamp in record["keys"].items():
        key = keys.key_blocks.get(name)
        if not key or not name.startswith(_prefix(record) + record["uid"][:6]) or _shape_stamp(key) != stamp:
            raise ValueError("修正形态键已调整，保留手动设置")
        paths.add(key.path_from_id())
    if any(k.relative_key.name in record["keys"] for k in keys.key_blocks):
        raise ValueError("其他形态键依赖修正形态键")

    def refers(path):
        return any(p in path for p in paths)

    for act in bpy.data.actions:
        if act == strip.action:
            continue
        if any(
            refers(c.data_path)
            for layer in act.layers
            for s in layer.strips
            for bag in getattr(s, "channelbags", ())
            for c in bag.fcurves
        ):
            raise ValueError("修正形态键已用于其他动作")
    users = bpy.data.user_map(subset={keys}).get(keys, set())
    for owner in users | {keys}:
        ad = getattr(owner, "animation_data", None)
        if ad and any(
            (owner == keys and refers(fc.data_path))
            or any(t.id == keys and refers(t.data_path) for var in fc.driver.variables for t in var.targets)
            for fc in ad.drivers
        ):
            raise ValueError("修正形态键已有驱动关联")
    return obj, track


def verify(root, record):
    if record and record.get("applied"):
        _checked(root, record)
    return True


def toggle(root, record, enabled):
    if not record or not record.get("applied"):
        return False
    obj, track = _checked(root, record)
    track.mute = not enabled
    if track.mute:
        for name in record["keys"]:
            obj.data.shape_keys.key_blocks[name].value = 0.0
    obj.data.update()
    return True


def restore(root, record):
    if not record or not record.get("applied"):
        return False
    obj, track = _checked(root, record)
    _remove(obj, record, track)
    return True


def _add(obj, frames, plans, kind):
    keys = obj.data.shape_keys
    active = obj.active_shape_key_index
    record = dict(
        applied=True,
        kind=kind,
        uid=uuid.uuid4().hex,
        object=obj.name,
        mesh=_stamp(obj),
        basis=not bool(keys),
        had_anim=bool(keys and keys.animation_data),
        keys={},
        start=frames[0],
        end=frames[-1],
    )
    track = None
    try:
        track = _write(obj, record, plans, frames)
        obj.active_shape_key_index = active
        verify_track = _track(obj.data.shape_keys, record)
        if track != verify_track or record["action"] != sway_action.fingerprint(track):
            raise ValueError("无法确认形态修正轨道")
        return record, track
    except Exception:
        _remove(obj, record, track)
        obj.active_shape_key_index = active
        raise


def add_skirt(root, frames, plan):
    """Apply local-space mesh offsets. The caller owns the frame-wise collision check."""
    if plan is None:
        return {"applied": False}
    obj = plan[0]
    entries = plan[1] if len(plan) == 2 else [plan[1:]]
    arm, meshes = _targets(root)
    if (
        not arm
        or root.get("mr_late_original")
        or obj not in meshes
        or bpy.context.mode != "OBJECT"
        or not _eligible(obj, arm)
    ):
        return {"applied": False}
    keys = obj.data.shape_keys
    if keys and any(k.name.startswith(_SKIRT) for k in keys.key_blocks):
        raise ValueError("已有裙摆修正形态键，已保留现有设置")
    frames = list(frames)
    if not 2 <= len(frames) <= 720 or frames != list(range(frames[0], frames[-1] + 1)) or len(entries) > 16:
        raise ValueError("裙摆修正的作用范围或帧数无效")
    active = np.zeros(len(frames), bool)
    affected = np.zeros(len(obj.data.vertices), bool)
    plans = []
    for delta, values in entries:
        delta = np.asarray(delta, dtype="f")
        values = np.asarray(values, dtype="f")
        if (
            delta.shape != (len(affected), 3)
            or values.shape != (len(frames),)
            or not np.isfinite(delta).all()
            or not np.isfinite(values).all()
            or values.min() < 0
            or values.max() > 1
        ):
            raise ValueError("裙摆修正的偏移或影响无效")
        if not values.any() or not delta.any():
            continue
        plans.append((delta, values))
        active |= values > 0
        affected |= delta.any(axis=1)
    if not plans:
        return {"applied": False}
    record, track = _add(obj, frames, plans, "skirt")
    try:
        record["frames"] = [frames[i] for i in np.flatnonzero(active)]
        record["vertices"] = int(affected.sum())
        verify(root, record)
        return record
    except Exception:
        _remove(obj, record, track)
        raise
