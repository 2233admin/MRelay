# SPDX-License-Identifier: GPL-3.0-only
"""Bake evaluated bone-chain directions into a separate, range-limited Blender NLA strip."""

import hashlib

import bpy
import numpy as np
from mathutils import Vector


def _cm(arm):
    from .rig import map_body

    roles = map_body(arm)
    feet = [b.head_local.z for k, b in roles.items() if k.startswith("foot.")]
    head = roles.get("spine.006")
    height = head.head_local.z - min(feet) if head and feet else 0.0
    if height <= 1e-6:
        zs = [b.head_local.z for b in arm.data.bones if b.use_deform]
        if len(zs) < 4:
            raise ValueError("无法估算角色尺度")
        height = np.ptp(np.percentile(zs, [2, 98]))
    if height < 1e-6:
        raise ValueError("角色的骨架高度无效")
    return 140.0 / height


def _joint_names(chains):
    return [n for group in chains.values() for chain in group for n in chain]


def _radii(arm, meshes, hair, rest, scale):
    """Measure the thick part of each lock, excluding weak secondary assignments."""
    from .recognition import _mesh_data

    values = {n: [] for run in hair for n in run}
    for obj in meshes:
        groups = {g.index: g.name for g in obj.vertex_groups if g.name in values}
        if not groups:
            continue
        co, _ = _mesh_data(obj, arm)
        for v in obj.data.vertices:
            primary = max(v.groups, key=lambda g: g.weight, default=None)
            if primary and primary.group in groups and primary.weight > 0.15:
                values[groups[primary.group]].append(co[v.index])
    radii = {}
    for n, rows in values.items():
        if len(rows) < 4:
            continue
        a, b = rest[n]
        axis = (b - a) / max(np.linalg.norm(b - a), 1.0e-6)
        delta = np.asarray(rows) * scale - a
        radial = delta - (delta @ axis)[:, None] * axis
        radii[n] = float(np.percentile(np.linalg.norm(radial, axis=1), 98))
    return radii


def _support(meshes, dg, origin, up, scale):
    bottom = float("inf")
    for obj in meshes:
        ev = obj.evaluated_get(dg)
        if not ev.data.vertices:
            continue
        co = np.empty((len(ev.data.vertices), 3), dtype=np.float32)
        ev.data.vertices.foreach_get("co", co.ravel())
        matrix = np.asarray(origin @ ev.matrix_world)
        height = co @ (matrix[:3, :3].T @ up)
        bottom = min(bottom, float(height.min() + matrix[:3, 3] @ up) * scale)
    return bottom


def sample(arm, chains, capsules, frames, progress, *, environment=None, meshes=()):
    """Use one fixed basis throughout so locomotion and root rotations contribute."""
    ctx = bpy.context
    scene = ctx.scene
    dg = ctx.evaluated_depsgraph_get()
    names = _joint_names(chains)
    if not names:
        raise ValueError("没有找到可独立驱动的发束或裙摆骨链")
    if len(names) != len(set(names)):
        raise ValueError("找到了重复的动力骨，保留原绑定")
    if len(names) > 480 or len(names) * len(frames) > 120000:
        raise ValueError("动力骨数量或帧数过多，请分部位或缩短预览范围")
    if set(names) & {n for n, _ in capsules}:
        raise ValueError("碰撞骨与动力骨重叠")
    scale = _cm(arm)
    bones = arm.data.bones
    allnames = list(dict.fromkeys(names + [n for n, r in capsules]))
    rest = {n: np.array([bones[n].head_local[:], bones[n].tail_local[:]]) * scale for n in allnames}
    poses = {n: np.empty((len(frames), 2, 3)) for n in allnames}
    related = set(names) | {bones[n].parent.name for n in names if bones[n].parent}
    saved = []
    down = None
    supports = []
    probes = set(np.linspace(0, len(frames) - 1, min(15, len(frames)), dtype=int))
    for i, t in enumerate(frames):
        if i % 16 == 0:
            progress(0.1 + 0.18 * i / len(frames), f"读取最终骨架 · 第 {t} 帧")
        scene.frame_set(t)
        ev = arm.evaluated_get(dg)
        if not i:
            origin = ev.matrix_world.inverted()
            if environment is not None and scene.use_gravity and scene.gravity.length > 1.0e-6:
                # World down must stay fixed even if the *first* frame is inverted.
                down = np.array((origin.to_3x3() @ scene.gravity).normalized(), dtype=float)
                environment["gravity"] = down
        if down is not None and i in probes and meshes:
            supports.append(_support(meshes, dg, origin, -down, scale))
        world = origin @ ev.matrix_world
        if world.to_3x3().determinant() <= 1.0e-8:
            raise ValueError("动画中有不可逆的缩放")
        pb = ev.pose.bones
        saved.append((world.to_3x3().inverted(), {n: pb[n].matrix.copy() for n in related}))
        for name in allnames:
            p = pb[name]
            poses[name][i, 0] = (world @ p.head) * scale
            poses[name][i, 1] = (world @ p.tail) * scale
    moving = max(np.ptp(x, axis=0).max() for x in poses.values())
    tilt = False
    if down is not None:
        # Ignore unsupported guesses for airborne motion or moving platforms.
        base = np.array([z for z in supports if np.isfinite(z)])
        if len(base) >= 3 and np.count_nonzero(base < base.min() + 1.5) >= max(3, len(base) // 4):
            environment["floor"] = float(base.min())
        from .rig import map_body

        roles = map_body(arm)
        head = roles.get("spine.006")
        hips = roles.get("spine") or roles.get("spine.001")
        if head and hips and head.name in poses and hips.name in poses:
            vertical = poses[head.name][:, 0] - poses[hips.name][:, 0]
            tilt_amount = vertical @ down / np.maximum(1.0e-6, np.linalg.norm(vertical, axis=1))
            mix = np.clip((0.35 + tilt_amount) / 0.95, 0.0, 1.0)
            tilt = bool(mix.any())
            if tilt:
                environment["inversion"] = mix * mix * (3.0 - 2.0 * mix)
        else:
            tilt = any(np.any((poses[n][:, 1] - poses[n][:, 0]) @ down < 0) for n in names)
        if tilt and chains.get("hair") and meshes:
            environment["radii"] = _radii(arm, meshes, chains["hair"], rest, scale)
    if not np.isfinite(moving) or (moving < 1e-4 and not tilt):
        raise ValueError("所选范围没有检测到动作，请先制作动画或调整预览范围")
    return rest, poses, [(n, poses[n], float(r * scale)) for n, r in capsules], saved


def rotations(arm, chains, positions, saved, progress):
    """Compose world swings with the original roll. Convert via Blender's actual inheritance modes."""
    pb = arm.pose.bones
    names = sorted(_joint_names(chains), key=lambda n: len(pb[n].parent_recursive))
    out = {n: [] for n in names}
    prev = {}
    peaks = []
    for i, (inverse, before) in enumerate(saved):
        if i % 32 == 0:
            progress(0.69 + 0.12 * i / len(saved), "换算骨骼局部旋转")
        after = {}
        peak = 0.0
        for n in names:
            b = pb[n].bone
            base = before[n]
            segment = positions[n][i]
            direction = inverse @ Vector(segment[1] - segment[0])
            if direction.length_squared < 1.0e-12:
                raise ValueError("动力学输出了零长度骨骼")
            swing = base.col[1].xyz.rotation_difference(direction)
            peak = max(peak, swing.angle)
            pose = swing.to_matrix().to_4x4() @ base
            pose.translation = base.translation
            after[n] = pose
            parent = b.parent
            if parent:
                pm = after.get(parent.name, before[parent.name])
                local = b.convert_local_to_pose(
                    pose,
                    b.matrix_local,
                    parent_matrix=pm,
                    parent_matrix_local=parent.matrix_local,
                    invert=True,
                )
            else:
                local = b.convert_local_to_pose(pose, b.matrix_local, invert=True)
            q = local.to_quaternion()
            mode = pb[n].rotation_mode
            if mode == "AXIS_ANGLE":
                raise ValueError("暂不覆盖轴角模式的动力骨")
            if mode == "QUATERNION":
                if n in prev:
                    q.make_compatible(prev[n])
                value = q
            else:
                value = q.to_euler(mode, prev[n]) if n in prev else q.to_euler(mode)
            prev[n] = value
            out[n].append(tuple(value))
        peaks.append(peak)
    if not all(np.isfinite(d).all() for d in out.values()):
        raise ValueError("动力学产生无效旋转")
    if max(peaks) < 1.0e-5:
        raise ValueError("没有生成有效的骨骼回摆")
    return out, peaks


def attach(arm, frames, keys, uid):
    action = bpy.data.actions.new("MRelay · Kawaii 回摆")
    action["mr_sway_id"] = uid
    track = None
    try:
        slot = action.slots.new(id_type="OBJECT", name=arm.name)
        layer = action.layers.new("Kawaii Physics")
        bag = layer.strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
        coords = np.empty((len(frames), 2), dtype=np.float32)
        coords[:, 0] = frames
        linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
        modes = np.full(len(frames), linear, dtype=np.int32)
        for n, rows in keys.items():
            p = arm.pose.bones[n]
            prop = "rotation_quaternion" if p.rotation_mode == "QUATERNION" else "rotation_euler"
            path = p.path_from_id(prop)
            for j, v in enumerate(np.asarray(rows).T):
                curve = bag.fcurves.new(data_path=path, index=j)
                coords[:, 1] = v
                curve.keyframe_points.add(len(frames))
                curve.keyframe_points.foreach_set("co", coords.ravel())
                curve.keyframe_points.foreach_set("interpolation", modes)
                curve.update()
        ad = arm.animation_data_create()
        track = ad.nla_tracks.new()
        track.name = "MRelay · Kawaii " + uid[:6]
        strip = track.strips.new("回摆", frames[0], action)
        strip.action_slot = slot
        strip.extrapolation = "NOTHING"
        strip.blend_type = "REPLACE"
        return track
    except Exception:
        if track:
            arm.animation_data.nla_tracks.remove(track)
        if not action.users:
            bpy.data.actions.remove(action)
        raise


def detach(arm, track, discard=False):
    action = track.strips[0].action
    arm.animation_data.nla_tracks.remove(track)
    if discard and action and not action.users:
        bpy.data.actions.remove(action)


def owned(arm, info):
    ad = arm.animation_data
    found = (
        [
            t
            for t in ad.nla_tracks
            if len(t.strips) == 1
            and t.strips[0].action
            and t.strips[0].action.get("mr_sway_id") == info.get("uid")
            and info.get("uid")
        ]
        if ad
        else []
    )
    if len(found) != 1:
        raise ValueError("独立回摆轨道已被修改，保留现有动画")
    return found[0]


def snapshot(arm, keys, mounts=()):
    result = {}
    for name in keys:
        p = arm.pose.bones[name]
        channel = "rotation_quaternion" if p.rotation_mode == "QUATERNION" else "rotation_euler"
        result[name] = [p.rotation_mode, tuple(getattr(p, channel))]
        if name in mounts:
            result[name].append(tuple(p.location))
    return result


def restore_pose(arm, original, *, check=False):
    # Muting an NLA track leaves unkeyed channels at their last evaluated values.
    for name, (mode, values, *position) in original.items():
        p = arm.pose.bones.get(name)
        if not p or p.rotation_mode != mode:
            raise ValueError("动力骨或旋转模式有变动，保留当前姿态")
        if not check:
            if position:
                p.location = position[0]
            if mode == "QUATERNION":
                p.rotation_quaternion = values
            else:
                p.rotation_euler = values


def fingerprint(track):
    """Do not discard user-edited curves even if the strip still carries our id."""
    strip = track.strips[0]
    action = strip.action
    digest = hashlib.sha256()

    def add(*values):
        digest.update(repr(values).encode())

    add(
        strip.frame_start,
        strip.frame_end,
        strip.action_frame_start,
        strip.action_frame_end,
        strip.scale,
        strip.repeat,
        strip.use_reverse,
        strip.extrapolation,
        strip.blend_type,
        strip.use_animated_influence,
        strip.use_animated_time,
        len(strip.modifiers),
        len(action.slots),
    )

    def curves(group):
        for c in group:
            add(c.data_path, c.array_index, c.mute, len(c.modifiers), len(c.sampled_points))
            a = np.empty(2 * len(c.keyframe_points), dtype="f")
            c.keyframe_points.foreach_get("co", a)
            digest.update(a.tobytes())
            modes = np.empty(len(c.keyframe_points), dtype=np.int32)
            c.keyframe_points.foreach_get("interpolation", modes)
            digest.update(modes.tobytes())

    curves(strip.fcurves)
    for layer in action.layers:
        for s in layer.strips:
            for bag in s.channelbags:
                curves(bag.fcurves)
    return digest.hexdigest()
