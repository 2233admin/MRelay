# SPDX-License-Identifier: GPL-3.0-only
"""Bake post-IK MMD poses into editable FK controls, keeping rig rest offsets."""

import math

import bpy
from mathutils import Matrix

from .backend import Model
from .rig import map_body, suspended_leg_ik


def archive(obj, mute=True):
    anim = obj.animation_data
    if not anim or not anim.action:
        return
    old = anim.action
    track = anim.nla_tracks.new()
    track.name = old.name
    strip = track.strips.new(old.name, math.floor(old.frame_range[0]), old)
    if anim.action_slot:
        strip.action_slot = anim.action_slot
    track.mute = mute
    anim.action = None


def keyed(pb, frame, prev, location=True, scale=False):
    q = pb.matrix_basis.to_quaternion()
    if pb.name in prev:
        q.make_compatible(prev[pb.name])
    prev[pb.name] = q.copy()
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = q
    for name in (["location"] if location else []) + ["rotation_quaternion"] + (["scale"] if scale else []):
        pb.keyframe_insert(name, frame=frame, group=pb.name)


def control(name):
    if name.startswith("spine"):
        return {
            "spine": "hips",
            "spine.001": "spine_fk.001",
            "spine.003": "chest",
            "spine.004": "neck",
            "spine.006": "head",
        }.get(name)
    if name.startswith("shoulder"):
        return name
    return name[:-2] + "_fk" + name[-2:]


def basis_for(pb, pose):
    kwargs = {}
    if pb.parent:
        kwargs = dict(parent_matrix=pb.parent.matrix, parent_matrix_local=pb.parent.bone.matrix_local)
    return pb.bone.convert_local_to_pose(pose, pb.bone.matrix_local, invert=True, **kwargs)


def frames_for(action):
    if not action:
        return []
    start, end = action.frame_range
    frames = set(range(math.ceil(start), math.floor(end) + 1))
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    frames.update(round(p.co.x, 5) for p in curve.keyframe_points)
    return sorted(frames)


def transfer(root, frames=None):
    arm = Model(root).armature()
    ctrl = root.get("mr_rig")
    if not ctrl:
        raise ValueError("该角色没有 Rigify 控制器")
    if frames is None:
        frames = frames_for(arm.animation_data.action if arm.animation_data else None)
    if not frames:
        return 0
    scene = bpy.context.scene
    base, sub = scene.frame_current, scene.frame_subframe
    slots = ctrl.pose.bones
    pairs = [
        (name, arm.pose.bones[b.name], slots[control(name)], slots["MR-" + name])
        for name, b in map_body(arm).items()
        if "MR-" + name in slots and control(name) in slots
    ]
    if not pairs:
        raise ValueError("没有匹配的变形骨骼")
    constraints = [
        (c, c.mute)
        for pb in [arm, *arm.pose.bones]
        for c in pb.constraints
        if c.name.startswith("MRelay •") and c.target == ctrl
    ]
    native_ik = [(c, c.mute) for c in suspended_leg_ik(root, arm)]
    prev = {}
    visible = arm.hide_get()
    archive(ctrl)
    try:
        for c, _ in constraints:
            c.mute = True
        # Sample the native solved leg pose, including animated MMD IK targets.
        for c, _ in native_ik:
            c.mute = False
        arm.hide_set(False)
        for pb in slots:
            if "IK_FK" in pb:
                pb["IK_FK"] = 1.0
                pb.keyframe_insert('["IK_FK"]', frame=frames[0], group=pb.name)
        # Work in armature space. FK channels carry the primary rotations;
        # hidden rest-alignment bones absorb differences in roll and parenting.
        for frame in frames:
            scene.frame_set(math.floor(frame), subframe=frame - math.floor(frame))
            desired = {name: src.matrix.copy() for name, src, _, _ in pairs}
            center = next(
                (arm.pose.bones.get(n) for n in ("センター", "Center", "center") if n in arm.pose.bones), None
            )
            main = slots["root"]
            main.matrix_basis = (
                (center.matrix @ center.bone.matrix_local.inverted_safe()) if center else Matrix.Identity(4)
            )
            keyed(main, frame, prev)
            for name, src, fk, _ in pairs:
                local = basis_for(src, desired[name])
                rot = fk.bone.matrix_local.to_quaternion().inverted() @ src.bone.matrix_local.to_quaternion()
                fk.matrix_basis = (rot @ local.to_quaternion() @ rot.inverted()).to_matrix().to_4x4()
                keyed(fk, frame, prev, False)
            bpy.context.view_layer.update()
            for name, src, _, helper in pairs:
                helper.matrix_basis = basis_for(helper, desired[name])
                keyed(helper, frame, prev, True, True)
        ctrl.animation_data.action.name = "MRelay • FK • " + root.name
        return len(frames)
    finally:
        for c, mute in native_ik:
            c.mute = mute
        for c, mute in constraints:
            c.mute = mute
        arm.hide_set(visible)
        scene.frame_set(base, subframe=sub)
