# SPDX-License-Identifier: GPL-3.0-only
"""Read-only MMD chain discovery and body capsule fitting in armature rest space."""

import math

import numpy as np

from . import dynamics, recognition, rig
from .backend import Model


def _paths(arm):
    anim = arm.animation_data
    if not anim:
        return
    for curve in anim.drivers:
        yield curve.data_path

    def actions(owner):
        action = getattr(owner, "action", None)
        if action:
            slot = getattr(owner, "action_slot", None)
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in getattr(strip, "channelbags", ()):
                        if not slot or slot.handle == bag.slot_handle:
                            for curve in bag.fcurves:
                                yield curve.data_path
        for child in getattr(owner, "strips", ()):
            yield from actions(child)

    yield from actions(anim)
    for track in anim.nla_tracks:
        yield from actions(track)


def _protected(arm, root, bodies):
    paths = set(_paths(arm))
    blocked = set()
    # Importing a PMX rigid-body definition alone does not drive a bone.
    if getattr(root.mmd_root, "is_built", False):
        blocked.update(o.mmd_rigid.bone for o in bodies if o.mmd_rigid.type != "0")
    for p in arm.pose.bones:
        b = p.bone
        if (
            any(p.lock_rotation)
            or (p.lock_rotations_4d and p.lock_rotation_w)
            or p.rotation_mode == "AXIS_ANGLE"
            or b.hide_select
            or getattr(p, "is_in_ik_chain", False)
            or any(
                p.path_from_id(channel) in paths
                for channel in (
                    "rotation_quaternion",
                    "rotation_euler",
                    "rotation_axis_angle",
                    "rotation_mode",
                    "location",
                    "scale",
                    "matrix_basis",
                )
            )
        ):
            blocked.add(p.name)
        for c in p.constraints:
            if c.mute:
                continue
            blocked.add(p.name)
            if c.type in {"IK", "SPLINE_IK"}:
                joint = p if getattr(c, "use_tail", True) else p.parent
                for _ in range(c.chain_count or len(arm.pose.bones)):
                    if not joint:
                        break
                    blocked.add(joint.name)
                    joint = joint.parent
    return blocked


def _angles(arm, chains):
    body = rig.map_body(arm)
    thighs = [body.get("thigh." + side) for side in "LR"]
    ends = np.array([arm.data.bones[c[-1]].tail_local[:2] for c in chains], float)
    center = np.mean([b.head_local[:2] for b in thighs], axis=0) if all(thighs) else np.median(ends, axis=0)
    xy = ends - center
    return np.arctan2(xy[:, 1], xy[:, 0])


def is_ring(arm, chains):
    """An incomplete panel should never be linked across a wide opening."""
    if len(chains) < 4:
        return False
    a = np.sort(_angles(arm, chains))
    gaps = np.diff(np.r_[a, a[0] + math.tau])
    return bool(min(gaps) > 0.025 and max(gaps) < min(2.6, 1.7 * math.tau / len(a)))


def detect(root, kinds=("hair", "skirt")):
    result = {"hair": [], "skirt": []}
    model = Model(root)
    arm = model.armature()
    meshes = list(model.meshes())
    if not arm or not meshes or sum(len(m.data.vertices) for m in meshes) > 350000:
        return result
    bodies = list(model.rigidBodies())
    rec = recognition.Recognition(arm, meshes, bodies, dict(hair="SPRING", skirt="SPRING", _inspection=True))
    blocked = _protected(arm, root, bodies)
    for kind, bones, _, weighted in dynamics.chains(arm, meshes, bodies, set(kinds) & result.keys(), rec):
        if not weighted or len(bones) > 40:
            continue
        if any(b.name in blocked or b.name in rec.uncertain for b in bones):
            continue
        # A branched sub-tree cannot be represented by one line. Do not join
        # separate ribbons, break parent links or rotate their common helper.
        if any(
            b.parent != a or (b.head_local - a.tail_local).length > 0.08 * min(a.length, b.length)
            for a, b in zip(bones, bones[1:])
        ):
            continue
        if any(not math.isfinite(b.length) or b.length < 1.0e-5 for b in bones):
            continue
        result[kind].append([b.name for b in bones])
    skirt = result["skirt"]
    if skirt:
        angles = _angles(arm, skirt)
        order = np.argsort(angles)
        gaps = np.diff(np.r_[angles[order], angles[order[0]] + math.tau])
        # Start just after the widest gap, also valid for a closed ring.
        result["skirt"] = [skirt[i] for i in np.roll(order, -int(np.argmax(gaps)) - 1)]
    return result


# Bounds as proportions of mesh height; only inner skin contributes to the fit.
_RADIUS = {
    # The pelvis bone points down and the capsule is hemispherical at both
    # ends. Bound the lower cap to avoid pushing the waistband out at rest.
    "spine": (0.015, 0.023, 0.021),
    "spine.001": (0.032, 0.061, 0.046),
    "spine.003": (0.035, 0.064, 0.048),
    "spine.004": (0.012, 0.023, 0.018),
    "spine.006": (0.024, 0.043, 0.034),
    "upper_arm": (0.011, 0.025, 0.017),
    "forearm": (0.009, 0.021, 0.014),
    "thigh": (0.018, 0.038, 0.029),
    "shin": (0.012, 0.026, 0.018),
}


def colliders(root):
    """One capsule per known anatomical segment, centred on its head-to-tail axis."""
    model = Model(root)
    arm = model.armature()
    meshes = list(model.meshes())
    if not arm or not meshes or sum(len(m.data.vertices) for m in meshes) > 350000:
        return []
    mapped = rig.map_body(arm)
    bones = {
        b.name: (b, _RADIUS[k])
        for role, b in mapped.items()
        if (k := role.removesuffix(".L").removesuffix(".R")) in _RADIUS and b.length > 1.0e-6
    }
    if not bones:
        return []
    chunks = []
    ids = {name: [] for name in bones}
    start = 0
    for obj in meshes:
        xyz, _ = recognition._mesh_data(obj, arm)
        chunks.append(xyz)
        groups = {g.index: ids[g.name] for g in obj.vertex_groups if g.name in ids}
        for v in obj.data.vertices:
            for w in v.groups:
                if w.weight > 0.38 and w.group in groups:
                    groups[w.group].append(start + v.index)
        start += len(xyz)
    if start < 16:
        return []
    xyz = np.concatenate(chunks)
    if not np.isfinite(xyz).all():
        return []
    height = float(np.ptp(np.percentile(xyz[:, 2], [0.2, 99.8])))
    if height < 1.0e-5:
        return []
    result = []
    for name, (b, (lo, hi, typical)) in bones.items():
        if not 0.006 * height < b.length < 0.42 * height:
            continue
        radius = typical * height
        if ids[name]:
            off = xyz[ids[name]] - np.asarray(b.head_local)
            axis = np.asarray(b.tail_local - b.head_local) / b.length
            axial = off @ axis
            radial = np.linalg.norm(off - axial[:, None] * axis, axis=1)
            side = radial[
                (axial > 0.08 * b.length) & (axial < 0.85 * b.length) & (radial > 0.3 * lo * height)
            ]
            if len(side) >= 8:
                radius = float(np.percentile(side, 37)) * 0.87
        result.append((name, float(np.clip(radius, lo * height, hi * height))))
    return result
