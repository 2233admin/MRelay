# SPDX-License-Identifier: GPL-3.0-only
"""Bone-chain dynamics for MRelay. All generated objects belong to one model."""

import json
import re
import unicodedata

import bmesh
import bpy
from mathutils import Matrix, Vector

from .convert import PARTS


def restore_ik(root, arm, *, springs=True):
    for tag, mute in [("mr_rigid_muted", True), ("mr_spring_ik", False)]:
        if not springs and tag == "mr_spring_ik":
            continue
        if tag not in root:
            continue
        for name, key, target in json.loads(root[tag]):
            pb = arm.pose.bones.get(name)
            c = pb.constraints.get(key) if pb else None
            if c and c.type == "IK" and c.subtarget == target:
                c.mute = mute
        del root[tag]


def remember_rigid_ik(root, arm, bodies):
    # MMD Tools clean() unconditionally unmutes IK on dynamic rigid-body bones.
    names = {o.mmd_rigid.bone for o in bodies if o.mmd_rigid.type != "0"}
    muted = [
        (b.name, c.name, c.subtarget)
        for b in arm.pose.bones
        if b.name in names
        for c in b.constraints
        if c.type == "IK" and c.mute
    ]
    if muted:
        root["mr_rigid_muted"] = json.dumps(muted)


def suspend_ik(root, arm, driven):
    # Only record constraints that were actually on. Preserve existing user mutes.
    changed = []
    for pb in arm.pose.bones:
        for c in pb.constraints:
            if c.type != "IK" or c.mute:
                continue
            joint = pb if c.use_tail else pb.parent
            count = c.chain_count or len(arm.pose.bones)
            while joint and count:
                if joint.name in driven:
                    changed.append((pb.name, c.name, c.subtarget))
                    c.mute = True
                    break
                joint = joint.parent
                count -= 1
    if changed:
        root["mr_spring_ik"] = json.dumps(changed)


def weighted_bones(meshes, candidates):
    result = set()
    for mesh in meshes:
        ids = {g.index: g.name for g in mesh.vertex_groups if g.name in candidates}
        if ids:
            result.update(
                ids[g.group]
                for v in mesh.data.vertices
                for g in v.groups
                if g.group in ids and g.weight > 0.00001
            )
    return result


def chains(arm, meshes, bodies, regions, recognition):
    core = set(recognition.body.values())
    # An intermediary torso/control bone can also be called 胸. Driving it
    # would feed the head's own motion back into the collision solver.
    core.update(parent for b in tuple(core) for parent in b.parent_recursive)
    dynamic = {o.mmd_rigid.bone for o in bodies if o.mmd_rigid.type != "0"}
    candidates = {}
    for pb in arm.pose.bones:
        b = pb.bone
        if b in core or not b.use_deform or b.length < 1e-6 or b.name.startswith("_"):
            continue
        name = unicodedata.normalize("NFKC", b.name).lower()
        if re.search(r"(?:^|[^a-z])ik|ik(?:$|[._ -]|\d)|[._ -](?:ctrl|end)(?:[._ -]?\d+)?$|先$", name):
            continue
        kind = recognition.kind(b.name)
        if kind in regions:
            candidates[b.name] = kind

    weighted = weighted_bones(meshes, candidates)
    active = set()
    # Keep intermediate links. Ignore empty vertex groups on display/end bones.
    for name in weighted | (dynamic & candidates.keys()):
        b = arm.data.bones[name]
        while b and candidates.get(b.name) == candidates[name] and b not in active:
            active.add(b)
            b = b.parent
    for first in arm.data.bones:
        if first not in active:
            continue
        kind = candidates[first.name]
        if first.parent in active and candidates[first.parent.name] == kind:
            continue
        bones = [first]
        for b in bones:
            bones.extend(c for c in b.children if c in active and candidates[c.name] == kind)
        names = {b.name for b in bones}
        yield kind, bones, bool(names & dynamic), bool(names & weighted)


def collision_group(root, label):
    group = bpy.data.collections.new("MR • " + label)
    group["mr_collision_owner"] = root
    bpy.context.scene.collection.children.link(group)
    return group


def fit_leg_contacts(arm, owned, notes):
    """Check the generated skirt cage against leg ellipsoids in rest space.

    Sample the triangle edges too. The nearest point on a short, low-poly
    hem can be between vertices. Never resize the source mesh or PMX shapes.
    """
    import numpy as np

    cages = [o for o in owned if o.get("mr_fitted_skirt")]
    if not cages:
        return
    inverse = arm.matrix_world.inverted_safe()
    unit = max(1e-6, min(abs(v) for v in arm.matrix_world.to_scale()))
    samples, distances = [], []
    for cage in cages:
        mod = next((m for m in cage.modifiers if m.type == "CLOTH"), None)
        if not mod:
            continue
        local = inverse @ cage.matrix_world
        xyz = np.array([tuple(local @ v.co) for v in cage.data.vertices])
        edges = np.array([e.vertices[:] for e in cage.data.edges], dtype=int)
        points = np.vstack((xyz, xyz[edges].mean(axis=1))) if len(edges) else xyz
        samples.append(points)
        distances.append(np.full(len(points), mod.collision_settings.distance_min))
    if not samples:
        return
    xyz, margin = np.vstack(samples), np.concatenate(distances)
    unresolved = 0
    for ob in owned:
        if ob.get("mr_collision") != True:
            continue
        follow = next((c for c in ob.constraints if c.type == "COPY_TRANSFORMS" and c.target == arm), None)
        bone = arm.data.bones.get(follow.subtarget) if follow else None
        if not bone or min(ob.scale) <= 1e-6:
            continue
        matrix = np.asarray(bone.matrix_local.inverted_safe())
        q = xyz @ matrix[:3, :3].T + matrix[:3, 3]
        axial = q[:, 1] - follow.head_tail * bone.length
        radial = np.hypot(q[:, 0], q[:, 2])

        def limits():
            gap = (margin + ob.collision.thickness_outer) / unit
            inside = np.abs(axial) < ob.scale.y + gap
            fraction = axial[inside] / (ob.scale.y + gap[inside])
            return radial[inside] / np.sqrt(np.maximum(1.0e-9, 1 - fraction**2)) - gap[inside]

        radius = ob.scale.x
        risk = int(np.count_nonzero(limits() < radius))
        if not risk:
            continue
        ob["mr_contact_samples"] = risk
        ob.collision.thickness_inner = ob.collision.thickness_outer = 0.001
        safe = limits()
        # A deep intersection often means the wrong garment was selected.
        # Keep meaningful leg contact and report it instead of shrinking to zero.
        radius = max(0.75 * radius, float(np.min(safe, initial=radius)))
        ob.scale.x = ob.scale.z = radius
        remaining = int(np.count_nonzero(safe < radius - 1e-6))
        if remaining:
            ob["mr_contact_remaining"] = remaining
            unresolved += remaining
    if unresolved:
        notes.append("裙摆代理仍靠近腿部碰撞体，建议检查静止姿势")


def upper_body(root, arm, group, mapped):
    neck = mapped.get("spine.004")
    head = mapped.get("spine.006")
    spine = mapped.get("spine.001")
    chest = mapped.get("spine.003") or spine
    left = mapped.get("upper_arm.L")
    right = mapped.get("upper_arm.R")
    if left and right:
        width = (left.head_local - right.head_local).length
    elif spine and neck:
        width = (neck.head_local - spine.head_local).length * 0.6
    elif head:
        width = head.length
    else:
        return
    if width < 1e-5:
        return

    def shape(key, bone, center, radii):
        mesh = bpy.data.meshes.new("MR • " + key)
        bm = bmesh.new()
        # Armature rest space at bind, then follow the source bone in pose space.
        transform = Matrix.Translation(center) @ Matrix.Diagonal(Vector((*radii, 1)))
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=1, matrix=transform)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new("MR • Collision " + key, mesh)
        group.objects.link(obj)
        obj["mr_owner"] = root
        obj["mr_collision"] = key
        obj.display_type = "WIRE"
        obj.hide_render = True
        obj.matrix_basis = bone.matrix_local.inverted_safe()
        follow = obj.constraints.new("COPY_TRANSFORMS")
        follow.target = arm
        follow.subtarget = bone.name
        follow.mix_mode = "BEFORE_FULL"
        obj.modifiers.new("MRelay • Collision", "COLLISION")
        obj.collision.thickness_outer = min(0.04, max(0.001, 0.025 * width))
        obj.collision.thickness_inner = obj.collision.thickness_outer
        obj.collision.damping = 0.8
        obj.hide_set(True)

    if head:
        height = max(0.78 * width, min(width * 1.25, head.length * 1.4))
        shape(
            "head",
            head,
            head.head_local + Vector((0, 0, 0.48 * height)),
            (0.42 * width, 0.34 * width, 0.50 * height),
        )
    if chest and neck:
        base = (spine or chest).head_local
        span = (neck.head_local - base).length
        if span > 1e-5:
            for key, sign in [("chest", -1), ("back", 1)]:
                center = base.lerp(neck.head_local, 0.60) + Vector((0, sign * 0.15 * width, 0))
                shape(key, chest, center, (0.50 * width, 0.23 * width, 0.36 * span))
    for side, arm_bone in [("L", left), ("R", right)]:
        shoulder = mapped.get("shoulder." + side)
        if arm_bone and (shoulder or chest):
            center = arm_bone.head_local.copy()
            if shoulder:
                center = center.lerp(shoulder.head_local, 0.26)
            shape("shoulder." + side, shoulder or chest, center, (0.275 * width, 0.245 * width, 0.19 * width))


def chain_object(root, arm, kind, bones, group):
    first = bones[0]
    indices = {b: i + 1 for i, b in enumerate(bones)}
    depth = {}
    for b in bones:
        depth[b] = 1 + depth.get(b.parent, 0)
    remaining = {}
    for b in reversed(bones):
        remaining[b] = 1 + max((remaining[c] for c in b.children if c in indices), default=0)
    mesh = bpy.data.meshes.new("MR • Chain")
    mesh.from_pydata(
        [first.head_local] + [b.tail_local for b in bones],
        [(indices.get(b.parent, 0), i) for b, i in indices.items()],
        [],
    )
    ob = bpy.data.objects.new("MR • " + first.name, mesh)
    bpy.context.collection.objects.link(ob)
    ob["mr_owner"] = root
    ob["mr_chain"] = first.name
    ob["mr_region"] = kind
    ob["mr_response"] = 0.55 if kind == "bust" else 1.0
    ob["mr_gravity"] = 0.25 if kind == "bust" else 1.0
    ob.hide_render = True
    ob.display_type = "WIRE"
    ob.matrix_world = arm.matrix_world
    if first.parent:
        follow = ob.constraints.new("CHILD_OF")
        follow.target = arm
        follow.subtarget = first.parent.name
        follow.inverse_matrix = (arm.matrix_world @ first.parent.matrix_local).inverted_safe()
    else:
        ob.parent = arm
        ob.matrix_parent_inverse = arm.matrix_world.inverted_safe()
    pin = ob.vertex_groups.new(name="MR • Goal")
    pin.add([0], 1, "REPLACE")
    sb = ob.modifiers.new("MR • Spring", "SOFT_BODY")
    st = sb.settings
    st.use_goal = True
    st.vertex_group_goal = pin.name
    st.goal_default = 1
    st.use_edges = True
    st.pull = st.push = 0.9
    st.collision_collection = group
    # Edge contact can eject a whole short strand if its root starts inside
    # the scalp. Use point contact on the simulated vertices instead.
    st.use_edge_collision = False
    if group.objects:
        st.step_min = 10
    for b, index in indices.items():
        level = depth[b]
        length = level + remaining[b] - 1
        if kind == "bust":
            weight = 0.75 if level == 1 else 0.60
        elif length >= 4:
            weight = max(0.35, 1.0 - 0.15 * (level - 1))
        else:
            weight = max(0.48, 0.91 - 0.13 * level)
        pin.add([index], weight, "REPLACE")
        target = ob.vertex_groups.new(name=b.name)
        target.add([index], 1, "REPLACE")
        c = arm.pose.bones[b.name].constraints.new("DAMPED_TRACK")
        c.name = "MR Spring"
        c.target = ob
        c.subtarget = target.name
        c.track_axis = "TRACK_Y"
    ob.hide_set(True)


def build(root, arm, meshes, bodies, opts, notes, cloth, recognition):
    explicit = {k for k in PARTS if opts[k] == "SPRING"}
    fill = opts.get("fill_missing") and opts["simulate"] and opts["bust"] in {"MMD", "DAMPED"}
    # A PMX 2.1 material soft body can already own one of these regions.
    regions = (explicit | ({"bust"} if fill else set())) - cloth
    plans = []
    if regions:
        for kind, bones, dynamic, weighted in chains(arm, meshes, bodies, regions, recognition):
            if kind in explicit or (weighted and not dynamic):
                plans.append((kind, bones))
    if explicit - cloth - {kind for kind, _ in plans}:
        notes.append("部分部位没有可用弹簧骨链，保留原绑定")
    upper = {"hair", "ribbon"}
    groups = {}
    if opts["collision"] and (upper & cloth or any(k in upper for k, _ in plans)):
        groups["upper"] = collision_group(root, "Upper Body")
        upper_body(root, arm, groups["upper"], recognition.body)
        if not groups["upper"].objects:
            notes.append("未识别上身碰撞骨骼，跳过上身碰撞")
    if cloth:
        # Direct cloth and proxies must not collide with another model's helpers.
        owned = [obj for obj in bpy.context.scene.objects if obj.get("mr_owner") == root]
        colliders = [obj for obj in owned if obj.get("mr_collision")]
        if colliders and "skirt" in cloth:
            fit_leg_contacts(arm, owned, notes)
        body = collision_group(root, "Cloth Body") if colliders else None
        for obj in colliders:
            body.objects.link(obj)
        for obj in list(meshes) + [o for o in owned if o.get("mr_proxy")]:
            for mod in obj.modifiers:
                if mod.type == "CLOTH" and mod.name.startswith("MRelay • Cloth"):
                    mod.collision_settings.use_collision = bool(body)
                    if body:
                        mod.collision_settings.collection = body
    driven = set()
    for kind, bones in plans:
        # Keep chest springs out of their own torso. An empty filter disables
        # external collisions even when other characters have active proxies.
        key = "upper" if kind in upper and "upper" in groups else "empty"
        if key not in groups:
            groups[key] = collision_group(root, "No Collision")
        chain_object(root, arm, kind, bones, groups[key])
        driven.update(b.name for b in bones)
    suspend_ik(root, arm, driven)
    return driven
