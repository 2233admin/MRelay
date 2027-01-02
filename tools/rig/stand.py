# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""绑定的初始姿势一律是标准姿势（src/mrelay/asset/bind_pose.json），不是原画里的姿势。

衣服是照原画的姿势做的，所以先在那个姿势里绑好，再整个摆到标准姿势、重定为初始姿势。原画的姿势留成一个动作，
叫“原画姿势”，和原画对比时放它。"""

import bpy
import home  # noqa: F401
import numpy as np
from mathutils import Matrix, Vector

# isort: split
from mrelay.asset import twist

OFF = "站直"  # body.py 给身体每个点存的：到标准姿势要挪多少
ACTION = "原画姿势"


def frame(along, side):
    a = along / np.linalg.norm(along)
    s = side - a * (side @ a)
    s = s / np.linalg.norm(s)
    return np.stack([a, s, np.cross(a, s)], 1)


def across(joints, flip):
    """手的横向：从小指根到食指根。"""
    return (np.array(joints["index_01_l"]) - joints["pinky_01_l"]) * flip


def turns(before, after, bones):
    """{骨头: 4×4}，从原来的姿势到标准姿势。没动的骨头不在里面。"""
    out = {}
    for name, _, head, tail in bones:
        if not name.startswith(("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")):
            continue
        flip = np.array([1.0, 1, 1]) if name.endswith("_l") else np.array([-1.0, 1, 1])
        left = name[:-2] + "_l"
        new = next((a, b) for n, _, a, b in after["bones"] if n == name)
        old_way, new_way = tail - head, new[1] - new[0]
        if left.startswith(("upperarm", "lowerarm")):  # the shortest way round, so nothing twists
            turn = np.array(Vector(old_way).rotation_difference(Vector(new_way)).to_matrix())
        else:
            turn = (
                frame(new_way, across(after["joints"], flip))
                @ frame(old_way, across(before["joints"], flip)).T
            )
        m = np.eye(4)
        m[:3, :3] = turn
        m[:3, 3] = new[0] - turn @ head
        out[name] = m
    return out


def shared(move, rig, bones):
    """扭转骨从原来的姿势到标准姿势：跟着自己那一段，再分到手转过去的几成。"""
    ends, out = {n: (head, tail) for n, _, head, tail in bones}, {}
    for name, (part, lead, share, along) in twist.table(rig.data.bones).items():
        if part not in move:
            continue
        rest, above = np.array(rig.data.bones[lead].matrix_local), rig.data.bones[lead].parent.name
        own = np.linalg.inv(rest) @ np.linalg.inv(move.get(above, np.eye(4))) @ move[lead] @ rest
        a, b = (np.array(v, float) for v in ends[part])
        spin = np.array(Matrix.Rotation(share * twist.about(own[:3, :3]), 4, Vector(b - a)))
        spin[:3, 3] = (np.eye(3) - spin[:3, :3]) @ (a + along * (b - a))
        out[name] = move[part] @ spin
    return out


def put(o, points):
    m = np.linalg.inv(np.array(o.matrix_world))
    o.data.vertices.foreach_set("co", (points @ m[:3, :3].T + m[:3, 3]).astype("f").ravel())
    o.data.update()


def stand(rig, parts, body, before, after, bones):
    """`before`、`after` 是 {joints, bones}；`bones` 是骨架现在的骨头。返回衣服里最多的一点挪了多远。"""
    move = turns(before, after, bones)
    most, carried = 0.0, move | shared(move, rig, bones)
    for o in parts:
        m = np.array(o.matrix_world)
        p = np.empty(len(o.data.vertices) * 3, "f")
        o.data.vertices.foreach_get("co", p)
        p = p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]
        if o == body:
            d = np.empty(len(p) * 3, "f")
            o.data.attributes[OFF].data.foreach_get("vector", d)
            put(o, p + d.reshape(-1, 3))
            o.data.attributes.remove(o.data.attributes[OFF])
            continue
        names = {g.index: g.name for g in o.vertex_groups}
        if not any(n in carried for n in names.values()):
            continue
        q = p.copy()
        for v in o.data.vertices:
            for g in v.groups:
                t = carried.get(names[g.group])
                if t is not None:
                    q[v.index] += g.weight * (t[:3, :3] @ p[v.index] + t[:3, 3] - p[v.index])
        most = max(most, float(np.linalg.norm(q - p, axis=1).max()))
        put(o, q)

    rest = {b.name: b.matrix_local.copy() for b in rig.data.bones}
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, _, head, tail in after["bones"]:
        b = rig.data.edit_bones[name]
        b.head, b.tail = Vector(head), Vector(tail)
        if name in move:
            b.align_roll(Matrix(move[name].tolist()).to_3x3() @ rest[name].to_3x3() @ Vector((0, 0, 1)))
    for name, part, head, tail in twist.bones(after["bones"]):
        if name in rig.data.edit_bones:
            b = rig.data.edit_bones[name]
            b.head, b.tail, b.roll = Vector(head), Vector(tail), rig.data.edit_bones[part].roll
    bpy.ops.object.mode_set(mode="POSE")
    for name, *_ in after["bones"]:  # parents come first
        if name in move:
            pose = rig.pose.bones[name]
            pose.rotation_mode = "QUATERNION"
            pose.matrix = Matrix(np.linalg.inv(move[name]).tolist()) @ rig.data.bones[name].matrix_local
            bpy.context.view_layer.update()
    for name in move:
        rig.pose.bones[name].keyframe_insert("rotation_quaternion", frame=1)
        rig.pose.bones[name].keyframe_insert("location", frame=1)
    action = rig.animation_data.action
    action.name, action.use_fake_user = ACTION, True
    rig.animation_data_clear()
    for pose in rig.pose.bones:
        pose.matrix_basis = Matrix.Identity(4)
    bpy.ops.object.mode_set(mode="OBJECT")
    return most
