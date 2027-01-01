# SPDX-License-Identifier: GPL-3.0-only
"""Optional open-hand rig for newly fitted MRelay characters."""

import bpy
import numpy as np
from mathutils import Vector

from . import rig, skinning
from .backend import Model
from .finger_fit import balance
from .finger_scan import scan

_NAMES = (
    ("親指", "thumb"),
    ("人指", "f_index"),
    ("中指", "f_middle"),
    ("薬指", "f_ring"),
    ("小指", "f_pinky"),
)


def _chains(s, plan):
    prefix = "左" if s == ".L" else "右"
    for digit, (finger, (jp, en)) in enumerate(zip(plan, _NAMES)):
        names = [prefix + jp + "０１２３"[j + int(digit != 0)] for j in range(3)]
        controls = [f"{en}.{j + 1:02d}" + s for j in range(3)]
        yield finger, names, controls


def _weights(arm, slices, s, plan):
    """Split the wrist and fade residual forearm support away from the webbing."""
    jp = "左" if s == ".L" else "右"
    rows = []
    for obj, first, last in slices:
        relevant = [(f, n, (f.ids >= first) & (f.ids < last)) for f, n, _ in _chains(s, plan)]
        if not any(mask.any() for _, _, mask in relevant):
            continue
        if obj.data.users != 1 or obj.mode != "OBJECT" or obj.library or obj.data.library:
            return []
        wrist = obj.vertex_groups.get(jp + "手首")
        if wrist is None or wrist.lock_weight:
            return []
        deform = {
            g.index
            for g in obj.vertex_groups
            if g.name in arm.data.bones and arm.data.bones[g.name].use_deform
        }
        elbow = obj.vertex_groups.get(jp + "ひじ")
        allowed = {wrist.index}
        if elbow and elbow.lock_weight:
            return []
        if elbow:
            allowed.add(elbow.index)
        for finger, names, mask in relevant:
            if any(n in obj.vertex_groups for n in names):
                return []
            for i, mix in zip((finger.ids[mask] - first).tolist(), finger.weights[mask]):
                old = {g.group: g.weight for g in obj.data.vertices[i].groups if g.group in deform}
                weight = old.get(wrist.index, 0.0)
                if set(old) - allowed or abs(sum(old.values()) - 1.0) > 1.0e-5 or weight < 0.20:
                    return []
                if mix[3] > 0.8 and weight < 0.6:
                    return []
                # The wrist band reaches into the base of a splayed thumb.
                # Keep its support there, but not on the fingertip itself.
                lower = old.get(elbow.index, 0.0) if elbow else 0.0
                retain = lower * (mix[0] + 0.65 * mix[1] + 0.16 * mix[2])
                if retain < 0.0001:
                    retain = 0.0
                vals = np.where(mix > 0.0001, mix, 0.0)
                vals *= (1.0 - retain) / vals.sum()
                if lower > 0:
                    rows.append(
                        (
                            obj,
                            i,
                            [wrist.name, elbow.name],
                            (weight, lower),
                            names,
                            [vals[0], retain, *vals[1:]],
                        )
                    )
                else:
                    rows.append((obj, i, [wrist.name], (weight,), names, vals))
    return rows


def _bones(obj, plans, origin, scale, controls, made):
    rig.activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        eb = obj.data.edit_bones
        for s, plan in plans.items():
            parent = "MR-hand" + s if controls else ("左" if s == ".L" else "右") + "手首"
            for finger, names, handles in _chains(s, plan):
                previous = eb[parent]
                for j, name in enumerate(handles if controls else names):
                    b = eb.new(name)
                    made.append(b.name)
                    b.head = Vector(origin + scale * finger.joints[j])
                    b.tail = Vector(origin + scale * finger.joints[j + 1])
                    b.align_roll(Vector(finger.normal))
                    b.parent = previous
                    b.use_connect = j > 0
                    b.use_deform = not controls
                    b.bbone_x = b.bbone_z = b.length * 0.13
                    previous = b
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def _connect(arm, ctrl, plans, mode, collection):
    for s, plan in plans.items():
        for finger, names, handles in _chains(s, plan):
            for name, handle in zip(names, handles):
                pb = arm.pose.bones[name]
                pb.mmd_bone.name_j = name
                c = ctrl.pose.bones[handle]
                c.rotation_mode = "XYZ"
                c.lock_location = (True, True, True)
                c.lock_scale = (True, True, True)
                c.bone.color.palette = "THEME04" if s == ".L" else "THEME02"
                collection.assign(c.bone)
                c.bone.hide = False
                c.bone.hide_select = False
                for kind in ("BLENDER", "HYBRID"):
                    link = pb.constraints.new("COPY_TRANSFORMS" if kind == "BLENDER" else "COPY_ROTATION")
                    link.name = "MRelay • " + kind
                    link.target = ctrl
                    link.subtarget = handle
                    link.target_space = link.owner_space = "LOCAL"
                    link.mute = mode != kind
                    if kind == "HYBRID":
                        link.mix_mode = "AFTER"


def _remove(obj, names):
    if names:
        rig.activate(obj)
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            eb = obj.data.edit_bones
            for name in reversed(names):
                if name in eb:
                    eb.remove(eb[name])
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")


def apply(root):
    """Append hand chains once, immediately after rig.controls. No UI operators."""
    result = dict(applied=False, hands=0, fingers=0, bones=0, controls=0, vertices=0, sides={}, reason="")

    def skip(msg):
        result["reason"] = msg
        return result

    ctrl = root.get("mr_rig")
    if not root.get("mr_autobind") or not ctrl or ctrl.get("mr_owner") != root:
        return skip("仅对新建自动绑定生成手指")
    model = Model(root)
    arm = model.armature()
    ctx = bpy.context
    if (
        ctx.mode != "OBJECT"
        or len(arm.data.bones) != 23
        or any(
            a.data.users != 1 or a.library or a.data.library or (a.animation_data and a.animation_data.action)
            for a in (arm, ctrl)
        )
    ):
        return skip("保留已有骨骼和动作")
    meshes = list(model.meshes())
    bones = [b for b in arm.data.bones if b.use_deform]
    heads, _, origin, scale, _, roles = skinning._frame(bones)
    if len(bones) != 21 or not meshes:
        return skip("未找到标准自动绑定骨架")
    co, edges, slices = skinning._geometry(arm, meshes)
    xyz = (co - origin) / scale
    plans = {}
    rows = []
    adjusted = 0
    for s in (".L", ".R"):
        if "hand" + s not in roles or "forearm" + s not in roles or "MR-hand" + s not in ctrl.data.bones:
            continue
        plan = scan(xyz, edges, heads[roles["hand" + s]], heads[roles["forearm" + s]], s)
        if not plan or any(n in ctrl.data.bones for _, _, names in _chains(s, plan) for n in names):
            continue
        batch = _weights(arm, slices, s, plan)
        if not batch:
            continue
        adjusted += balance(plan, xyz, edges, slices, batch)
        plans[s] = plan
        rows.extend(batch)
    if not plans:
        return skip("没有可靠的五指分叉或手腕权重，已保留整手绑定")
    selected = list(ctx.selected_objects)
    active = ctx.view_layer.objects.active
    hidden = [(o, o.hide_get()) for o in (arm, ctrl)]
    arm_names, ctrl_names, created = [], [], []
    collection = None
    try:
        _bones(arm, plans, origin, scale, False, arm_names)
        _bones(ctrl, plans, origin, scale, True, ctrl_names)
        collection = ctrl.data.collections.new("MRelay • 手指")
        collection.is_visible = True
        _connect(arm, ctrl, plans, root.get("mr_mode") or root.get("mr_control_kind", "BLENDER"), collection)
        for obj, i, parents, _, names, vals in rows:
            for name, value in zip(parents + names, vals):
                vg = obj.vertex_groups.get(name)
                if vg is None:
                    vg = obj.vertex_groups.new(name=name)
                    created.append((obj, name))
                if value > 0.0:
                    vg.add([i], float(value), "REPLACE")
                elif name in parents:
                    vg.remove([i])
        ctx.view_layer.update()
        for name in arm_names:
            if (arm.pose.bones[name].head - arm.data.bones[name].head_local).length > scale * 0.0001:
                raise ValueError("新建指骨偏离静止姿势")
    except Exception as exc:
        for obj, i, parents, old, _, _ in rows:
            for n, v in zip(parents, old):
                obj.vertex_groups[n].add([i], v, "REPLACE")
        for obj, n in reversed(created):
            obj.vertex_groups.remove(obj.vertex_groups[n])
        _remove(arm, arm_names)
        _remove(ctrl, ctrl_names)
        if collection:
            ctrl.data.collections.remove(collection)
        return skip("手指生成已回退 · " + str(exc))
    finally:
        bpy.ops.object.select_all(action="DESELECT")
        for obj, flag in hidden:
            obj.hide_set(flag)
        for obj in selected:
            obj.select_set(True)
        ctx.view_layer.objects.active = active
        ctx.view_layer.update()
    result.update(
        applied=True,
        hands=len(plans),
        fingers=len(plans) * 5,
        bones=len(arm_names),
        webbing=adjusted,
        controls=len(ctrl_names),
        vertices=len(rows),
        sides={s[1:]: 5 for s in plans},
        reason="已生成手指控制" if len(plans) == 2 else "仅处理能确认五指分叉的一侧",
    )
    return result
