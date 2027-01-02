# SPDX-License-Identifier: GPL-3.0-only
"""Local fitting of a basic humanoid for the MRelay import and control pipeline."""

from __future__ import annotations

import json

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import rig
from .backend import Model


def points(obj, inverse):
    data = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
    obj.data.vertices.foreach_get("co", data.ravel())
    m = np.asarray(inverse @ obj.matrix_world)
    return data @ m[:3, :3].T + m[:3, 3]


def frame(meshes):
    """Return an upright canonical basis without changing the imported world pose."""
    world = np.concatenate([points(o, Matrix.Identity(4)) for o in meshes])
    if len(world) < 64 or not np.isfinite(world).all():
        return None
    low, high = np.percentile(world, [0.15, 99.85], axis=0)
    h = high[2] - low[2]
    if h < 1e-6:
        return None
    z = (world[:, 2] - low[2]) / h
    feet = world[z < 0.15]
    upper = world[(z > 0.52) & (z < 0.90)]
    if len(feet) < 6 or len(upper) < 16:
        return None
    axis = 0 if np.ptp(upper[:, 0]) >= np.ptp(upper[:, 1]) else 1
    x = np.eye(3)[axis]
    y = np.cross([0.0, 0.0, 1.0], x)
    # Use the ankle and toe centres to determine which way the figure faces.
    ankles = world[(z > 0.075) & (z < 0.16)]
    toes = world[z < 0.05]
    if len(toes) and len(ankles) and np.median(toes @ y) - np.median(ankles @ y) > 0.016 * h:
        x, y = -x, -y
    center = np.median(ankles if len(ankles) > 5 else feet, axis=0)
    center[2] = low[2]
    middle = np.percentile(feet @ x, [5, 95]).mean()
    center += (middle - center @ x) * x
    basis = Matrix(np.stack([x, y, [0, 0, 1.0]], axis=1).tolist()).to_4x4()
    basis.translation = Vector(center)
    return basis @ Matrix.Scale(float(h / 1.65), 4)


def landmarks(co):
    """Find ankle, arm and trunk cross sections of a standing A/T pose."""
    if len(co) < 64 or not np.isfinite(co).all():
        return None
    bottom, top = np.percentile(co[:, 2], [0.15, 99.85])
    h = top - bottom
    if h < 0.00001:
        return None
    p = co / h
    p[:, 2] -= bottom / h
    z = p[:, 2]
    legs = p[(z > 0.10) & (z < 0.31)]
    if len(legs) < 8:
        return None
    cx = float(np.percentile(legs[:, 0], [8, 92]).mean())
    # Long ponytails can reach the shins on one side. If the shin envelope
    # is much wider than both soles, anchor the centreline at the feet.
    soles = p[z < 0.065]
    if len(soles) > 10:
        front = soles[soles[:, 1] < np.percentile(soles[:, 1], 3) + 0.145]
        if len(front) > 10:
            limits = np.percentile(front[:, 0], [4, 96])
            if 0.045 < np.ptp(limits) < 0.26 and np.ptp(legs[:, 0]) > np.ptp(limits) * 1.45:
                cx = float(limits.mean())
                clean = legs[
                    (np.abs(legs[:, 0] - cx) < 0.144) & (np.abs(legs[:, 1] - np.median(front[:, 1])) < 0.125)
                ]
                if len(clean) > 8:
                    legs = clean
    x = p[:, 0] - cx
    trunk = p[(z > 0.59) & (z < 0.76) & (np.abs(x) < 0.07)]
    if len(trunk) < 5:
        return None
    if not (0.26 < np.ptp(x) < 1.65 and np.ptp(p[:, 1]) < 0.98):
        return None
    cy = float(np.median(trunk[:, 1]))
    # Ignore long hair lying far behind the shoulder plane.
    reach = (z > 0.40) & (z < 0.92) & (np.abs(p[:, 1] - cy) < 0.122)
    feet = p[(z < 0.12) & (np.abs(x) < 0.17) & (np.abs(p[:, 1] - cy) < 0.16)]
    if len(feet) < 6:
        return None
    narrow = np.abs(x) < 0.103

    def mid(level, default):
        band = p[narrow & (np.abs(z - level) < 0.033) & (np.abs(p[:, 1] - cy) < 0.106)]
        return float(np.median(band[:, 1])) if len(band) else default

    neck_z = 0.806
    widths = []
    for level in np.linspace(0.765, 0.855, 13):
        band = x[(np.abs(z - level) < 0.012) & (np.abs(p[:, 1] - cy) < 0.065) & (np.abs(x) < 0.109)]
        if len(band) >= 10:
            widths.append((np.percentile(np.abs(band), 73) + 0.14 * abs(level - 0.81), level))
    if widths:
        neck_z = float(np.clip(min(widths)[1], 0.787, 0.843))
    hip_z = 0.515
    # Approximate crotch height from the first broad midline patch above the knees.
    gap = z[(np.abs(x) < 0.013) & (z > 0.395) & (z < 0.56) & (np.abs(p[:, 1] - cy) < 0.064)]
    if len(gap) > 4:
        hip_z = float(np.clip(np.percentile(gap, 10) + 0.042, 0.49, 0.566))

    def v(x, y, z):
        return Vector((float((cx + x) * h), float(y * h), float(z * h + bottom)))

    hip_y = mid(hip_z, cy)
    # A flared skirt or bustle can outnumber the pelvis at waist level.
    # Trust the thigh cross sections only where *both* agree with the spine
    # and the measured hip would place the pivot outside the leg envelope.
    band = (z > 0.305) & (z < 0.39) & (np.abs(x) < 0.083) & (np.abs(p[:, 1] - cy) < 0.105)
    sections = [p[band & (sign * x > 0.01), 1] for sign in (1, -1)]
    if all(len(s) >= 8 for s in sections):
        centers = [float(np.percentile(s, [12, 88]).mean()) for s in sections]
        center = sum(centers) * 0.5
        if (
            abs(centers[0] - centers[1]) < 0.024
            and abs(center - cy) < 0.032
            and abs(center - hip_y) > 0.036
            and abs(hip_y - cy) > 0.028
        ):
            hip_y = center
    neck_y = mid(neck_z, cy)
    pelvis = v(0, hip_y, hip_z)
    waist = v(0, mid(0.621, cy), max(0.605, hip_z + 0.072))
    chest = v(0, mid(0.70, cy), 0.697)
    neck = v(0, neck_y, neck_z)
    skull = v(0, neck_y, neck_z + 0.043)
    layout = [
        ("全ての親", None, v(0, hip_y, 0), v(0, hip_y, 0.06), False),
        ("センター", "全ての親", v(0, hip_y, 0.40), pelvis, False),
        ("下半身", "センター", waist, pelvis, True),
        ("上半身", "センター", waist, chest, True),
        ("上半身2", "上半身", chest, neck, True),
        ("首", "上半身2", neck, skull, True),
        ("頭", "首", skull, v(0, neck_y, 0.96), True),
    ]
    for side, sign in [("左", 1), ("右", -1)]:
        dx = x * sign
        side_legs = legs[(legs[:, 0] - cx) * sign > 0.005]
        if len(side_legs) < 3:
            return None
        ankle_x = float(np.median((side_legs[:, 0] - cx) * sign))
        if not 0.012 < ankle_x < 0.21:
            return None
        side_feet = feet[(feet[:, 0] - cx) * sign > 0]
        if len(side_feet) < 3:
            return None
        ankle_y = float(np.percentile(side_feet[:, 1], 62))
        toe_y = float(min(ankle_y - 0.04, np.percentile(side_feet[:, 1], 12)))
        knee_band = p[(np.abs(z - 0.30) < 0.05) & (dx > 0.01) & (dx < 0.15) & (np.abs(p[:, 1] - cy) < 0.105)]
        hip_x = float(np.clip(ankle_x * 0.78, 0.037, 0.061))
        knee_x = (
            float(np.clip(np.median(np.abs(knee_band[:, 0] - cx)), 0.025, 0.15))
            if len(knee_band)
            else (hip_x + ankle_x) * 0.5
        )
        thigh = v(sign * hip_x, hip_y, hip_z)
        knee = v(sign * knee_x, (hip_y + ankle_y) * 0.5 - 0.014, 0.305)
        ankle = v(sign * ankle_x, ankle_y, 0.073)
        toe = v(sign * ankle_x, toe_y, 0.021)
        end = v(sign * ankle_x, toe_y - 0.033, 0.021)
        ext = dx[reach & (dx > 0.105)]
        if len(ext) < 8:
            return None
        span = float(np.percentile(ext, 99))
        if not 0.185 < span < 0.76:
            return None
        hand_zone = p[reach & (dx > span * 0.87)]
        hand_z = float(np.median(hand_zone[:, 2]))
        shoulder_z = float(np.clip(neck_z - 0.039, 0.741, 0.809))
        shoulder_x = float(np.clip(span * 0.213, 0.064, 0.104))
        palm = span - 0.145 * (span - shoulder_x)

        def arm_point(xx, elbow=False):
            guess = shoulder_z + (hand_z - shoulder_z) * (xx - shoulder_x) / (span - shoulder_x)
            band = p[reach & (np.abs(dx - xx) < 0.022) & (np.abs(z - guess) < 0.08)]
            yy = cy
            if len(band) > 2:
                guess = 0.26 * guess + 0.74 * np.median(band[:, 2])
                yy = float(np.median(band[:, 1]))
            return v(sign * xx, yy + (0.014 if elbow else 0), guess)

        clav = v(sign * 0.016, neck_y, shoulder_z + 0.017)
        shoulder = v(sign * shoulder_x, cy, shoulder_z)
        elbow = arm_point((palm + shoulder_x) * 0.51, True)
        wrist = arm_point(palm)
        tip = arm_point(span)
        for names, parent, pts in [
            (("足", "ひざ", "足首", "つま先"), "下半身", [thigh, knee, ankle, toe, end]),
            (("肩", "腕", "ひじ", "手首"), "上半身2", [clav, shoulder, elbow, wrist, tip]),
        ]:
            for i, suffix in enumerate(names):
                name = side + suffix
                layout.append((name, parent, pts[i], pts[i + 1], True))
                parent = name
    return layout


def _classify(meshes):
    from types import SimpleNamespace

    from . import skinning

    meshes = [o for o in meshes if o.type == "MESH" and len(o.data.vertices)]
    basis = frame(meshes) if meshes else None
    if basis is None:
        raise ValueError("无法识别直立人形网格")
    co, edges, slices = skinning._geometry(SimpleNamespace(matrix_world=basis), meshes)
    layout = landmarks(co)
    if not layout:
        raise ValueError("无法确定人形关节，请使用直立 A/T 姿势")
    bones = [SimpleNamespace(name=n, head_local=h, tail_local=t) for n, _, h, t, deform in layout if deform]
    heads, tails, origin, scale, side, roles = skinning._frame(bones)
    xyz = (co - origin) / scale
    parts = {}
    labels = np.zeros(len(co), dtype=np.uint8)
    skinning._fit_islands(
        xyz,
        np.zeros((len(co), len(bones)), dtype=np.float32),
        skinning._Surface(xyz, edges),
        heads,
        tails,
        roles,
        side,
        [],
        parts,
        labels,
    )
    return parts, labels, slices


def identify(meshes):
    """Read-only geometric preview. Return disjoint vertex counts as in mr_skin_report.parts."""
    return _classify(meshes)[0]


def part_indices(meshes, kind):
    """Use mesh-local vertex indices, without changing selection, visibility or mode."""
    from .skinning import PARTS

    if kind not in PARTS:
        raise ValueError("未识别的模型部位")
    _, labels, slices = _classify(meshes)
    value = PARTS.index(kind)
    result = {}
    for obj, start, end in slices:
        indices = np.flatnonzero(labels[start:end] == value)
        if len(indices):
            result[obj] = indices.tolist()
    return result


def load_static(context, path, notes, *, raw=False):
    # Reuse the Studio format adapters. Preserve mesh transforms and shape keys.
    from ..infheart.src.studio.core.model_import import _resolve_model_import, _run_scene_importer

    before = set(bpy.data.objects)
    source, kind = _resolve_model_import(str(path))
    if kind not in {"obj", "fbx", "gltf"}:
        raise ValueError("仅支持 OBJ、FBX、GLB 或 glTF")
    _run_scene_importer(source, kind, context=context, weld=False)
    context.view_layer.update()
    objects = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in objects if o.type == "MESH" and o.data.polygons]
    if not meshes:
        raise ValueError("文件中没有角色网格")
    if kind == "obj":
        from . import obj_materials

        obj_materials.repair(path, meshes, notes)
    if any(o.type == "ARMATURE" for o in objects) or any(
        o.find_armature() or any(m.type == "ARMATURE" for m in o.modifiers) for o in meshes
    ):
        notes.append("文件含骨架或蒙皮设置，已保留并跳过自动建骨")
        return None, next((o for o in objects if o.type == "ARMATURE"), meshes[0])
    if raw:
        selected = context.view_layer.objects.active
        return None, selected if selected in meshes else meshes[0]
    basis = frame(meshes)
    if basis is None or not landmarks(np.concatenate([points(o, basis.inverted_safe()) for o in meshes])):
        notes.append("未确认直立 A/T 姿势人形，已保留导入网格")
        return None, meshes[0]
    model = Model.create(path.stem, scale=0.08)
    root = model.rootObject()
    root["mr_source"] = str(path)
    root.matrix_world = basis
    arm = model.armature()
    context.view_layer.update()
    for obj in meshes:
        world = obj.matrix_world.copy()
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        obj.parent = arm
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = Matrix.Identity(4)
        obj.data.transform(arm.matrix_world.inverted_safe() @ world, shape_keys=True)
        obj.data.update()
    context.view_layer.update()
    return root, arm


def fit(root, notes, progress, static=False):
    model = Model(root)
    arm = model.armature()
    meshes = list(model.meshes())
    if not meshes:
        return False
    if not static:
        deform = {b.name for b in arm.data.bones if b.use_deform}
        if len(deform) > 2 or next(iter(model.rigidBodies()), None) is not None:
            return False
        if len(arm.data.bones) > 3:
            return False
        # Bone count alone cannot distinguish a small intentional rig from an
        # unbound export. The importer adds a single 全ての親 for bone-free PMX.
        dummy = len(arm.data.bones) == 1 and "全ての親" in arm.data.bones
        for obj in meshes:
            if any(
                g.name in {"mmd_sdef_mask", "MR • QDEF"} or (g.lock_weight and g.name in deform)
                for g in obj.vertex_groups
            ):
                return False
            if obj.data.shape_keys and "mmd_sdef_c" in obj.data.shape_keys.key_blocks:
                return False
            indices = {g.index for g in obj.vertex_groups if g.name in deform}
            if (
                not dummy
                and indices
                and any(g.group in indices and g.weight > 0 for v in obj.data.vertices for g in v.groups)
            ):
                return False
    progress(0.12, "定位肩、肘、髋和膝关节")
    layout = landmarks(np.concatenate([points(o, arm.matrix_world.inverted_safe()) for o in meshes]))
    if not layout:
        if static:
            raise ValueError("无法确定人形关节，请使用直立 A/T 姿势")
        return False
    rig.activate(arm)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        eb = arm.data.edit_bones
        for b in eb:
            b.use_deform = False
        for name, parent, start, end, skin in layout:
            b = eb.get(name) or eb.new(name)
            b.use_connect = False
            b.head, b.tail = start, end
            b.parent = eb[parent] if parent else None
            b.use_deform = skin
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    for name, _, _, _, _ in layout:
        arm.pose.bones[name].mmd_bone.name_j = name
    bpy.context.view_layer.update()
    from . import skinning

    result = skinning.solve(arm, meshes, lambda value, label: progress(0.20 + 0.52 * value, label))
    if result.get("unweighted"):
        raise ValueError("自动权重仍有未绑定顶点，已取消生成")
    root["mr_skin_report"] = json.dumps(result, ensure_ascii=False)
    root["mr_autobind"] = True
    if static:
        from . import bind_review

        progress(0.725, "检查硬质部件并复测关节")
        result["rigid_parts"] = bind_review.fit_parts(root)
        result["collar"] = bind_review.fit_parts(root, collar=True)
        root["mr_skin_report"] = json.dumps(result, ensure_ascii=False)
    if result.get("needs_review"):
        notes.append("试姿检测到局部拉伸，请查看绑定检查")
    return True
