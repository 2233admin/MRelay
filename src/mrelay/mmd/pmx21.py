# SPDX-License-Identifier: GPL-3.0-only
"""PMX 2.1 extension records. Preserve the source parameters for round-trip inspection."""

import json

import bpy

from .vendor.core.model import Model


def soft_bodies(stream):
    result = []
    import os

    if stream._FileReadStream__fin.tell() == os.path.getsize(stream.path()):
        return result
    for _ in range(stream.readCount()):
        item = dict(
            name=stream.readStr(),
            english=stream.readStr(),
            shape=stream.readByte(),
            material=stream.readMaterialIndex(),
            group=stream.readByte(),
            mask=stream.readUnsignedShort(),
            flags=stream.readByte(),
            distance=stream.readInt(),
            clusters=stream.readInt(),
            mass=stream.readFloat(),
            margin=stream.readFloat(),
            aero=stream.readInt(),
            config=stream.readVector(12),
            cluster=stream.readVector(6),
            iterations=[stream.readInt() for _ in range(4)],
            stiffness=stream.readVector(3),
        )
        item["anchors"] = [
            (stream.readRigidIndex(), stream.readVertexIndex(), stream.readByte())
            for _ in range(stream.readCount())
        ]
        item["pins"] = [stream.readVertexIndex() for _ in range(stream.readCount())]
        result.append(item)
    return result


def store(root, model):
    meta = getattr(model, "extensions", {})
    if not meta:
        return
    meta["joints"] = [j.mode for j in model.joints]
    root["mr_pmx21"] = json.dumps(meta, ensure_ascii=False)
    rig = Model(root)
    for ob in rig.joints():
        c = ob.rigid_body_constraint
        kind = ob.get("mr_joint", 0)
        if c and kind:
            c.type = {1: "GENERIC", 2: "POINT", 3: "GENERIC", 4: "SLIDER", 5: "HINGE"}.get(kind, "GENERIC")
    if meta.get("qdef"):
        mesh = rig.firstMesh()
        if mesh:
            # Dual-quaternion skinning only for QDEF. Armature modifiers in
            # multi-modifier mode read the same undeformed vertex positions.
            q = mesh.vertex_groups.new(name="MR • QDEF")
            q.add(meta["qdef"], 1, "REPLACE")
            base = mesh.modifiers.get("mmd_armature")
            if base:
                base.vertex_group = q.name
                base.invert_vertex_group = True
                mod = mesh.modifiers.new("MR • QDEF", "ARMATURE")
                mod.object = base.object
                mod.vertex_group = q.name
                mod.use_deform_preserve_volume = True
                mod.use_multi_modifier = True


def shadow(scene, data, base, factor):
    if not data:
        return
    obj = bpy.data.objects.new("MMD • Self shadow", None)
    scene.collection.objects.link(obj)
    obj.hide_render = True
    obj.empty_display_size = 0.04
    for key in data:
        for prop, value in [("mode", key.mode), ("distance", float(key.distance))]:
            obj[prop] = value
            obj.keyframe_insert(data_path='["' + prop + '"]', frame=base + factor * key.frame_number)
    return obj


def events(root, importer, notes):
    """Expand VMD selector keys; bake damped impulse offsets in bone space."""
    import math

    from mathutils import Vector

    from .vendor.core.vmd import ShapeKeyFrameKey

    meta = json.loads(root.get("mr_pmx21", "{}"))
    if not meta:
        return
    channels = importer._VMDImporter__vmdFile.shapeKeyAnimation
    names = meta.get("names", [])
    for name, options in meta.get("flips", {}).items():
        if not options or not channels.get(name):
            continue
        selectors = channels.pop(name)
        for slot, (index, weight) in enumerate(options, 1):
            if not 0 <= index < len(names):
                continue
            target = channels[names[index]]
            values = {k.frame_number: k for k in target}
            for k in selectors:
                value = values.setdefault(k.frame_number, ShapeKeyFrameKey())
                value.frame_number = k.frame_number
                if round(k.weight * len(options)) == slot:
                    value.weight += weight
            target[:] = [values[i] for i in sorted(values)]
    model = Model(root)
    rigids = {o.get("mr_rigid_index"): o for o in model.rigidBodies()}
    arm = model.armature()
    for name, records in meta.get("impulses", {}).items():
        if not channels.get(name):
            continue
        frames = channels.pop(name)
        for index, local, components in records:
            rb = rigids.get(index)
            pb = arm.pose.bones.get(rb.mmd_rigid.bone) if rb and rb.mmd_rigid.bone else None
            if not pb:
                notes.append("冲量缺少关联骨骼，参数已保留")
                continue
            driver = bpy.data.objects.new("MR • Impulse " + name, None)
            bpy.context.collection.objects.link(driver)
            driver.hide_render = True
            driver.empty_display_size = 0.015
            driver["mr_owner"] = root
            for kind in ("COPY_LOCATION", "COPY_ROTATION"):
                c = pb.constraints.new(kind)
                c.name = "MR • Impulse"
                c.target = driver
                c.owner_space = "LOCAL" if local else "POSE"
                c.target_space = "LOCAL"
                if kind == "COPY_LOCATION":
                    c.use_offset = True
                else:
                    c.mix_mode = "AFTER"
            values = {}
            for key in frames:
                for offset in range(31):
                    t = offset / 30
                    n = key.frame_number + offset
                    values[n] = values.get(n, 0) + key.weight * t * math.exp(-7 * t) * (1 - t)
            for f, value in sorted(values.items()):
                driver.location = Vector(components[:3]).xzy * (value * 0.08)
                driver.rotation_euler = Vector(components[3:]).xzy * (-value)
                driver.keyframe_insert("location", frame=bpy.context.scene.frame_current + f)
                driver.keyframe_insert("rotation_euler", frame=bpy.context.scene.frame_current + f)
            driver.hide_set(True)
            notes.append("冲量使用阻尼骨骼偏移近似")
