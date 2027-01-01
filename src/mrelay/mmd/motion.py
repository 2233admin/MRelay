# SPDX-License-Identifier: GPL-3.0-only
import bpy

from .backend import FnModel, Model
from .vendor.core.vmd.importer import VMDImporter
from .vendor.core.vpd.importer import VPDImporter


def find_root(obj):
    return (obj.get("mr_owner") or FnModel.find_root_object(obj)) if obj else None


def roots(context):
    return [o for o in context.view_layer.objects if getattr(o, "mmd_type", "") == "ROOT"]


def parse(path):
    if path.suffix.lower() == ".vpd":
        return VPDImporter(str(path), scale=0.08), ["姿势"]
    importer = VMDImporter(str(path), scale=0.08, frame_margin=0)
    v = importer._VMDImporter__vmdFile
    labels = [
        label
        for value, label in (
            (v.boneAnimation, "动作"),
            (v.shapeKeyAnimation, "表情"),
            (v.propertyAnimation, "显示与 IK"),
            (v.cameraAnimation, "镜头"),
            (v.lightAnimation, "灯光"),
            (v.selfShadowAnimation, "阴影"),
        )
        if value
    ]
    if not labels:
        raise ValueError(path.name + " 没有可读取的关键帧")
    return importer, labels


def apply(context, entry, root, notes, timing, layer, fit="ORIGINAL"):
    importer, labels = entry
    if fit == "HEIGHT" and isinstance(root, bpy.types.Object):
        arm = Model(root).armature()
        head = arm.data.bones.get("頭") or arm.data.bones.get("head")
        if head:
            scale = 0.08 * max(0.1, min(10.0, head.head_local.z / 1.2))
            setattr(importer, "_" + type(importer).__name__ + "__scale", scale)
        else:
            notes.append("没有头部定位，保留原比例")
    scene = context.scene
    targets = []
    if set(labels) & {"动作", "表情", "姿势", "显示与 IK"}:
        if root is None:
            raise ValueError("请先选择一个 MMD 角色，再导入动作")
        model = Model(root)
        if set(labels) & {"动作", "姿势", "显示与 IK"}:
            targets.append(model.armature())

        from .rig import aliases, name_map

        lookup = name_map(model.armature())

        def matched(key):
            return key if key in model.armature().pose.bones else lookup.get(aliases(key), key)

        if "姿势" in labels:
            for b in importer._VPDImporter__vpd_file.bones:
                b.bone_name = matched(b.bone_name)
        if "动作" in labels:
            vmd_bones = importer._VMDImporter__vmdFile.boneAnimation
            for key in list(vmd_bones):
                dest = matched(key)
                if dest != key and dest not in vmd_bones:
                    vmd_bones[dest] = vmd_bones.pop(key)
            missing = set(vmd_bones) - set(model.armature().pose.bones.keys())
            if missing:
                notes.append(f"{len(missing)} 个动作骨骼未匹配")
        if "表情" in labels or ("姿势" in labels and importer._VPDImporter__vpd_file.morphs):
            face = model.morph_slider.placeholder(binded=True)
            if face:
                targets.append(face)
            else:
                targets.extend(o for o in model.meshes() if o.data.shape_keys)
        if "显示与 IK" in labels:
            targets.append(root)

    if "镜头" in labels:
        cam = bpy.data.objects.new("MMD Camera", bpy.data.cameras.new("MMD Camera"))
        context.collection.objects.link(cam)
        scene.camera = cam
        targets.append(cam)
    if "灯光" in labels:
        sun = bpy.data.objects.new("MMD Light", bpy.data.lights.new("MMD Light", "SUN"))
        context.collection.objects.link(sun)
        targets.append(sun)
    before = set(bpy.data.actions)
    if "表情" in labels and root:
        from .pmx21 import events

        events(root, importer, notes)
        if not importer._VMDImporter__vmdFile.shapeKeyAnimation:
            targets = [ob for ob in targets if ob.type != "MESH"]
    for obj in targets:
        data = obj.data.shape_keys if obj.type == "MESH" else obj
        anim = data.animation_data
        if anim and anim.action:
            if layer == "NEW":
                old = anim.action
                track = anim.nla_tracks.new()
                track.name = old.name
                track.strips.new(old.name, int(old.frame_range[0]), old)
                track.mute = True
                anim.action = None
            elif layer == "LAYER":
                old = anim.action
                track = anim.nla_tracks.new()
                track.name = old.name
                track.strips.new(old.name, int(old.frame_range[0]), old)
                anim.action = None
        importer.assign(obj)
        if obj.get("mr_channels"):
            from .face import redirect

            redirect(obj)
        if layer == "LAYER" and anim and anim.action and anim.nla_tracks:
            anim.action_blend_type = "COMBINE"
    base = scene.frame_current
    factor = scene.render.fps / scene.render.fps_base / 30 if timing == "TIME" else 1
    for action in set(bpy.data.actions) - before:
        for al in action.layers:
            for strip in al.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        if factor != 1:
                            for key in curve.keyframe_points:
                                left, co, right = key.handle_left.x, key.co.x, key.handle_right.x
                                key.co.x = base + (co - base) * factor
                                key.handle_left.x = base + (left - base) * factor
                                key.handle_right.x = base + (right - base) * factor
                            curve.update()
        scene.frame_end = max(scene.frame_end, round(action.frame_range[1] + 0.49))
    if "阴影" in labels:
        from .pmx21 import shadow

        shadow(scene, importer._VMDImporter__vmdFile.selfShadowAnimation, base, factor)
        notes.append("自阴影模式和距离已转为自定义属性关键帧")
    scene.frame_set(base)
    if "镜头" in labels and fit == "NATIVE":
        import math

        from .native import camera_copy, sample_camera

        native = camera_copy(cam, context.collection)
        points = importer._VMDImporter__vmdFile.cameraAnimation
        start = math.floor(base + min(k.frame_number for k in points) * factor)
        end = math.ceil(base + max(k.frame_number for k in points) * factor)
        try:
            for frame in range(start, end + 1):
                scene.frame_set(frame)
                sample_camera(cam, native, frame)
        finally:
            scene.frame_set(base)
        scene.camera = native
        cam.hide_set(True)
    if set(labels) & {"姿势", "动作", "显示与 IK"} and root and root.get("mr_mode") == "BLENDER":
        from .retarget import transfer

        n = transfer(root)
        if n:
            notes.append(f"Rigify 已写入 {n} 个采样时刻")
