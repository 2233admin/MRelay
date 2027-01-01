# SPDX-License-Identifier: GPL-3.0-only
"""Local-space sliders over an independent VMD expression layer."""

import json

import bpy

from .backend import Model
from .rig import activate


def target(root):
    model = Model(root)
    return model.morph_slider.placeholder(binded=True) or next(
        (m for m in model.meshes() if m.data.shape_keys), None
    )


def redirect(obj):
    keys = obj.data.shape_keys
    mapping = json.loads(obj.get("mr_channels", "{}"))
    anim = keys.animation_data
    if not mapping or not anim or not anim.action:
        return
    for layer in anim.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                if anim.action_slot and bag.slot_handle != anim.action_slot.handle:
                    continue
                for curve in bag.fcurves:
                    if curve.data_path in mapping:
                        curve.data_path = '["' + mapping[curve.data_path] + '"]'


def build(root):
    if root.get("mr_face"):
        activate(root["mr_face"])
        return root["mr_face"]
    obj = target(root)
    if not obj:
        raise ValueError("该模型没有表情")
    keys = obj.data.shape_keys
    existing = {f.data_path for f in keys.animation_data.drivers} if keys.animation_data else set()
    blocks = [
        b
        for b in keys.key_blocks[1:]
        if not b.name.lower().startswith(("mmd_", "_")) and b.path_from_id("value") not in existing
    ]
    if not blocks:
        raise ValueError("没有可安全控制的形态键")
    ctrl = bpy.data.objects.new("MRelay • Face", bpy.data.armatures.new("Face"))
    bpy.context.collection.objects.link(ctrl)
    follow = ctrl.constraints.new("COPY_TRANSFORMS")
    follow.target = root
    ctrl["mr_owner"] = root
    ctrl.show_in_front = True
    ctrl.data.display_type = "STICK"
    ctrl.data.show_names = True
    ctrl.data.show_axes = False
    arm = Model(root).armature()
    head = arm.data.bones.get("頭") or arm.data.bones.get("head")
    h = head.head_local.z if head else 1.5
    unit = max(0.02, h * 0.038)
    activate(ctrl)
    bpy.ops.object.mode_set(mode="EDIT")
    names = []
    try:
        for i, block in enumerate(blocks):
            bone = ctrl.data.edit_bones.new(block.name)
            x, z = unit * (5 + 6 * (i // 12)), h + unit * (2 - i % 12)
            bone.head = (x, 0, z)
            bone.tail = (x + unit, 0, z)
            bone.use_deform = False
            names.append(bone.name)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    mapping = {}
    for i, (name, block) in enumerate(zip(names, blocks)):
        pb = ctrl.pose.bones[name]
        pb.lock_location = (True, False, True)
        pb.lock_rotation = (True, True, True)
        pb.lock_scale = (True, True, True)
        limit = pb.constraints.new("LIMIT_LOCATION")
        limit.owner_space = "LOCAL"
        limit.use_min_y = limit.use_max_y = True
        limit.min_y = -unit
        limit.max_y = unit
        limit.use_transform_limit = True
        code = "mr_base_" + str(i)
        mapping[block.path_from_id("value")] = code
        keys[code] = block.value
        keys.id_properties_ui(code).update(min=block.slider_min, max=block.slider_max, description=name)
        drv = block.driver_add("value").driver
        drv.type = "SCRIPTED"
        base = drv.variables.new()
        base.name = "base"
        base.type = "SINGLE_PROP"
        base.targets[0].id_type = "KEY"
        base.targets[0].id = keys
        base.targets[0].data_path = '["' + code + '"]'
        shift = drv.variables.new()
        shift.name = "slide"
        shift.type = "TRANSFORMS"
        var = shift.targets[0]
        var.id = ctrl
        var.bone_target = name
        var.transform_space = "LOCAL_SPACE"
        var.transform_type = "LOC_Y"
        drv.expression = "base+slide/" + str(unit)
    obj["mr_channels"] = json.dumps(mapping)
    root["mr_face"] = ctrl
    redirect(obj)
    bpy.context.view_layer.update()
    return ctrl
