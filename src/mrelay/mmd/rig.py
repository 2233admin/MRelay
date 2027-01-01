# SPDX-License-Identifier: GPL-3.0-only
import json

import bpy
from mathutils import Matrix, Vector

from .backend import Model


def activate(obj):
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    obj.hide_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def map_body(arm):
    bones = arm.data.bones
    pairs = {
        "spine": "下半身",
        "spine.001": "上半身",
        "spine.003": "上半身2",
        "spine.004": "首",
        "spine.006": "頭",
    }
    for side, jp in [("L", "左"), ("R", "右")]:
        for key, name in zip(
            ("shoulder", "upper_arm", "forearm", "hand", "thigh", "shin", "foot", "toe"),
            ("肩", "腕", "ひじ", "手首", "足", "ひざ", "足首", "つま先"),
        ):
            pairs[key + "." + side] = jp + name
    lookup = name_map(arm)
    return {
        k: bones.get(v) or bones.get(k) or bones[lookup[aliases(v)]]
        for k, v in pairs.items()
        if v in bones or k in bones or aliases(v) in lookup
    }


def suspended_leg_ik(root, arm):
    """Look up only IK constraints that MRelay itself suspended on this rig."""
    for owner, name, target in json.loads(root.get("mr_leg_ik", "[]")):
        pb = arm.pose.bones.get(owner)
        c = pb.constraints.get(name) if pb else None
        if c and c.type == "IK" and c.target == arm and c.subtarget == target:
            yield c


def sync_leg_ik(root, arm, ctrl, mode):
    # The IK solver runs after COPY_TRANSFORMS. Native foot targets would
    # pin the legs in place when Rigify moves its root or its own IK feet.
    if mode != "BLENDER":
        for c in suspended_leg_ik(root, arm):
            c.mute = False
        if "mr_leg_ik" in root:
            del root["mr_leg_ik"]
        return
    changed = json.loads(root.get("mr_leg_ik", "[]"))
    for role, bone in map_body(arm).items():
        if not role.startswith(("thigh.", "shin.", "foot.", "toe.")):
            continue
        pb = arm.pose.bones[bone.name]
        if not any(
            c.type == "COPY_TRANSFORMS" and c.target == ctrl and not c.mute and c.subtarget == "MR-" + role
            for c in pb.constraints
        ):
            continue
        for c in pb.constraints:
            if c.type != "IK" or c.mute or c.target != arm or not c.subtarget:
                continue
            record = [pb.name, c.name, c.subtarget]
            if record not in changed:
                changed.append(record)
            c.mute = True
    if changed:
        root["mr_leg_ik"] = json.dumps(changed, ensure_ascii=False)


def controls(root, mode, notes):
    if mode == "MMD":
        return
    import addon_utils

    arm = Model(root).armature()
    mapped = map_body(arm)
    required = ["spine.001", "spine.004", "spine.006"] + [
        k + "." + side for side in "LR" for k in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot")
    ]
    if any(k not in mapped for k in required):
        notes.append("非标准人形骨架，已保留原绑定")
        return
    try:
        if "." in __package__:
            from ..infheart.src.studio.scene_actions.rigify_convert import ensure_rigify

            ensure_rigify()
        elif not addon_utils.check("rigify")[1] and not addon_utils.enable("rigify", default_set=True):
            raise RuntimeError("Rigify")
    except Exception:
        notes.append("未找到 Rigify，已保留原绑定")
        return
    from rigify.generate import generate_rig
    from rigify.metarigs.basic.basic_human import create

    meta = bpy.data.objects.new("MRelay • Meta", bpy.data.armatures.new("MRelay Meta"))
    bpy.context.collection.objects.link(meta)
    activate(meta)
    create(meta)
    eb = meta.data.edit_bones
    head = {k: v.head_local.copy() for k, v in mapped.items()}
    hip = (head["thigh.L"] + head["thigh.R"]) / 2
    neck = head["spine.004"]
    height = head["spine.006"].z / eb["spine.006"].head.z
    for b in eb:
        b.head *= height
        b.tail *= height

    def fit(key, a, b):
        if (a - b).length > 0.0001:
            eb[key].head, eb[key].tail = a, b

    spine = [
        hip.lerp(head["spine.001"], 0.25),
        head["spine.001"],
        head["spine.001"].lerp(neck, 0.32),
        head["spine.001"].lerp(neck, 0.64),
        neck,
        neck.lerp(head["spine.006"], 0.5),
        head["spine.006"],
        head["spine.006"] + Vector((0, 0, 0.22 * height)),
    ]
    if spine[0].z >= spine[1].z - 0.01:
        spine[0] = spine[1] - Vector((0, 0, 0.09 * height))
    for i in range(7):
        fit("spine" if not i else "spine.%03d" % i, spine[i], spine[i + 1])
    for s in (".L", ".R"):
        a, e, w, t, k, f = [head[x + s] for x in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot")]
        toe = head.get("toe" + s, f + Vector((0, -0.1, -0.04)) * height)
        fit("shoulder" + s, head.get("shoulder" + s, spine[3].lerp(a, 0.3)), a)
        fit("upper_arm" + s, a, e)
        fit("forearm" + s, e, w)
        fit("hand" + s, w, w + (w - e) * 0.38)
        fit("thigh" + s, t, k)
        fit("shin" + s, k, f)
        fit("foot" + s, f, toe)
        fit("toe" + s, toe, toe + Vector((0, -0.07, 0)) * height)
        h = eb["heel.02" + s]
        h.translate(Vector((f.x, f.y + 0.035 * height, toe.z)) - (h.head + h.tail) / 2)
    bpy.ops.object.mode_set(mode="OBJECT")
    generate_rig(bpy.context, meta)
    rig = meta.data.rigify_target_rig
    meta.hide_set(True)
    meta.hide_render = True
    follow = rig.constraints.new("COPY_TRANSFORMS")
    follow.target = root
    follow.mix_mode = "BEFORE_FULL"
    rig.matrix_world = root.matrix_world.inverted_safe() @ arm.matrix_world
    rig.show_in_front = True
    rig["mr_owner"] = root
    root["mr_rig"] = rig
    # Native mode uses rest-aligned helpers. Hybrid uses additive local corrections.
    activate(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    helpers = {}
    for k, src in mapped.items():
        org = rig.data.edit_bones.get("ORG-" + k)
        if not org:
            continue
        b = rig.data.edit_bones.new("MR-" + k)
        b.head = src.head_local
        b.tail = src.tail_local
        b.matrix = src.matrix_local
        b.parent = org
        b.use_deform = False
        helpers[k] = b.name
    bpy.ops.object.mode_set(mode="OBJECT")
    for k, name in helpers.items():
        rig.data.bones[name].hide = True
        pb = arm.pose.bones[mapped[k].name]
        for kind in ("BLENDER", "HYBRID"):
            c = pb.constraints.new("COPY_TRANSFORMS" if kind == "BLENDER" else "COPY_ROTATION")
            c.name = "MRelay • " + kind
            c.target = rig
            c.subtarget = name if kind == "BLENDER" else "ORG-" + k
            c.mute = mode != kind
            if kind == "HYBRID":
                c.owner_space = c.target_space = "LOCAL"
                c.mix_mode = "AFTER"
    c = arm.constraints.new("COPY_TRANSFORMS")
    c.name = "MRelay • Root"
    c.target = rig
    c.subtarget = "root"
    c.mix_mode = "BEFORE_FULL"
    c.owner_space = c.target_space = "LOCAL"
    c.mute = mode != "HYBRID"
    root["mr_control_kind"] = mode
    sync_leg_ik(root, arm, rig, mode)
    arm.hide_set(True)
    activate(rig)
    bpy.context.view_layer.update()


def aliases(name):
    import re
    import unicodedata

    key = unicodedata.normalize("NFKC", name).lower().replace("ひじ", "肘").replace("ひざ", "膝")
    key = re.sub(r"^(def|org)[._ -]", "", key)
    side = ""
    for prefix, suffix, s in [("left", "l", "左"), ("right", "r", "右")]:
        if key.startswith((prefix, s, suffix + "_", suffix + ".")):
            side = s
            key = key[len(prefix) if key.startswith(prefix) else 1 :]
            break
        if key.endswith(("." + suffix, "_" + suffix, " " + suffix, prefix)):
            key = key[: -len(prefix) if key.endswith(prefix) else -2]
            side = s
            break
    key = re.sub("[ ._-]", "", key)
    jp = {
        "hips": "下半身",
        "pelvis": "下半身",
        "spine": "上半身",
        "chest": "上半身2",
        "head": "頭",
        "neck": "首",
        "头": "頭",
        "脖子": "首",
        "肩膀": "肩",
        "上臂": "腕",
        "前臂": "肘",
        "手腕": "手首",
        "大腿": "足",
        "小腿": "膝",
        "脚踝": "足首",
        "脚尖": "つま先",
        "足先": "つま先",
        "center": "センター",
        "groove": "グルーブ",
        "shoulder": "肩",
        "upperarm": "腕",
        "arm": "腕",
        "elbow": "肘",
        "forearm": "肘",
        "lowerarm": "肘",
        "wrist": "手首",
        "hand": "手首",
        "thigh": "足",
        "upleg": "足",
        "upperleg": "足",
        "leg": "足",
        "knee": "膝",
        "shin": "膝",
        "lowerleg": "膝",
        "ankle": "足首",
        "foot": "足首",
        "toe": "つま先",
        "toes": "つま先",
        "footik": "足ik",
        "legik": "足ik",
        "toeik": "つま先ik",
        "eye": "目",
    }
    return side + jp.get(key, key)


def name_map(arm):
    result = {}
    for pb in arm.pose.bones:
        data = getattr(pb, "mmd_bone", None)
        for label in (pb.name, getattr(data, "name_j", ""), getattr(data, "name_e", "")):
            if label:
                result.setdefault(aliases(label), pb.name)
    return result


def modes(root, mode):
    ctrl = root["mr_rig"]
    arm = Model(root).armature()
    last = root.get("mr_control_kind", json.loads(root["mr_settings"])["mode"])
    if mode != "MMD" and last != mode:
        anim = ctrl.animation_data_create()
        if anim.action:
            root["mr_saved_" + last] = anim.action
        anim.action = root.get("mr_saved_" + mode)
        for pb in ctrl.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        root["mr_control_kind"] = mode
    for item in [arm, *arm.pose.bones]:
        for c in item.constraints:
            if c.name.startswith("MRelay •") and c.target == ctrl:
                hybrid = c.type == "COPY_ROTATION" or item == arm
                c.mute = mode == "MMD" or hybrid != (mode == "HYBRID")
    sync_leg_ik(root, arm, ctrl, mode)
    root["mr_mode"] = mode
    arm.hide_set(mode != "MMD")
    ctrl.hide_set(mode == "MMD")
    activate(arm if mode == "MMD" else ctrl)
    bpy.context.view_layer.update()
