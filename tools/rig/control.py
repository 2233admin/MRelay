# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""给游戏骨架配一副 Rigify 控制器：手脚有 IK，手指有总控。

两副骨架分开：导出的只有游戏骨架，它的每根骨头跟着 Rigify 对应的那根走；
头发和裙子的骨链不归 Rigify 管，留给物理。Rigify 是 Blender 自带的。
关节的摆法和 infheart 里 Tripo 转 Rigify 的一样，这里读的是我们自己量的关节。"""

import addon_utils
import bpy
from mathutils import Vector

FINGERS = {"thumb": "thumb", "index": "f_index", "middle": "f_middle", "ring": "f_ring", "pinky": "f_pinky"}
LIMBS = {"clavicle": "shoulder", "upperarm": "upper_arm", "lowerarm": "forearm", "hand": "hand"}
LIMBS |= {"thigh": "thigh", "calf": "shin", "foot": "foot", "ball": "toe"}
TWIN = "GAME-"  # 控制器里跟我们的骨头一模一样的那根
PALMS = {"index": "palm.01", "middle": "palm.02", "ring": "palm.03", "pinky": "palm.04"}


def _bent(a, b, c, way, least=0.02):
    """膝盖和肘要先弯一点点，IK 才知道往哪边弯。"""
    line = (c - a).normalized()
    straight = a + line * (b - a).dot(line)
    off = (b - straight).dot(way)
    want = least * (c - a).length
    return b if off > want else b + way * (want - off)


def layout(rig):
    """{Rigify 人形骨架的骨头: (头, 尾)} 和 {游戏骨头: 它跟着的那根}"""
    at = {b.name: b.head_local.copy() for b in rig.data.bones}
    end = {b.name: b.tail_local.copy() for b in rig.data.bones}
    front = Vector((0, -1, 0))
    low = at["pelvis"]
    places = {
        "spine": (low, at["spine_01"]),
        "spine.001": (at["spine_01"], at["spine_02"]),
        "spine.002": (at["spine_02"], at["spine_03"]),
        "spine.003": (at["spine_03"], at["neck_01"]),
        "spine.004": (at["neck_01"], at["neck_01"].lerp(at["head"], 0.5)),
        "spine.005": (at["neck_01"].lerp(at["head"], 0.5), at["head"]),
        "spine.006": (at["head"], end["head"]),
    }
    follow = {"pelvis": "spine", "spine_01": "spine.001", "spine_02": "spine.002", "spine_03": "spine.003"}
    follow |= {"neck_01": "spine.004", "head": "spine.006"}
    for s, side in (("l", "L"), ("r", "R")):
        hip, ankle, ball, toe = (at[f"{n}_{s}"] for n in ("thigh", "foot", "ball", "ball"))
        toe = end[f"ball_{s}"]
        elbow = _bent(at[f"upperarm_{s}"], at[f"lowerarm_{s}"], at[f"hand_{s}"], -front)
        knee = _bent(hip, at[f"calf_{s}"], ankle, front)
        places[f"pelvis.{side}"] = (low, hip.lerp(low, 0.3))
        places[f"shoulder.{side}"] = (at[f"clavicle_{s}"], at[f"upperarm_{s}"])
        places[f"upper_arm.{side}"] = (at[f"upperarm_{s}"], elbow)
        places[f"forearm.{side}"] = (elbow, at[f"hand_{s}"])
        places[f"hand.{side}"] = (at[f"hand_{s}"], end[f"hand_{s}"])
        places[f"thigh.{side}"] = (hip, knee)
        places[f"shin.{side}"] = (knee, ankle)
        places[f"foot.{side}"] = (ankle, ball)
        places[f"toe.{side}"] = (ball, Vector((toe.x, toe.y, ball.z)))
        long = (ball - ankle).length
        heel = Vector((ankle.x, ankle.y + 0.2 * long, toe.z))
        across = Vector((0.3 * long * (1 if s == "l" else -1), 0, 0))
        places[f"heel.02.{side}"] = (heel - across, heel + across)
        for ours, theirs in LIMBS.items():
            follow[f"{ours}_{s}"] = f"{theirs}.{side}"
        for ours, theirs in FINGERS.items():
            if f"{ours}_01_{s}" not in at:
                continue
            for i in (1, 2, 3):
                places[f"{theirs}.0{i}.{side}"] = (at[f"{ours}_0{i}_{s}"], end[f"{ours}_0{i}_{s}"])
                follow[f"{ours}_0{i}_{s}"] = f"{theirs}.0{i}.{side}"
            if ours in PALMS:
                first = at[f"{ours}_01_{s}"]
                places[f"{PALMS[ours]}.{side}"] = (at[f"hand_{s}"].lerp(first, 0.3), first)
    return places, follow


def add(rig):
    """生成控制器，让游戏骨架跟着它。返回控制器。"""
    if not addon_utils.check("rigify")[1]:
        addon_utils.enable("rigify", default_set=True)
    places, follow = layout(rig)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.ops.object.armature_human_metarig_add()
    meta = bpy.context.view_layer.objects.active
    bpy.ops.object.mode_set(mode="EDIT")
    bones = meta.data.edit_bones
    for b in [b for b in bones if b.name not in places]:
        bones.remove(b)
    assert len(bones) == len(places), f"Rigify 里没有：{sorted(set(places) - set(bones.keys()))}"
    rolls = {b.name: b.z_axis.copy() for b in bones}
    joined = {b.name: b.use_connect for b in bones}
    for b in bones:
        b.use_connect = False
    for name, (head, tail) in places.items():
        bones[name].head, bones[name].tail = head, tail
        bones[name].align_roll(rolls[name])
    for b in bones:
        b.use_connect = joined[b.name] and (b.head - b.parent.tail).length < 1e-6
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.pose.rigify_generate()
    control = meta.data.rigify_target_rig
    control.name = "控制器"
    meta.hide_set(True)
    meta.hide_render = True
    for shape in {b.custom_shape for b in control.pose.bones if b.custom_shape}:
        shape.hide_render = True
    ours = {n: (rig.data.bones[n].head_local.copy(), rig.data.bones[n].tail_local.copy()) for n in follow}
    rolls = {n: rig.data.bones[n].matrix_local.to_3x3() @ Vector((0, 0, 1)) for n in follow}
    bpy.context.view_layer.objects.active = control
    bpy.ops.object.mode_set(mode="EDIT")
    edit = control.data.edit_bones
    for name, theirs in follow.items():  # a twin of our bone, carried by theirs: nothing is turned twice
        assert f"DEF-{theirs}" in edit, theirs
        twin = edit.new(TWIN + name)
        twin.head, twin.tail = ours[name]
        twin.align_roll(rolls[name])
        twin.parent, twin.use_connect, twin.use_deform = edit[f"DEF-{theirs}"], False, False
    bpy.ops.object.mode_set(mode="OBJECT")
    hidden = control.data.collections.new("游戏骨头的替身")
    hidden.is_visible = False
    for name in follow:
        hidden.assign(control.data.bones[TWIN + name])
        tie = rig.pose.bones[name].constraints.new("COPY_TRANSFORMS")
        tie.name = "跟控制器"
        tie.target, tie.subtarget = control, TWIN + name
    return control
