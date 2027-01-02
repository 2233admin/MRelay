# SPDX-License-Identifier: GPL-3.0-only
"""Small local gesture vocabulary, native F-curves and bounded verification."""

import json
from math import acos, isfinite, radians

import bpy
from mathutils import Euler

from . import assistant, backend, diagnostics, retarget, rig

CAMERAS = ("KEEP", "FULL", "MID", "PUSH", "PULL", "MID_PUSH")
GESTURES = (
    "LOOK_LEFT",
    "LOOK_RIGHT",
    "CENTER",
    "NOD",
    "SHAKE",
    "TILT_LEFT",
    "TILT_RIGHT",
    "BOW",
    "BLINK",
    "WAIT",
)


def plan(beats, seconds, camera, repair, fps):
    if not isinstance(beats, str) or len(beats) > 280 or camera not in CAMERAS or type(repair) != bool:
        raise ValueError("镜头、分段动作或修复选项无效")
    order = [x.strip().upper() for x in beats.split(",")]
    if not 1 <= len(order) <= 12 or not all(x in GESTURES for x in order):
        raise ValueError("动作超出本机模板范围。可组合转头、回正、眨眼、点头、摇头、歪头、鞠躬和停顿")
    if (
        type(seconds) != int
        or not 2 <= seconds <= 30
        or seconds < 0.6 * len(order)
        or fps * seconds < len(order) * 8
    ):
        raise ValueError("请使用 2 到 30 整秒，每段至少 0.6 秒和 8 帧")
    return order


def _poses(order, first, last, side):
    # Angles are expressed in the character's rest frame. Leading turns persist.
    yaw = tilt = 0.0
    keys = {}
    for i, code in enumerate(order):

        def key(t, pitch=0.0, roll=0.0, turn=0.0, bow=0.0):
            frame = round(first + (last - first) * (i + t) / len(order))
            keys[frame] = (pitch, tilt + roll, yaw + turn, bow)

        key(0.0)
        if code in ("LOOK_LEFT", "LOOK_RIGHT", "CENTER", "TILT_LEFT", "TILT_RIGHT"):
            sign = 1 if code.endswith("LEFT") else -1
            if code.startswith("LOOK"):
                target = 28.0 * side * sign
                key(0.16, pitch=1.6, turn=0.16 * (target - yaw))
                key(0.59, pitch=-1.8, roll=-1.5 * sign, turn=1.045 * (target - yaw))
                yaw = target
            elif code.startswith("TILT"):
                target = 12.0 * side * sign
                key(0.62, pitch=-0.8, roll=1.06 * (target - tilt))
                tilt = target
            else:
                key(0.65, pitch=1.2, turn=-yaw * 1.02, roll=-tilt * 1.02)
                yaw = tilt = 0.0
        elif code == "NOD":
            key(0.16, -2.5)
            key(0.43, 16.0)
            key(0.56, 14.0)
            key(0.82, -1.1)
        elif code == "SHAKE":
            key(0.19, pitch=1.0, turn=15.0 * side)
            key(0.49, pitch=-1.0, turn=-16.0 * side)
            key(0.76, turn=6.0 * side)
        elif code == "BOW":
            key(0.12, -1.0, bow=-1.0)
            key(0.47, 8.0, bow=24.0)
            key(0.63, 7.0, bow=24.0)
            key(0.9, -1.0, bow=1.0)
        key(1.0)
    return sorted(keys.items())


def _targets(root):
    arm = backend.Model(root).armature()
    body = rig.map_body(arm)
    actor = root.get("mr_rig") if root.get("mr_mode") in ("BLENDER", "HYBRID") else arm
    if not actor or "spine.006" not in body:
        raise ValueError("未找到可靠的头部骨骼，请先核对绑定")
    uses_controls = actor != arm

    def get(k):
        if k not in body:
            return None
        return actor.pose.bones.get(retarget.control(k) if uses_controls else body[k].name)

    items = [
        (pb, weight, lean)
        for k, weight, lean in [
            ("spine.001", 0.04, 0.62),
            ("spine.003", 0.04, 0.38),
            ("spine.004", 0.23, 0.0),
            ("spine.006", 0.69, 0.0),
        ]
        if (pb := get(k))
    ]
    if not get("spine.006"):
        raise ValueError("控制器没有可用的头部通道")
    w = sum(row[1] for row in items)
    v = sum(row[2] for row in items)
    targets = [
        (b, a / w, lean / (v or 1.0), b.bone.matrix_local.to_quaternion(), b.matrix_basis.to_quaternion())
        for b, a, lean in items
    ]
    side = 1
    if "upper_arm.L" in body and "upper_arm.R" in body:
        side = 1 if body["upper_arm.L"].head_local.x >= body["upper_arm.R"].head_local.x else -1
    return arm, actor, targets, side, body["spine.006"].name


def _key(pb, rest, base, turn, frame, previous):
    q = base @ rest.inverted() @ turn @ rest
    q.normalize()
    if pb.rotation_mode == "QUATERNION":
        prop = "rotation_quaternion"
        q.make_compatible(previous.get(pb.name, base))
        pb.rotation_quaternion = q
        previous[pb.name] = q
    elif pb.rotation_mode == "AXIS_ANGLE":
        raise ValueError("此动作暂不支持轴角控制器")
    else:
        prop = "rotation_euler"
        e = q.to_euler(pb.rotation_mode, previous.get(pb.name, pb.rotation_euler))
        pb.rotation_euler = e
        previous[pb.name] = e
    if not pb.keyframe_insert(prop, frame=frame, group=pb.name):
        raise RuntimeError("无法写入 " + pb.name + " 的旋转关键帧")


def _blink_target(meshes):
    names = ("まばたき", "瞬き", "眨眼", "闭眼", "閉眼", "blink", "eye_blink", "eyesclosed")
    for obj in meshes:
        keys = obj.data.shape_keys
        if not keys or not keys.use_relative or not keys.is_editable or keys.library or obj.data.users != 1:
            continue
        anim = keys.animation_data
        if anim and (anim.action or anim.nla_tracks):
            continue
        for key in keys.key_blocks[1:]:
            if key.name.lower() not in names or key.mute or key.slider_max < 1 or abs(key.value) > 0.001:
                continue
            if anim and any(d.data_path == key.path_from_id("value") for d in anim.drivers):
                continue
            return keys, key, bool(anim), key.value
    raise ValueError("没有可独立使用的眨眼键，已有动画或驱动的表情不会被覆盖")


def _blink(scene, info, order, start, end, fps):
    keys, key, _, _ = info
    values = {start: 0.0, end: 0.0}
    for i, code in enumerate(order):
        if code != "BLINK":
            continue
        frame = round(start + (end - start) * (i + 0.48) / len(order))
        values.update(
            {frame - max(1, round(0.08 * fps)): 0.0, frame: 1.0, frame + max(1, round(0.12 * fps)): 0.0}
        )
    for f, v in sorted(values.items()):
        scene.frame_set(f)
        key.value = v
        if not key.keyframe_insert("value", frame=f, group="眨眼"):
            raise ValueError("眨眼键写入失败")
    for f, v in values.items():
        scene.frame_set(f)
        if abs(key.value - v) > 0.01:
            raise ValueError("眨眼通道没有按预期变化")
    keys.animation_data.action.name = "MR • 眨眼"


def create(root, *, beats, seconds=5, camera="KEEP", repair=True, progress=None):
    if camera != "KEEP":
        from . import shot_camera
    from bpy_extras import anim_utils

    notify = progress or (lambda *_: None)
    ctx = bpy.context
    s = ctx.scene
    fps = s.render.fps / s.render.fps_base
    order = plan(beats, seconds, camera, repair, fps)
    assistant.allow_edit(root)
    arm, actor, targets, side, head = _targets(root)
    meshes = list(backend.Model(root).meshes())
    if not meshes:
        raise ValueError("未找到角色网格")
    for obj in {arm, actor, root}:
        anim = obj.animation_data
        if anim and (anim.action or any(not t.mute and len(t.strips) for t in anim.nla_tracks)):
            raise ValueError("角色已有动画。已保留动作，请先在空动作副本上生成片段")
    if "BOW" in order and not any(lean for _, _, lean, *_ in targets):
        raise ValueError("鞠躬需要躯干骨骼")
    if any(any(pb.lock_rotation) or pb.rotation_mode == "AXIS_ANGLE" for pb, *_ in targets):
        raise ValueError("角色旋转通道受限，已保留原设置")
    if actor.animation_data:
        paths = {
            pb.path_from_id("rotation_quaternion" if pb.rotation_mode == "QUATERNION" else "rotation_euler")
            for pb, *_ in targets
        }
        if any(f.data_path in paths and not f.mute for f in actor.animation_data.drivers):
            raise ValueError("旋转由驱动器控制，请先检查绑定")
    old_camera, old_end, old_frame, sub = s.camera, s.frame_end, s.frame_current, s.frame_subframe
    first = max(old_frame, s.frame_start)
    last = first + round(seconds * fps) - 1
    if last > 1048574:
        raise ValueError("动作超出 Blender 帧范围")
    if camera != "KEEP" and any(mark.camera and mark.frame <= last for mark in s.timeline_markers):
        raise ValueError("已有镜头切换标记，保留原镜头或先在单独场景试做")
    poses = _poses(order, first, last, side)
    blink = _blink_target(meshes) if "BLINK" in order else None
    notify(0.02, "核对骨架、动作和接缝")
    report = (
        assistant.finish(root.name, progress=lambda p, m: notify(0.02 + p * 0.37, m))
        if repair
        else diagnostics.check(root.name)
    )
    blocked = (
        report.get("incomplete")
        or report.get("comparison", {}).get("rollback")
        or report.get("connections", {}).get("warnings")
        or report.get("weights", {}).get("invalid")
        or report.get("geometry", {}).get("totals", {}).get("invalid_vertices")
        or report.get("weights", {}).get("unweighted", 0) == report.get("vertices")
    )
    if blink and any(d.get("key") == blink[1].name for d in report.get("expressions", {}).get("details", [])):
        blocked = True
    if blocked:
        return dict(
            name=root.name,
            completed=False,
            summary="角色仍需修复，未生成动画",
            issues=report.get("issues", []),
            recommendations=report.get("recommendations", []),
            comparison=report.get("comparison", {}),
        )
    had_anim = bool(actor.animation_data)
    old_basis = {pb.name: pb.matrix_basis.copy() for pb, *_ in targets}
    from . import snapshot, staging

    before = snapshot()
    try:
        s.frame_end = max(last, s.frame_end)
        s.frame_set(first)
        notify(0.40, "建立独立动画片段")
        anim = actor.animation_data_create()
        anim.action = bpy.data.actions.new("MR • " + root.name + " • " + str(first))
        clip_name = anim.action.name
        previous = {}
        for i, (frame, (pitch, tilt, yaw, bow)) in enumerate(poses):
            s.frame_set(frame)
            for pb, w, lean, rest, base in targets:
                turn = Euler(
                    (radians(pitch * w + bow * lean), radians(tilt * w), radians(yaw * w)), "XYZ"
                ).to_quaternion()
                _key(pb, rest, base, turn, frame, previous)
            notify(
                0.42 + 0.29 * (i + 1) / len(poses), "生成动作关键帧 " + str(i + 1) + " / " + str(len(poses))
            )
        bag = anim_utils.action_get_channelbag_for_slot(anim.action, anim.action_slot)
        if not bag or not bag.fcurves:
            raise RuntimeError("动作没有可编辑曲线")
        for curve in bag.fcurves:
            if len(curve.keyframe_points) != len(poses):
                raise RuntimeError("关键帧写入不完整")
            for p in curve.keyframe_points:
                p.interpolation = "BEZIER"
                p.handle_left_type = "AUTO_CLAMPED"
                p.handle_right_type = "AUTO_CLAMPED"
            curve.update()
        if blink:
            _blink(s, blink, order, first, last, fps)
        s.frame_set(first)
        cam = None
        if camera != "KEEP":
            notify(0.75, "按画幅和角色比例设置新镜头")
            cam = shot_camera.add(s, arm, meshes, camera, first, last)
            s.camera = cam
        rotations = []
        for i, (frame, _) in enumerate(poses):
            s.frame_set(frame)
            ev = arm.evaluated_get(ctx.evaluated_depsgraph_get())
            rot = ev.pose.bones[head].matrix.to_quaternion()
            if not all(isfinite(x) for x in rot):
                raise RuntimeError("头部姿态异常")
            rotations.append(rot)
            if cam:
                test = shot_camera.check(s, cam, arm, meshes)
                if not test["ok"]:
                    raise ValueError(test["reason"])
            notify(0.77 + 0.22 * (i + 1) / len(poses), "回读头部姿态与取景")
        peak = max(2.0 * acos(min(1.0, abs(q.dot(rotations[0])))) for q in rotations)
        if any(c not in ("WAIT", "CENTER", "BLINK") for c in order) and peak < radians(2.0):
            raise ValueError("控制器没有带动角色头部，请检查约束")
        result = dict(
            name=root.name,
            completed=True,
            summary=f"动画已生成 · {seconds} 秒 · {first}–{last} 帧 · 已检查 {len(poses)} 个关键姿态",
            beats=order,
            camera=cam.name if cam else "",
            action=clip_name,
            start=first,
            end=last,
            frames_checked=len(poses),
            head_peak_degrees=round(peak * 57.29578, 1),
            comparison=report.get("comparison", {}),
            issues=report.get("issues", [])[:5],
            recommendations=report.get("recommendations", [])[:3],
            scope="已验证旋转曲线、关键姿态和新镜头取景，未检查所有帧的穿插或输出成片。",
        )
        if root.get("mr_autobind"):
            try:
                check = assistant.clip_check(root, [f for f, _ in poses])
            except Exception as exc:
                check = dict(summary="实际动作抽检未完成", skipped=[str(exc)[:120]], needs_review=True)
            root["mr_clip_check"] = json.dumps(check, ensure_ascii=False)
            result["clip_check"] = check
            if check.get("needs_review"):
                result["summary"] += " · 网格变形需复核"
        root["mr_clip_summary"] = result["summary"]
        anim.action["mr_clip"] = json.dumps(result, ensure_ascii=False)
        notify(1.0, "片段就绪")
        return result
    except Exception as ex:
        s.camera, s.frame_end = old_camera, old_end
        if blink:
            keys, key, had_keys, initial = blink
            if not had_keys:
                keys.animation_data_clear()
            else:
                keys.animation_data.action = None
            key.value = initial
        if had_anim:
            actor.animation_data.action = None
        else:
            actor.animation_data_clear()
        for pb, *_ in targets:
            pb.matrix_basis = old_basis[pb.name]
        staging.discard(ctx, snapshot() - before)
        if repair:
            return dict(
                name=root.name,
                completed=False,
                summary="未生成动画，已保留角色整理结果 · " + str(ex)[:150],
                issues=[str(ex)[:150]],
                comparison=report.get("comparison", {}),
            )
        raise
    finally:
        s.frame_set(old_frame, subframe=sub)
