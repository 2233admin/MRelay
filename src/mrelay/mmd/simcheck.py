# SPDX-License-Identifier: GPL-3.0-only
"""One-shot numerical check for the isolated, newly imported character."""

from collections import Counter
from time import monotonic

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import physics, rig
from .assistant import scan


def _world(obj, graph):
    evaluated = obj.evaluated_get(graph)
    vertices = evaluated.data.vertices
    if len(vertices) != len(obj.data.vertices):
        return None
    xyz = np.empty((len(vertices), 3), dtype=np.float32)
    vertices.foreach_get("co", xyz.ravel())
    matrix = np.asarray(evaluated.matrix_world, dtype=np.float32)
    return xyz @ matrix[:3, :3].T + matrix[:3, 3]


def _regions(obj, rec, arm, base):
    groups = {}
    for group in obj.vertex_groups:
        bone = arm.pose.bones.get(group.name)
        meta = getattr(bone, "mmd_bone", None)
        names = {
            rig.aliases(n)
            for n in (group.name, getattr(meta, "name_j", ""), getattr(meta, "name_e", ""))
            if n
        }
        names = {n.lstrip("左右") for n in names}
        if names & {"目", "目先", "目戻", "両目", "眼", "眼球", "瞳", "eyeball"}:
            groups[group.index] = "eyes"
        elif names & {"足首", "足首d", "つま先", "足先ex", "つま先ex", "くるぶし"}:
            groups[group.index] = "feet"
        elif rec.kind(group.name) == "hair":
            groups[group.index] = "hair"
    selected = {name: [] for name in ("eyes", "feet", "hair")}
    for vertex in obj.data.vertices:
        for g in vertex.groups:
            if g.group in groups and g.weight > 0.4:
                selected[groups[g.group]].append(vertex.index)
    selected["skirt"] = [i for i, w in rec.mask(obj, "skirt").items() if w > 0.5]
    regions = {name: np.unique(np.asarray(ids, dtype=np.int32)) for name, ids in selected.items()}
    skirt = regions["skirt"]
    if len(skirt):
        z = base[skirt, 2]
        regions["waist"] = skirt[z >= np.percentile(z, 90)]
        regions["hem"] = skirt[z <= np.percentile(z, 15)]
    return regions


def _driver(root):
    ctrl = root.get("mr_rig")
    if ctrl and root.get("mr_control_kind") == "BLENDER":
        bone = ctrl.pose.bones.get("root")
        if bone and not bone.parent:
            return bone, (ctrl.matrix_world @ bone.bone.matrix_local).to_3x3()
    return root, Matrix.Identity(3)


def _rms(x):
    return float(np.sqrt(np.square(x).sum(axis=1).mean()))


class _Response:
    """Track motion relative to the last still frame, not initial gravity sag."""

    def __init__(self, still):
        self.still = still
        self.previous = {}
        self.series = {"hair": [], "skirt": []}

    def sample(self, mesh, regions, delta, frame):
        for name, rows in self.series.items():
            ids = regions[name]
            if not len(ids):
                continue
            key = (mesh, name)
            current = delta[ids]
            last, reference, velocity = self.previous.get(key, (0.0, 0.0, 0.0))
            step = current - last
            if frame == self.still - 1:
                reference = current
            self.previous[key] = (current, reference, step)
            # Retain the largest mesh-level RMS per region and frame. A single
            # unweighted tip is already covered by the separate peak check.
            if len(rows) < frame:
                rows.append([0.0, 0.0, 0.0, 0.0])
            values = (_rms(current), _rms(current - reference), _rms(step), _rms(step - velocity))
            rows[-1] = [max(a, b) for a, b in zip(rows[-1], values)]

    def report(self, result, prefs, height, scale, fps, travel):
        inventory = result["physics"]
        warnings, tips = result["warnings"], result["tips"]
        for name, title in (("hair", "头发"), ("skirt", "裙摆")):
            spring = bool(inventory["spring_regions"].get(name))
            proxy = bool(inventory["proxy_regions"].get(name))
            cloth = proxy or (inventory["cloth"] > inventory["proxies"] and getattr(prefs, name) == "CLOTH")
            rows = self.series[name]
            if not rows:
                if spring or cloth:
                    warnings.append(title + "已启用模拟，但没有可核对的变形顶点")
                continue
            values = np.asarray(rows)
            motion = values[self.still - 1 :]
            tail = motion[travel:][-6:]
            peak = float(motion[:, 1].max())
            residual, speed, jitter = np.median(tail[:, 1:], axis=0)
            still = float(values[self.still - 2, 0])

            def mm(value):
                return round(float(value) * scale, 3)

            item = dict(
                status="measured",
                still_rms_mm=mm(still),
                response_mm=mm(peak),
                residual_mm=mm(residual),
                step_mm=mm(speed),
                jitter_mm=mm(jitter),
                settle_frames=len(motion) - travel,
            )
            result["regions"][name] = item
            if any(
                group.get(name) or (cloth and group.get("other"))
                for group in (inventory["missing_pins"], inventory["disabled_regions"])
            ):
                item["status"] = "check_setup"
                continue
            if not (spring or cloth):
                continue
            if result["coverage"][name] < 8:
                item["status"] = "limited"
                continue
            # Do not tune one region to compensate for a broken root or leg IK.
            if (result["metrics"]["move_feet_mm"] or 0.0) > 0.003 * height * scale or (
                result["metrics"]["move_eyes_mm"] or 0.0
            ) > 0.0015 * height * scale:
                item["status"] = "check_rig"
                continue

            def suggest(setting, label, target, reason):
                current = round(float(getattr(prefs, setting)), 3)
                target = round(float(target), 3)
                if target == current:
                    return
                result["tuning"].append(
                    dict(region=name, setting=setting, current=current, suggested=target, reason=reason)
                )
                tips.append(f"{reason}，可在副本试调{label} {current:g} → {target:g}，再从首帧复测。")

            if spring and prefs.strength <= 0.001:
                item["status"] = "zero_strength"
                tips.append(title + "弹簧影响为零，如需摆动请先核对影响值。")
                continue
            if peak < height * 0.000015:
                item["status"] = "no_response"
                warnings.append(f"{title}横移响应仅 {mm(peak):g} 毫米")
                tips.append(title + "几乎没有相对运动，请核对模拟缓存起止帧、固定权重与变形绑定。")
                continue
            enough = item["settle_frames"] >= max(6, fps * 0.35)
            unstable = enough and jitter > height * 0.002 and jitter > 1.25 * speed
            ongoing = enough and residual > max(0.45 * peak, 0.020 * height) and speed > height * 0.0025
            if spring and still > height * 0.045:
                item["status"] = "drift"
                reason = f"{title}静置后仍偏移 {mm(still):g} 毫米"
                warnings.append(reason)
                default = prefs.bl_rna.properties
                if prefs.stiffness < default["stiffness"].default - 0.05:
                    suggest("stiffness", "弹性恢复", default["stiffness"].default, reason)
                elif prefs.gravity > default["gravity"].default + 0.01:
                    suggest("gravity", "弹簧重力", default["gravity"].default, reason)
                else:
                    tips.append(reason + "，先检查发根固定点和头部碰撞体。")
            elif unstable or ongoing:
                item["status"] = "jitter" if unstable else "settling"
                reason = (
                    f"{title}停步后仍抖动，帧间变化 {mm(speed):g} 毫米"
                    if unstable
                    else f"{title}停步后仍偏移 {mm(residual):g} 毫米"
                )
                # Long locks can still be swinging normally after a short stop.
                # Only a large residual or repeated reversals warrant an alert.
                if unstable or residual > 0.035 * height:
                    warnings.append(reason)
                if spring and prefs.damping < 49.9:
                    suggest(
                        "damping",
                        "弹簧阻尼",
                        min(50.0, max(prefs.damping + 1.0, prefs.damping * 1.25)),
                        reason,
                    )
                elif cloth:
                    tips.append(reason + "，先检查代理与身体的初始间隙和固定区域。")
            elif spring and peak > height * 0.095:
                item["status"] = "overshoot"
                reason = f"{title}横移响应达到 {mm(peak):g} 毫米"
                warnings.append(reason)
                suggest("strength", "弹簧影响", prefs.strength * 0.8, reason)
            elif (
                name == "skirt"
                and cloth
                and (result["metrics"].get("still_waist_mm") or 0.0) > 0.006 * height * scale
            ):
                item["status"] = "drift"
                tips.append(
                    f"裙腰静置最大偏移 {result['metrics']['still_waist_mm']:g} 毫米，请核对固定组和骨盆跟随。"
                )
            elif not enough:
                item["status"] = "limited"
                tips.append(title + "停步观察时间较短，尚不能判断持续抖动。")


def run(root, progress=None, *, snapshot=None):
    """Play from frame one, translate smoothly and settle. No keys or baking.

    The caller must discard this worker's simulation state after the check.
    Distances use the scene's unit scale. Missing groups are reported as null.
    """
    if not bpy.app.background:
        raise RuntimeError("模拟自检仅可在独立后台进程执行")
    notify = progress or (lambda *_: None)
    scene = bpy.context.scene
    start_time = monotonic()
    notify(0.0, "检查角色与缓存")
    inventory = physics.diagnose(root)
    result = dict(
        status="skipped",
        frames=0,
        metrics={},
        coverage={},
        physics=inventory,
        warnings=list(inventory["warnings"]),
        tips=list(inventory["tips"]),
        tuning=[],
        regions={},
    )

    def finish(message):
        result["summary"] = message
        result["seconds"] = round(monotonic() - start_time, 3)
        notify(1.0, message)
        return result

    if not inventory["can_rebuild"]:
        return finish("跳过自检，" + inventory["blockers"][0])
    if inventory["paused"]:
        return finish("刚体世界处于暂停状态，已保持原状并跳过试播")
    if not (inventory["cloth"] or inventory["springs"] or root.mmd_root.is_built):
        return finish("未启用模拟，跳过自检")
    if root.parent or any(o != root and getattr(o, "mmd_type", None) == "ROOT" for o in scene.objects):
        return finish("模拟自检需要独立的单角色场景")
    arm, meshes, rec = snapshot or scan(root)
    for obj in (root, arm, root.get("mr_rig"), *meshes):
        anim = getattr(obj, "animation_data", None)
        if anim and (anim.action or anim.nla_tracks):
            return finish("检测到原动画，跳过模拟自检")
    first = scene.frame_start
    total = min(60, scene.frame_end - first + 1)
    if total < 31:
        return finish("模拟范围不足 31 帧")
    still = min(31, (total + 2) // 2)
    previous = (scene.frame_current, scene.frame_subframe)
    control, transform = _driver(root)
    original = control.location.copy()
    warnings = result["warnings"]
    try:
        scene.frame_set(first)
        graph = bpy.context.evaluated_depsgraph_get()
        tracks, counts = [], Counter()
        notify(0.06, "定位裙摆、发丝、眼睛与脚部")
        for mesh in meshes:
            base = _world(mesh, graph)
            if base is None:
                warnings.append("修改器改变了顶点数量，已跳过对应网格")
                continue
            if not len(base):
                continue
            if not np.isfinite(base).all():
                result["status"] = "review"
                warnings.append("首帧出现无效坐标")
                return finish("需复核，首帧出现无效坐标")
            regions = _regions(mesh, rec, arm, base)
            counts.update({key: len(ids) for key, ids in regions.items()})
            tracks.append((mesh, base, regions))
        if not tracks:
            return finish("没有可比较的角色网格")
        result["coverage"] = dict(counts)
        z = np.concatenate([base[:, 2] for _, base, _ in tracks])
        height = float(np.ptp(np.percentile(z, [0.3, 99.7])))
        if height <= 1.0e-6:
            return finish("无法确定角色高度")
        shift = 0.07 * height
        step = transform.inverted_safe() @ Vector((shift, 0.0, 0.0))
        scale = 1000.0 * scene.unit_settings.scale_length
        peaks = {}
        response = _Response(still)
        travel = min(11, (total - still) // 2)
        for i in range(1, total):
            moving = i >= still
            if moving:
                t = min(1.0, (i - still + 1) / travel)
                offset = t * t * (3.0 - 2.0 * t)
                control.location = original + step * offset
            else:
                offset = 0.0
            scene.frame_set(first + i)
            result["frames"] = i + 1
            if i % 4 == 0 or i == still:
                notify(0.1 + 0.88 * i / total, ("横移与回稳" if moving else "静置检查") + f" {i + 1}/{total}")
            for mesh, base, regions in tracks:
                points = _world(mesh, graph)
                if points is None or not np.isfinite(points).all():
                    result["status"] = "review"
                    warnings.append(f"第 {first + i} 帧出现无效坐标或拓扑变化")
                    return finish("需复核，" + warnings[-1])
                delta = points - base
                delta[:, 0] -= shift * offset
                lengths = np.linalg.norm(delta, axis=1)
                if lengths.max() > height:
                    warnings.append(f"第 {first + i} 帧存在超过身高的异常位移")
                    result["status"] = "review"
                    return finish("需复核，" + warnings[-1])
                response.sample(mesh, regions, delta, i)
                for key, ids in regions.items():
                    if not len(ids):
                        continue
                    label = ("move_" if moving else "still_") + key
                    peaks[label] = max(peaks.get(label, 0.0), float(lengths[ids].max()))
        result["metrics"] = {
            "height_mm": round(height * scale, 2),
            "translation_mm": round(shift * scale, 2),
            "still_frames": still,
            **{
                key + "_mm": round(peaks[key] * scale, 3) if key in peaks else None
                for phase in ("still_", "move_")
                for name in ("eyes", "feet", "skirt", "waist", "hem", "hair")
                for key in (phase + name,)
            },
        }
        for name, title, quiet, motion in (
            ("eyes", "眼睛", 0.0015, 0.0015),
            ("feet", "脚部", 0.002, 0.003),
            ("waist", "裙腰", 0.006, 0.012),
            ("skirt", "裙摆", 0.015, 0.065),
            ("hair", "头发", 0.15, 0.24),
        ):
            if peaks.get("still_" + name, 0.0) > height * quiet:
                warnings.append(title + "静置偏移过大")
            elif peaks.get("move_" + name, 0.0) > height * motion:
                warnings.append(title + "横移时跟随异常")
        if not counts["eyes"] or not counts["feet"]:
            warnings.append("未完整识别眼睛或脚部，缺失部位未测量")
        response.report(
            result, root.mrmd_settings, height, scale, scene.render.fps / scene.render.fps_base, travel
        )
        result["status"] = "review" if warnings else "ok"
        summary = f"自检 {total} 帧"
        if counts["skirt"]:
            summary += f"，裙摆静置最大偏移 {peaks['still_skirt'] * scale:.2f} 毫米"
        return finish(summary + ("，需复核" + warnings[0] if warnings else "，未发现明显异常"))
    finally:
        control.location = original
        scene.frame_set(previous[0], subframe=previous[1])
