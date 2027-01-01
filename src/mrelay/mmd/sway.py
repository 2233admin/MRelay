# SPDX-License-Identifier: GPL-3.0-only
"""Explicit, reversible Kawaii-style animation pass for MRelay characters."""

import json
import math
import uuid

import bpy
import numpy as np

from . import assistant, clip_review, secondary, sway_action, sway_chains, sway_map, sway_solver
from .backend import Model

TAG = "mr_kawaii"
OPTIONS = {"BOTH": ("hair", "skirt"), "HAIR": ("hair",), "SKIRT": ("skirt",)}
LEVELS = {"GENTLE": 0.62, "NORMAL": 1.0, "STRONG": 1.38}


def _context(root):
    assistant.allow_edit(root)
    if bpy.context.screen and bpy.context.screen.is_animation_playing:
        raise ValueError("请先暂停播放")
    if root.get("mr_late_original"):
        raise ValueError("请切换到绑定副本")
    rig = Model(root).armature()
    ad = rig.animation_data
    if ad and (ad.use_tweak_mode or not ad.use_nla or any(t.is_solo for t in ad.nla_tracks)):
        raise ValueError("请退出 NLA 轨道编辑或独奏并启用 NLA 后再试")
    if rig.data.users != 1:
        raise ValueError("请先为角色建立独立骨架副本")
    return rig


def _guard(root):
    model = Model(root)
    if getattr(root.mmd_root, "is_built", False):
        raise ValueError("保留已构建的 MMD 刚体，请在未构建物理的副本中使用")
    if any(
        m.show_viewport and m.type in {"CLOTH", "MESH_DEFORM", "SURFACE_DEFORM", "SOFT_BODY"}
        for obj in model.meshes()
        for m in obj.modifiers
    ):
        raise ValueError("网格已有模拟或代理，保留原设置")
    if any(
        o.get("mr_owner") == root and ("mr_proxy" in o or "mr_chain" in o) for o in bpy.context.scene.objects
    ):
        raise ValueError("角色已有布料或动力链，不能叠加")


def _review(root, frames):
    r = clip_review.inspect(root, frames, short_clip=True)
    return dict(
        _frames=r["by_frame"],
        counts=r["counts"],
        sampled=len(r["frames"]),
        warnings=r["warnings"][:5],
        skipped=r["skipped"][:3],
        neck=bool(r.get("neck_checked")),
        summary=r["summary"],
        needs_review=r["needs_review"],
    )


def _excess(report, baseline):
    # Comparing only global peaks can conceal a new defect in a different pose.
    before = baseline["_frames"]
    current = report["_frames"]
    if (
        not before
        or current.keys() != before.keys()
        or (baseline["neck"] and not report["neck"])
        or set(report["skipped"]) - set(baseline["skipped"])
    ):
        return None
    return {
        int(t): {k: n - before[t].get(k, 0) for k, n in row.items() if n > before[t].get(k, 0)}
        for t, row in current.items()
    }


def _risk(report, baseline):
    excess = _excess(report, baseline)
    if excess is None:
        return 1000000
    return sum(max((row.get(k, 0) for row in excess.values()), default=0) for k in report["counts"])


def _profile(trials, frames, fps):
    # Use the strongest tested response that passed each pose. Smooth the
    # reductions into adjacent frames without exceeding any sampled ceiling.
    frame_axis = np.arange(frames[0], frames[-1] + 1)
    gain = trials[0][1].copy()
    ticks = sorted(trials[0][0])
    spacing = max(np.diff(ticks), default=1)
    radius = max(3, round(fps * 0.16), spacing * 2)
    for t in ticks:
        i = t - frames[0]
        target = min(trials, key=lambda pair: (sum(pair[0][t].values()), -pair[1][i]))[1][i]
        if target >= gain[i]:
            continue
        u = np.clip(np.abs(frame_axis - t) / radius, 0.0, 1.0)
        gain = np.minimum(gain, target + (1.0 - target) * u * u * (3.0 - 2.0 * u))
    return gain


def _influence(strip, factor, frame, inversion=None):
    # Blender creates an influence FCurve with a zero key upon enabling this flag.
    strip.use_animated_influence = True
    strip.influence = factor
    strip.keyframe_insert(data_path="influence", frame=frame)
    for curve in strip.fcurves:
        if curve.data_path != "influence":
            continue
        if inversion is not None:
            values = factor + (1.0 - factor) * inversion
            coords = np.column_stack((np.arange(frame, frame + len(values)), values))
            curve.keyframe_points.clear()
            curve.keyframe_points.add(len(values))
            curve.keyframe_points.foreach_set("co", coords.astype("f").ravel())
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"
            curve.update()
            continue
        for point in curve.keyframe_points:
            point.co.y = factor
            point.interpolation = "CONSTANT"
        curve.update()


def _legacy(root, kinds, restore=None):
    if "mr_secondary_bake" not in root and not restore:
        return {}
    obj, _ = secondary._validate(root)
    data = json.loads(root["mr_secondary_bake"])
    keys = obj.data.shape_keys
    names = data.get("keys", [])
    if (
        not keys
        or not names
        or not set(names) <= set(secondary._NAMES)
        or not all(keys.key_blocks.get(n) for n in names)
        or not set(restore or {}) <= set(names)
    ):
        raise ValueError("旧版回摆键不完整，请核对")
    mask = set(secondary._NAMES[:2] if "hair" in kinds else ()) | set(
        secondary._NAMES[2:] if "skirt" in kinds else ()
    )
    saved = {n: keys.key_blocks[n].mute for n in names if n in mask}
    for n in saved if restore is None else restore:
        keys.key_blocks[n].mute = True if restore is None else restore[n]
    data["enabled"] = any(not keys.key_blocks[n].mute for n in names)
    root["mr_secondary_bake"] = json.dumps(data, ensure_ascii=False)
    return saved


def _evaluate(root, track, frames, baseline, progress, inversion=None, plates=False):
    """Recheck local gain dips before accepting them in place of global damping."""
    strip = track.strips[0]
    candidates = []
    choices = [(1.0, None)] + [(v, inversion) for v in (0.68, 0.4, 0.22, 0.12)]
    if plates:
        choices = choices[2:]
    if inversion is not None and np.any(inversion):
        choices.extend((v, None) for v in (0.68, 0.4, 0.22, 0.12))
    for i, (factor, mix) in enumerate(choices):
        if i or plates:
            progress(0.89 + 0.043 * i / len(choices), "复测较小的回摆幅度")
            _influence(strip, factor, frames[0], mix)
        bpy.context.view_layer.update()
        check = _review(root, frames)
        excess = _excess(check, baseline)
        if excess is None:
            continue
        gain = np.full(len(frames), factor) if mix is None else factor + (1.0 - factor) * mix
        score = (_risk(check, baseline), sum(sum(row.values()) for row in excess.values()))
        candidates.append((score, i, check, excess, gain))
        if score[0] == 0:
            break
    if not candidates:
        raise ValueError("复测范围不完整，已回退回摆")
    score, best, report, errors, gain = min(candidates, key=lambda c: c[0])
    first = candidates[0]
    corrected = False
    if len(candidates) > 1 and len(errors) >= 4:
        scene = bpy.context.scene
        proposed = _profile(
            [(c[3], c[4]) for c in candidates], frames, scene.render.fps / scene.render.fps_base
        )
        if np.mean(proposed) > np.mean(gain) + 0.01:
            progress(0.935, "按问题帧局部减弱回摆并复测")
            _influence(strip, 0.0, frames[0], proposed)
            bpy.context.view_layer.update()
            trial = _review(root, frames)
            extra = _excess(trial, baseline)
            # Never exchange an existing defect for a different one.
            if extra is not None and all(
                n <= errors[t].get(k, 0) for t, row in extra.items() for k, n in row.items()
            ):
                report, errors, gain = trial, extra, proposed
                corrected = True
            else:
                i = -1
    # A few stubborn poses can use their original animation. Never zero a
    # rigid mount: its location curves are solved after this pass.
    trouble = [t for t, row in errors.items() if row]
    restored = []
    if not plates and 0 < len(trouble) <= len(errors) // 4:
        radius = max(3, round(bpy.context.scene.render.fps / bpy.context.scene.render.fps_base * 0.16))
        distance = np.min(np.abs(np.asarray(frames)[:, None] - trouble), axis=1)
        u = np.minimum(distance / radius, 1.0)
        limited = gain * (u * u * (3.0 - 2.0 * u))
        if limited.mean() >= 0.55 * gain.mean():
            progress(0.939, "局部保留原动作并复核过渡")
            _influence(strip, 0.0, frames[0], limited)
            bpy.context.view_layer.update()
            trial = _review(root, frames)
            extra = _excess(trial, baseline)
            if extra is not None and not any(extra.values()):
                report, errors, gain = trial, extra, limited
                restored = trouble
                corrected = True
            elif corrected:
                _influence(strip, 0.0, frames[0], gain)
                bpy.context.view_layer.update()
            else:
                i = -1
    if not corrected and best != i:
        _influence(strip, choices[best][0], frames[0], choices[best][1])
        bpy.context.view_layer.update()
    if _risk(report, baseline) > max(20, sum(baseline["counts"].values()) * 0.6):
        raise ValueError("回摆后变形明显恶化，已回退。可改选单独发束或裙摆")
    info = dict(
        local=corrected,
        restored_frames=restored,
        initial_frames=sum(bool(x) for x in first[3].values()),
        remaining_frames=sum(bool(x) for x in errors.values()),
        mean_gain=round(float(gain.mean()), 4),
        tested=len(candidates),
    )
    return float(gain.min()), float(gain.max()), report, info


def _restore_frame(scene, time):
    scene.frame_set(time[0], subframe=time[1])
    bpy.context.view_layer.update()


def bake(root, progress, part="BOTH", level="NORMAL", support="AUTO"):
    from . import sway_corrective, sway_hand, sway_support

    if part not in OPTIONS or level not in LEVELS or support not in ("AUTO", "BASIC", "HOOP"):
        raise ValueError("不支持的回摆范围、力度或裙撑模式")
    if TAG in root or "mr_sway_chains" in root:
        raise ValueError("已有 Kawaii 数据，请先在动画页核对")
    arm = _context(root)
    _guard(root)
    scene = bpy.context.scene
    start, end = (
        (scene.frame_preview_start, scene.frame_preview_end)
        if scene.use_preview_range
        else (scene.frame_start, scene.frame_end)
    )
    frames = range(start, end + 1)
    if not 4 <= len(frames) <= 720:
        raise ValueError("请将预览范围设为 4–720 帧")
    fps = scene.render.fps / scene.render.fps_base
    time = scene.frame_current, scene.frame_subframe
    automatic = bool(root.get("mr_autobind"))
    generated = False
    muted = {}
    kinds = OPTIONS[part]
    track = None
    hand = hem = None
    had_anim = arm.animation_data is not None
    uid = uuid.uuid4().hex
    try:
        progress(0.02, "核对已有骨链与物理设置")
        muted = _legacy(root, kinds)
        baseline = _review(root, frames)
        if not baseline["sampled"]:
            raise ValueError("无法对照原网格 · " + next(iter(baseline["skipped"]), baseline["summary"]))
        progress(0.06, "按身体部位拟合碰撞胶囊")
        capsules = sway_map.colliders(root)
        if not capsules:
            raise ValueError("未能拟合身体碰撞体，请检查骨架")
        if automatic:
            progress(0.08, "建立独立骨链与过渡权重")
            chains = sway_chains.build(root, kinds)
            generated = True
        else:
            chains = sway_map.detect(root, kinds)
        counts = {kind: len(chains.get(kind, [])) for kind in ("hair", "skirt")}
        if not any(counts.values()):
            raise ValueError("没有可用骨链，已有动作、IK 或物理已保留")
        ring = sway_map.is_ring(arm, chains["skirt"]) if counts["skirt"] else False
        environment = {}
        rest, poses, colliders, saved = sway_action.sample(
            arm,
            chains,
            capsules,
            frames,
            progress,
            environment=environment,
            meshes=list(Model(root).meshes()),
        )
        stats = {}
        if generated and counts["hair"] and sway_chains.drape(root, chains, poses, environment):
            stats["hair_drape"] = True
        inversion = environment.pop("inversion", None)
        solver = lambda u, label: progress(0.28 + 0.41 * u, label)
        positions = sway_solver.simulate(
            chains,
            rest,
            poses,
            colliders,
            fps,
            solver,
            strength=LEVELS[level],
            closed=ring,
            stats=stats,
            **environment,
        )
        rotations, peaks = sway_action.rotations(arm, chains, positions, saved, progress)
        plan = None
        mounts = {}
        if generated and counts["skirt"] and "gravity" in environment:
            plan, mounts = sway_support.prepare(
                root, arm, frames, environment["gravity"], poses, chains, capsules, stats, support, progress
            )
            rotations.update(mounts)
        progress(0.82, "写入独立 NLA 回摆轨道")
        original = sway_action.snapshot(arm, rotations, mounts)
        track = sway_action.attach(arm, frames, rotations, uid)
        if generated:
            hand = sway_hand.repair(root, frames, lambda u, l: progress(0.825 + 0.044 * u, l))
            if counts["skirt"] and "gravity" in environment:
                progress(0.87, "核对倒立时的裙片形变")
                hem = sway_corrective.add_skirt(root, frames, plan)
        progress(0.88, "回读实际动作，比较拉伸与接触")
        factor, peak, check, correction = _evaluate(
            root, track, frames, baseline, progress, inversion, stats.get("rigid_plates")
        )
        if stats.get("rigid_plates"):
            from . import sway_clearance

            sway_clearance.solve(root, arm, track, frames, inversion, stats, progress)
            check = _review(root, frames)
        if _risk(check, baseline) > max(20, sum(baseline["counts"].values()) * 0.6):
            raise ValueError("最终网格复测失败或变形明显恶化，已回退")
        errors = _excess(check, baseline)
        remaining = sorted(t for t, row in errors.items() if row)
        correction["remaining_frames"] = len(remaining)
        correction["review_frames"] = remaining[:8]
        stats["correction"] = correction
        notes = []
        if correction["local"]:
            notes.append(f"局部回摆复测 · 新增异常 {correction['initial_frames']} → {len(remaining)} 帧")
        if correction["restored_frames"]:
            notes.append("保留原动作的帧 " + "、".join(map(str, correction["restored_frames"])))
        if stats.get("hair_gravity", {}).get("chains"):
            notes.append("发束已按场景重力调整")
        if stats.get("virtual_support"):
            notes.append(f"虚拟裙撑 · 布料 {stats['soft_vertices']} 点 · 硬饰 {stats['rigid_plates']} 件")
            if stats.get("outer_vertices"):
                notes.append(
                    f"外裙补识别 {stats['outer_vertices']} 点 · 裙边挂点 {stats.get('hem_anchors', 0)} 个"
                )
        elif hem and hem.get("applied"):
            notes.append("裙摆已添加倒立褶皱修正")
        if support == "HOOP" and counts["skirt"] and not stats.get("virtual_support"):
            notes.append("未应用虚拟裙撑 · 请核对自动绑定、重力与倾斜范围")
        if stats.get("clearance_skipped"):
            notes.append("网格或帧数过多，未逐帧复核硬饰件")
        if stats.get("plate_clearance", {}).get("unresolved"):
            notes.append("硬饰件仍有接触，请核对")
        if any(stats.get("fabric", {}).get("contacts_after", ())):
            notes.append("软布层间仍有局部交叠")
        if hand and hand.get("applied"):
            stats["hand_corrected_frames"] = len(hand["frames"])
            notes.append(f"掌指压缩已修正 · {len(hand['frames'])} 帧")
        for kind, label in [("hair", "发束"), ("skirt", "裙摆")]:
            if kind in kinds and not counts[kind]:
                notes.append(label + "无可用骨链，已跳过")
        if factor < 1 and not correction["local"]:
            notes.append("已自动降低轨道影响并复测")
        if remaining:
            notes.append("请复核新增异常帧 " + "、".join(map(str, remaining[:5])))
        if check["skipped"]:
            notes.append("抽检不完整 · " + check["skipped"][0])
        for item in (baseline, check):
            item.pop("_frames", None)
        status = "补建" if generated else "复用"
        summary = f"{status}发链 {counts['hair']} · 裙链 {counts['skirt']} · 身体胶囊 {stats['colliders']} · {start}–{end} 帧"
        data = dict(
            name=root.name,
            uid=uid,
            summary=summary,
            part=part,
            level=level,
            enabled=True,
            legacy=muted,
            generated=generated,
            counts=counts,
            bones=len(rotations),
            closed=ring,
            original=original,
            stamp=sway_action.fingerprint(track),
            had_anim=had_anim,
            hand_fix=hand,
            hem_fix=hem,
            influence_max=peak,
            peak_angle=round(math.degrees(max(peaks)), 2),
            start=start,
            end=end,
            metrics=stats,
            influence=factor,
            baseline=baseline,
            check=check,
            notes=notes,
            support=support,
            scope=(
                "虚拟裙撑、分阶段布片约束与自碰撞，播放时插值。"
                if stats.get("virtual_support")
                else "骨链碰撞与动作抽样，未求解网格布料自碰撞。"
            ),
        )
        root[TAG] = json.dumps(data, ensure_ascii=False)
        root["mr_clip_check"] = json.dumps(check, ensure_ascii=False)
        progress(1.0, summary)
        return {
            k: v
            for k, v in data.items()
            if k not in {"stamp", "original", "legacy", "uid", "had_anim", "hand_fix", "hem_fix"}
        }
    except Exception:
        for fix in (hem, hand):
            sway_corrective.restore(root, fix)
        if track is not None:
            sway_action.detach(arm, track, True)
            sway_action.restore_pose(arm, original)
        if (
            not had_anim
            and arm.animation_data
            and not arm.animation_data.nla_tracks
            and not arm.animation_data.action
            and not arm.animation_data.drivers
        ):
            arm.animation_data_clear()
        if generated:
            sway_chains.restore(root)
        if TAG in root:
            del root[TAG]
        if muted:
            _legacy(root, kinds, muted)
        raise
    finally:
        _restore_frame(scene, time)


def control(root, operation):
    from . import sway_corrective

    arm = _context(root)
    info = json.loads(root.get(TAG, "{}"))
    track = sway_action.owned(arm, info)
    if track.lock:
        raise ValueError("轨道已锁定，请先核对")
    sway_action.restore_pose(arm, info["original"], check=True)
    fixes = (info.get("hem_fix"), info.get("hand_fix"))
    for fix in fixes:
        sway_corrective.verify(root, fix)
    if operation == "TOGGLE":
        if info["generated"]:
            from . import sway_mounts

            sway_chains.toggle_drape(root, track.mute)
            sway_mounts.toggle(root, track.mute)
        for fix in fixes:
            sway_corrective.toggle(root, fix, track.mute)
        track.mute = not track.mute
        if track.mute:
            sway_action.restore_pose(arm, info["original"])
        info["enabled"] = not track.mute
        root[TAG] = json.dumps(info, ensure_ascii=False)
        message = "已暂停 Kawaii，当前显示原动作" if track.mute else "已恢复 Kawaii 骨链回摆"
    elif operation == "REMOVE":
        if info["stamp"] != sway_action.fingerprint(track):
            raise ValueError("轨道或关键帧已手调，保留当前动画")
        if info["generated"]:
            # Original weights must still be recoverable before detaching the strip.
            if "mr_sway_chains" not in root:
                raise ValueError("缺少权重快照，保留回摆轨道")
            if not sway_chains.restore(root):
                raise ValueError("生成骨链无法还原")
        for fix in fixes:
            sway_corrective.restore(root, fix)
        sway_action.detach(arm, track, True)
        if not info["generated"]:
            sway_action.restore_pose(arm, info["original"])
        ad = arm.animation_data
        if not info["had_anim"] and ad and not ad.nla_tracks and not ad.action and not ad.drivers:
            arm.animation_data_clear()
        del root[TAG]
        message = "已撤下 Kawaii 轨道"
        if info["legacy"]:
            try:
                _legacy(root, (), info["legacy"])
            except (ValueError, RuntimeError, KeyError):
                message += " · 原回摆键已变化，请手动核对"
    else:
        raise ValueError("未识别的轨道操作")
    if "mr_clip_check" in root:
        del root["mr_clip_check"]
    scene = bpy.context.scene
    _restore_frame(scene, (scene.frame_current, scene.frame_subframe))
    return message
