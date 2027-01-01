# SPDX-License-Identifier: GPL-3.0-only
"""Bake local inertial offsets from final joint motion on a generated skin only."""

import json
import math

import bpy
import numpy as np
from mathutils import Vector

from .backend import Model

_TAG = "mr_secondary_bake"
_NAMES = ("MR · 发束惯性", "MR · 发梢回摆", "MR · 裙摆扭转", "MR · 下摆回弹")


def _spring(signal, fps, hz, damping):
    # Integrate the attachment-relative displacement, including a static hold at both ends.
    dt = 1.0 / fps
    omega = math.tau * hz
    count = max(6, math.ceil(omega * dt * 8))
    h = dt / count
    y = v = 0.0
    out = np.zeros_like(signal, dtype=float)
    speed = 0.0
    for j in range(1, len(signal)):
        now = (signal[j] - signal[j - 1]) / dt
        v -= now - speed
        speed = now
        for _ in range(count):
            v -= h * (omega * omega * y + 2 * damping * omega * v)
            y += h * v
        out[j] = y
    return out


def _smooth(x):
    v = np.clip(x, 0, 1)
    return v * v * (3.0 - 2.0 * v)


def _travel(scene, arm, points, frames, progress):
    """World trajectories projected onto each attachment's instantaneous local axes."""
    dg = bpy.context.evaluated_depsgraph_get()
    previous = (scene.frame_current, scene.frame_subframe)
    locations = []
    try:
        for i, t in enumerate(frames):
            if i % 12 == 0:
                progress(0.1 + 0.65 * i / len(frames), "采样动作 · 第 %d 帧" % t)
            scene.frame_set(t)
            rig = arm.evaluated_get(dg)
            row = []
            for joint, p in points:
                b = rig.pose.bones[joint]
                mat = rig.matrix_world @ b.matrix @ b.bone.matrix_local.inverted_safe()
                row.append((np.array(mat @ p), np.array(mat.to_3x3().inverted_safe()[0])))
            locations.append(row)
    finally:
        scene.frame_set(previous[0], subframe=previous[1])
    a = np.asarray(locations)
    if not np.isfinite(a).all():
        raise ValueError("检测到无效骨架变换，未写入回摆")
    velocity = np.diff(a[:, :, 0], axis=0, prepend=a[:1, :, 0])
    return np.cumsum((velocity * a[:, :, 1]).sum(axis=2), axis=0).T, np.linalg.norm(
        a[-1, :, 0] - a[0, :, 0], axis=1
    )


def _plan(obj, arm):
    from . import autobind, skinning

    _, labels, _ = autobind._classify([obj])
    mat = arm.matrix_world.inverted_safe() @ obj.matrix_world
    co = np.empty((len(labels), 3), dtype="f")
    obj.data.vertices.foreach_get("co", co.ravel())
    xyz = co @ np.array(mat.to_3x3()).T + np.array(mat.translation)
    x, y, z = xyz.T
    h = float(np.ptp(z))
    if h < 1e-5:
        raise ValueError("角色高度无效")
    plans = []
    for kind, joint in [("hair", "頭"), ("skirt", "下半身")]:
        ids = labels == skinning.PARTS.index(kind)
        if ids.sum() < 48 or joint not in arm.pose.bones:
            continue
        pivot = np.array(arm.data.bones[joint].head_local)
        bottom, top = np.percentile(z[ids], [2, 97])
        if kind == "hair":
            top = min(pivot[2], top)
            span = top - bottom
            if span < h * 0.145:
                continue
            point = np.median(xyz[ids & (z < bottom + span * 0.28)], axis=0)
            if not np.isfinite(point).all():
                continue
            vec = np.zeros_like(xyz)
            vec[:, 0] = 1.0
            limit = min(h * 0.088, span * 0.205)
            params = (1.2, 0.36, 1.02, 0.38)
        else:
            span = top - bottom
            if span < h * 0.055:
                continue
            dx = x - pivot[0]
            dy = y - pivot[1]
            radius = float(np.percentile(np.hypot(dx[ids], dy[ids]), 92))
            if not h * 0.045 < radius < h * 0.41:
                continue
            point = pivot + np.array([0, -radius, 0])
            vec = np.column_stack((-dy / radius, dx / radius, np.zeros_like(x)))
            limit = min(h * 0.048, span * 0.19, radius * 0.24)
            params = (1.85, 0.39, 1.4, 0.38)
        depth = ids * _smooth((top - z) / span)
        # Zero the offsets along boundaries to other parts and coincident UV splits.
        edges = np.empty((len(obj.data.edges), 2), dtype=np.int32)
        obj.data.edges.foreach_get("vertices", edges.ravel())
        join = edges[ids[edges[:, 0]] != ids[edges[:, 1]]]
        depth[join.ravel()] = 0
        _, pairs = np.unique(np.round(xyz / h, 5), axis=0, return_inverse=True)
        pairs = pairs.ravel()
        lower = np.ones(len(x))
        np.minimum.at(lower, pairs, depth)
        depth = lower[pairs]
        if np.sum(depth > 0.4) < 20:
            continue
        local = vec @ np.array(mat.to_3x3().inverted_safe()).T
        plans.append((kind, joint, Vector(point), depth, local, limit, params))
    if not plans:
        raise ValueError("未识别到可独立摆动的长发或裙摆")
    return co, plans


def _channels(scene, arm, plans, frames, progress):
    fps = scene.render.fps / scene.render.fps_base
    if not 8 <= fps <= 240:
        raise ValueError("请使用 8 至 240 fps 的动画")
    tracks, drift = _travel(scene, arm, [(p[1], p[2]) for p in plans], frames, progress)
    for track, distance, (kind, _, _, depth, local, limit, params) in zip(tracks, drift, plans):
        # The end mass follows the displaced mid-section, not the rest position.
        mid = _spring(track, fps, *params[:2])
        tip = _spring(track + mid, fps, *params[2:])
        for i, (weights, travel) in enumerate(((depth, mid), (depth**2, tip))):
            portion = limit * (0.58 if i == 0 else 0.42)
            values = np.tanh(travel / portion)
            # Close a return-to-rest cycle only during its terminal hold.
            hold = min(len(track) // 4, max(2, round(0.45 * fps)))
            if distance < 1e-4 and np.ptp(track[-hold:]) < limit * 0.01:
                values[-hold:] *= _smooth(np.linspace(1.0, 0.0, hold))
            if np.max(abs(values)) < 0.006:
                continue
            yield _NAMES[(0 if kind == "hair" else 2) + i], local * (weights * portion)[:, None], values


def _validate(root):
    from .assistant import allow_edit

    allow_edit(root)
    if "mr_kawaii" in root:
        raise ValueError("请在动画页撤下 Kawaii 轨道后再使用旧版回摆")
    model = Model(root)
    meshes = list(model.meshes())
    if not root.get("mr_autobind") or root.get("mr_late_original") or len(meshes) != 1:
        raise ValueError("请选中单网格自动绑定副本，保留原始模型和已有物理")
    obj = meshes[0]
    if (
        len(obj.data.vertices) > 200000
        or obj.data.users != 1
        or any(
            m.type in {"CLOTH", "SOFT_BODY", "MESH_DEFORM", "SURFACE_DEFORM", "NODES"} for m in obj.modifiers
        )
    ):
        raise ValueError("共享网格、已有模拟或高密度模型请单独复核")
    return obj, model.armature()


def toggle(root):
    obj, _ = _validate(root)
    data = json.loads(root.get(_TAG, "{}"))
    keys = obj.data.shape_keys
    blocks = [keys.key_blocks.get(k) for k in data.get("keys", []) if k in _NAMES] if keys else []
    if not blocks or not all(blocks) or len(blocks) != len(data["keys"]):
        raise ValueError("找不到完整回摆数据，未切换")
    mute = not all(k.mute for k in blocks)
    for k in blocks:
        k.mute = mute
    obj.data.update()
    data["enabled"] = not mute
    root[_TAG] = json.dumps(data, ensure_ascii=False)
    return "回摆已暂停" if mute else "回摆已启用"


def bake(root, progress):
    obj, arm = _validate(root)
    scene = bpy.context.scene
    if bpy.context.screen and bpy.context.screen.is_animation_playing:
        raise ValueError("请先暂停播放")
    start, end = (
        (scene.frame_preview_start, scene.frame_preview_end)
        if scene.use_preview_range
        else (scene.frame_start, scene.frame_end)
    )
    if not 4 <= end - start + 1 <= 720:
        raise ValueError("请把预览范围设置在 4 到 720 帧之间")
    keys = obj.data.shape_keys
    ad = keys.animation_data if keys else None
    if keys and (
        not keys.use_relative
        or keys.library
        or not keys.is_editable
        or (ad and (ad.nla_tracks or (ad.action and (ad.action.library or ad.action.users > 1))))
    ):
        raise ValueError("保留绝对形态键、共享动作或已有 NLA，请在独立副本上操作")
    if _TAG in root or (keys and any(k in keys.key_blocks for k in _NAMES)):
        raise ValueError("已保留原回摆，请在动画页切换查看")
    progress(0.03, "识别发束与裙摆")
    co, plans = _plan(obj, arm)
    frames = range(start, end + 1)
    channels = list(_channels(scene, arm, plans, frames, progress))
    if not channels:
        raise ValueError("未检测到足够的转身或位移，请先准备动作")
    active = obj.active_shape_key_index
    added = []
    try:
        if not keys:
            added.append(obj.shape_key_add(name="Basis", from_mix=False))
        for j, (name, delta, values) in enumerate(channels):
            progress(0.76 + 0.22 * j / len(channels), "记录 " + name)
            k = obj.shape_key_add(name=name, from_mix=False)
            added.append(k)
            k.slider_min = -1.0
            k.data.foreach_set("co", np.ascontiguousarray(co + delta, dtype="f").ravel())
            for t, value in zip(frames, values):
                k.value = float(value)
                if not k.keyframe_insert("value", frame=t, group="MRelay · 发束与裙摆"):
                    raise RuntimeError("回摆关键帧写入失败")
        scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
        names = [c[0] for c in channels]
        parts = "、".join(p for p, a in [("发束", _NAMES[:2]), ("裙摆", _NAMES[2:])] if set(a) & set(names))
        result = dict(
            name=root.name,
            enabled=True,
            keys=names,
            start=start,
            end=end,
            summary=f"{parts} · 回摆烘焙 {start}–{end} 帧。未计算布料碰撞。",
        )
        root[_TAG] = json.dumps(result, ensure_ascii=False)
    except Exception:
        for k in reversed(added):
            obj.shape_key_remove(k)
        raise
    finally:
        obj.active_shape_key_index = active
    progress(1.0, "已记录弹簧回摆")
    return result
