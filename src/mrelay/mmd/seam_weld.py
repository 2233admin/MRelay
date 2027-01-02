# SPDX-License-Identifier: GPL-3.0-only
"""Reversible, masked weld of pre-screened seam twins in the rest mesh."""

import json
from operator import index
from zlib import crc32

import bpy
import numpy as np

from .mesh_health import _read

_TAG = "mr_seam_weld"
_MASK = "MR • 接缝保护 · 勿删"
_NAME = "MR • 连接接缝"


def _record(obj):
    try:
        rec = json.loads(obj.get(_TAG, "{}"))
        if (
            isinstance(rec, dict)
            and rec.get("version") == 1
            and isinstance(rec.get("uid"), int)
            and str(rec.get("mask", "")).startswith(_MASK)
        ):
            return rec
    except (TypeError, ValueError):
        pass
    return None


def active(obj):
    # Keep the recovery button available even if a user manually removed
    # the mask, renamed the modifier, or disabled the viewport preview.
    return bool(obj and obj.type == "MESH" and _record(obj))


def _reason(obj):
    if not obj or obj.type != "MESH" or obj.mode != "OBJECT" or obj.data.is_editmode:
        return "请在物体模式选择一个网格"
    if (
        obj.library
        or obj.override_library
        or not obj.is_editable
        or obj.data.library
        or not obj.data.is_editable
        or obj.data.users - int(obj.data.use_fake_user) != 1
        or len(obj.users_scene) > 1
    ):
        return "仅支持独立、可编辑的本地网格"
    if active(obj):
        return ""
    if _TAG in obj:
        return "已有接缝记录无法识别，请先检查修改器"
    if (
        obj.rigid_body
        or obj.parent_type == "BONE"
        or any(k in obj for k in ("mr_proxy", "mr_chain", "mr_collision"))
    ):
        return "不能更改物理辅助网格或骨骼挂件的拓扑"
    keys = obj.data.shape_keys
    if any(g.name.lower().startswith(("mmd_sdef", "mr • qdef")) for g in obj.vertex_groups) or (
        keys and any(k.name.lower().startswith("mmd_sdef") for k in keys.key_blocks)
    ):
        return "保留 SDEF 或 QDEF 特殊变形"
    if keys and (not keys.use_relative or any(k.vertex_group for k in keys.key_blocks)):
        return "绝对形态键或独立形态键遮罩无法保证接缝持续连接"
    # A bound surface modifier can keep is_bound=True and silently stop
    # deforming when its input vertex count changes. Do not reorder such stacks.
    if len(obj.modifiers) > 1 or any(
        m.type != "ARMATURE"
        or not m.object
        or m.vertex_group
        or not m.use_vertex_groups
        or m.use_bone_envelopes
        for m in obj.modifiers
    ):
        return "已存在物理、其他修改器或特殊蒙皮，保留当前拓扑"
    for other in bpy.data.objects:
        for mod in other.modifiers:
            if (mod.type == "SURFACE_DEFORM" and mod.target == obj) or (
                mod.type == "MESH_DEFORM" and mod.object == obj
            ):
                return "该网格正在作为其他网格的变形目标"
    return ""


def allowed(obj):
    return not _reason(obj)


def _plan(data, pairs):
    try:
        pairs = [(index(i), index(j)) for i, j in pairs]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("接缝配对无效") from exc
    n = len(data.vertices)
    if not pairs or any(i == j or min(i, j) < 0 or max(i, j) >= n for i, j in pairs):
        raise ValueError("没有可安全连接的接缝配对")
    selected = np.asarray(pairs, dtype=np.int32)
    ids = np.unique(selected)
    if len(ids) != 2 * len(pairs):
        raise ValueError("存在重复或多重配对，已跳过")
    coords = _read(data.vertices, "co", 3, np.float32).astype(np.float64)
    span = float(np.linalg.norm(np.ptp(coords, axis=0)))
    if not np.isfinite(span) or span < 1.0e-6:
        raise ValueError("网格坐标或尺寸异常")
    a, b = selected.T
    radius = span * 1.0e-6
    if np.any(np.linalg.norm(coords[a] - coords[b], axis=1) > radius):
        raise ValueError("候选顶点已经分离，请重新检查")
    # Predict the exact edge reduction. Every selected twin must participate
    # in an actual two-sided boundary join, not just a point contact.
    remap = np.arange(n, dtype=np.int32)
    remap[b] = a
    edges = _read(data.edges, "vertices", 2)
    mapped = np.sort(remap[edges], axis=1)
    unique, inv, count = np.unique(mapped, axis=0, return_inverse=True, return_counts=True)
    merged = count[inv.ravel()] > 1
    uses = np.bincount(_read(data.loops, "edge_index"), minlength=len(edges))
    if (
        np.any(mapped[:, 0] == mapped[:, 1])
        or (count > 2).any()
        or np.any(uses[merged] != 1)
        or not np.all(np.isin(a, unique[count == 2]))
    ):
        raise ValueError("配对不能形成单一共边，已跳过")
    return ids, remap, len(unique), radius


def _evaluate(obj):
    bpy.context.view_layer.update()
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data


def _verify(obj, before, ids, remap, edge_count):
    src = obj.data
    dst = _evaluate(obj)
    n = len(src.vertices)
    if (
        len(dst.vertices) != n - len(ids) // 2
        or len(dst.edges) != edge_count
        or len(dst.polygons) != len(src.polygons)
        or len(dst.loops) != len(src.loops)
    ):
        raise ValueError("连接后的点、边或面数量不符合预期")
    for prop in ("loop_total", "material_index"):
        if not np.array_equal(_read(src.polygons, prop), _read(dst.polygons, prop)):
            raise ValueError("连接改变了面或材质分配")
    if src.uv_layers.keys() != dst.uv_layers.keys():
        raise ValueError("连接改变了 UV 图层")
    for source, result in zip(src.uv_layers, dst.uv_layers):
        if not np.array_equal(
            _read(source.data, "uv", 2, np.float32), _read(result.data, "uv", 2, np.float32)
        ):
            raise ValueError("连接改变了 UV 接缝")
    # Match every polygon corner in both directions. A correct count alone
    # does not catch a missed seam combined with a second, accidental merge.
    old = _read(src.loops, "vertex_index")
    new = _read(dst.loops, "vertex_index")
    canonical = remap[old]
    forward = np.full(n, -1, dtype=np.int32)
    inverse = np.full(len(dst.vertices), -1, dtype=np.int32)
    forward[canonical] = new
    inverse[new] = canonical
    if not np.array_equal(forward[canonical], new) or not np.array_equal(inverse[new], canonical):
        raise ValueError("连接范围与候选配对不符")
    xyz = _read(dst.vertices, "co", 3, np.float32)
    untouched = forward >= 0
    untouched[ids] = False
    if not np.isfinite(xyz).all() or not np.allclose(
        before[untouched], xyz[forward[untouched]], atol=1.0e-6, rtol=1.0e-6
    ):
        raise ValueError("连接影响了接缝以外的网格")


def _owned_mask(obj, group, rec):
    if not group or not group.lock_weight:
        return False
    hits = []
    for vertex in obj.data.vertices:
        for weight in vertex.groups:
            if weight.group == group.index:
                if weight.weight != 1.0:
                    return False
                hits.append(vertex.index)
    return len(hits) == rec["count"] and crc32(np.asarray(hits, dtype=np.int32)) == rec["signature"]


def _remove(obj, rec):
    mod = next((m for m in obj.modifiers if m.type == "WELD" and m.persistent_uid == rec["uid"]), None)
    group = obj.vertex_groups.get(rec["mask"])
    if not mod and any(m.type == "WELD" and m.vertex_group == rec["mask"] for m in obj.modifiers):
        raise ValueError("接缝修改器标识已改变，已保留现有设置")
    used = any(m != mod and getattr(m, "vertex_group", "") == rec["mask"] for m in obj.modifiers)
    remove_group = not used and _owned_mask(obj, group, rec)
    # Removing the group first would briefly switch WELD to the entire mesh.
    if mod:
        obj.modifiers.remove(mod)
    if remove_group:
        obj.vertex_groups.remove(group)
    del obj[_TAG]
    return "已撤回接缝连接" + ("，保留已更改或被引用的保护组" if group and not remove_group else "")


def toggle(obj, pairs=None):
    """Use pre-screened compatible pairs. Removal never depends on a fresh scan."""
    reason = _reason(obj)
    if reason:
        raise ValueError(reason)
    if bpy.context.active_object != obj:
        raise ValueError("请先选中要连接的网格")
    rec = _record(obj)
    if rec:
        return _remove(obj, rec)
    ids, remap, edge_count, radius = _plan(obj.data, pairs)
    before = _read(_evaluate(obj).vertices, "co", 3, np.float32)
    if len(before) != len(obj.data.vertices):
        raise ValueError("当前变形已改变网格点数")
    current = obj.vertex_groups.active_index
    previous = obj.modifiers.active
    group = mod = None
    try:
        group = obj.vertex_groups.new(name=_MASK)
        group.add(ids.tolist(), 1.0, "REPLACE")
        group.lock_weight = True
        mod = obj.modifiers.new(_NAME, "WELD")
        mod.vertex_group = group.name
        mod.mode = "ALL"
        mod.merge_threshold = radius
        mod.invert_vertex_group = False
        if mod.vertex_group != group.name or mod.vertex_group not in obj.vertex_groups:
            raise ValueError("未能限制接缝保护范围")
        if len(obj.modifiers) > 1:
            obj.modifiers.move(len(obj.modifiers) - 1, 0)
        if obj.modifiers[0] != mod:
            raise ValueError("无法将连接放到骨架变形前")
        _verify(obj, before, ids, remap, edge_count)
        obj[_TAG] = json.dumps(
            dict(version=1, uid=mod.persistent_uid, mask=group.name, count=len(ids), signature=crc32(ids)),
            ensure_ascii=False,
        )
    except Exception:
        if mod:
            obj.modifiers.remove(mod)
        if group:
            obj.vertex_groups.remove(group)
        raise
    finally:
        if 0 <= current < len(obj.vertex_groups):
            obj.vertex_groups.active_index = current
        if previous:
            obj.modifiers.active = previous
    return f"已连接 {len(ids) // 2} 对接缝点，可在此撤回，请勿单独删除保护组"


@bpy.app.handlers.persistent
def guard_mask(scene, depsgraph):
    # A WELD modifier with a deleted vertex group would apply to the whole
    # object. Only disable this add-on's tagged modifier, never a user's one.
    if not depsgraph.id_type_updated("OBJECT") and not depsgraph.id_type_updated("MESH"):
        return
    for update in depsgraph.updates:
        obj = update.id
        if not isinstance(obj, bpy.types.Object) or obj.type != "MESH":
            continue
        obj = obj.original
        if _TAG not in obj or not obj.is_editable or obj.library:
            continue
        rec = _record(obj)
        if not rec:
            continue
        for mod in obj.modifiers:
            if mod.type != "WELD" or mod.persistent_uid != rec["uid"]:
                continue
            if (
                mod.vertex_group == rec["mask"]
                and rec["mask"] in obj.vertex_groups
                and not mod.invert_vertex_group
            ):
                continue
            if mod.show_viewport:
                mod.show_viewport = False
            if mod.show_render:
                mod.show_render = False
