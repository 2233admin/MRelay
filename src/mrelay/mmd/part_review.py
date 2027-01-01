# SPDX-License-Identifier: GPL-3.0-only
"""Local recognition report and fresh, explicitly requested viewport selections."""

import bpy
import numpy as np

from . import autobind, latebind, mesh_health, rig

LABELS = {
    "hair": "头发",
    "sleeve": "袖子",
    "skirt": "裙摆",
    "arm": "手臂",
    "leg": "腿部",
    "head": "头部",
    "torso": "躯干",
    "hip": "骨盆",
    "other": "其他",
}
PREVIEW = ("hair", "sleeve", "skirt")


def describe(parts):
    return "  ·  ".join(f"{LABELS[k]} {parts[k]:,}" for k in PREVIEW if parts.get(k))


def unbound(meshes):
    """Use the same eligibility rules as the reversible bind operator."""
    try:
        if sum(len(o.data.vertices) for o in meshes) > 350000:
            return dict(summary="网格较大，已跳过自动分区预览", parts={}, tips=["按单个角色分批检查。"])
        latebind._validate(bpy.context, meshes)
        parts = autobind.identify(meshes)
        return dict(
            parts=parts,
            summary=describe(parts) or "已定位人形关节，未识别出独立发束或衣片",
            source="static",
            ready=True,
        )
    except ValueError as exc:
        return dict(parts={}, summary=str(exc), warnings=[str(exc)], ready=False)


def mapped(rec):
    reasons = getattr(rec, "uncertain", {})
    index = rec.influenced
    groups = {
        kind: sum(k == kind and (index is None or n in index) for n, k in rec.labels.items())
        for kind in ("hair", "skirt")
    }
    result = dict(
        source="weights",
        bones=groups,
        protected=len(reasons),
        inferred=len(rec.inferred),
        samples=[dict(bone=k, reason=str(v)) for k, v in list(reasons.items())[:6]],
        summary=f"发骨 {groups['hair']}  ·  裙骨 {groups['skirt']}",
    )
    if reasons:
        result["summary"] += f"  ·  暂不分类 {len(reasons)}"
        result["tips"] = ["部分骨骼证据不足，未归入发束或裙摆。请核对衣饰与发束。"]
    surface = sum(len(mask) for mask in getattr(rec, "extra", {}).values())
    if surface:
        result["skirt_surface_vertices"] = surface
        result["summary"] += f"  ·  裙面 {surface:,} 点"
        if not groups["skirt"]:
            result.setdefault("tips", []).append("已从网格识别独立裙面。没有专用裙骨，可试用代理布料。")
    return result


def joint_sections(arm, meshes, body):
    """Use upstream MRelay's section sampler, without applying its bare-body quad targets to clothed characters."""
    try:
        from ..character.standard import around
    except ImportError:
        return {}
    if not meshes or sum(len(m.data.vertices) for m in meshes) > 250000:
        return {}
    from .recognition import _mesh_data

    groups = []
    offset = 0
    for obj in meshes:
        coords, edges = _mesh_data(obj, arm)
        if not np.isfinite(coords).all():
            return {}
        groups.append((coords, edges + offset))
        offset += len(coords)
    if not offset:
        return {}
    coords, edges = (np.concatenate(data) for data in zip(*groups))
    if not len(edges):
        return {}
    result = {}
    for side, prefix in (("L", "左"), ("R", "右")):
        for role, next_role, title in (("upper_arm", "forearm", "肘"), ("thigh", "shin", "膝")):
            start = body.get(role + "." + side)
            end = body.get(next_role + "." + side)
            if not start or not end:
                continue
            a, b = start.head_local, end.head_local
            if (b - a).length < 1e-6:
                continue
            count, rows = around(coords, edges, a, b, 1.0, 0.45)
            if np.isfinite(rows):
                result[prefix + title] = dict(edges=int(count), density=round(float(rows), 2))
    return result


def selection(owner):
    selected = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if owner not in selected:
        raise ValueError("请选中需要检查的同一角色网格")
    return selected


def show_region(owner, is_mmd, kind):
    """Resolve current geometry again, never trusts stale report indices."""
    if kind not in PREVIEW or bpy.context.mode != "OBJECT":
        raise ValueError("请返回物体模式")
    if is_mmd:
        from . import assistant

        arm, meshes, rec = assistant.scan(owner)
        if owner.get("mr_autobind"):
            indices = autobind.part_indices(meshes, kind)
        else:
            if kind == "sleeve":
                raise ValueError("当前绑定未提供独立袖子区域")
            indices = {obj: [i for i, w in rec.mask(obj, kind).items() if w >= 0.12] for obj in meshes}
        targets = [o for o, ids in indices.items() if ids]
    elif owner.type == "MESH":
        targets = selection(owner)
        latebind._validate(bpy.context, targets)
        indices = autobind.part_indices(targets, kind)
    else:
        raise ValueError("请选择待绑定网格或 MRelay 角色")
    return _select(owner, targets, indices, LABELS[kind])


def show_parts(root, report, state):
    from . import rigid_parts

    indices = rigid_parts.indices(root, report, state)
    return _select(root, list(indices), indices, "硬质部件")


def _select(owner, targets, indices, label):
    if not any(indices.values()):
        raise ValueError("没有可定位的" + label + "区域")
    if any(
        o.library
        or o.override_library
        or o.hide_select
        or not o.is_editable
        or not o.visible_get()
        or not o.data.is_editable
        or o.data.users != 1
        for o in targets
    ):
        raise ValueError("分区包含隐藏、共享或锁定网格，已保留选择")
    # Keep all source meshes selected for the subsequent copy, even those with no highlights.
    rig.activate(owner if owner in targets else targets[0])
    for obj in targets:
        obj.select_set(True)
        data = obj.data
        for seq in (data.edges, data.polygons):
            seq.foreach_set("select", np.zeros(len(seq), dtype=np.bool_))
        mask = np.zeros(len(data.vertices), dtype=np.bool_)
        mask[indices.get(obj, [])] = True
        data.vertices.foreach_set("select", mask)
    bpy.context.tool_settings.mesh_select_mode = (True, False, False)
    bpy.ops.object.mode_set(mode="EDIT")
    return sum(len(v) for v in indices.values())


def locate_pose(owner, meshes, is_mmd, report, section="quality", index=0):
    """Highlight the most affected original faces, including n-gons triangulated by Blender."""
    from . import assistant, diagnostics

    if is_mmd:
        meshes = list(assistant.backend.Model(owner).meshes())
    rows = report.get("stress", {}).get(section, {}).get("details", [])
    if not 0 <= index < len(rows):
        raise ValueError("没有可定位的试姿结果")
    row = rows[index]
    obj = next((o for o in meshes if o.name == row["mesh"]), None)
    if not obj or not obj.visible_get() or obj.data.users != 1 or obj.library or obj.override_library:
        raise ValueError("试姿目标已变化、共享或不可见，请重新检查")
    ref = next((d for d in report["geometry"]["details"] if d["name"] == obj.name), {})
    if ref.get("signature") != mesh_health.signature(mesh_health._arrays(obj.data)):
        raise ValueError("检查后网格已变更，请重新检查")
    tri = obj.data.loop_triangles
    ids = row.get("triangles", [])
    if not ids or any(type(i) != int or not 0 <= i < len(tri) for i in ids):
        raise ValueError("试姿面已变化，请重新检查")
    faces = sorted({tri[i].polygon_index for i in ids})
    diagnostics.locate({"geometry": {"details": [dict(name=obj.name, faces_to_check=faces)]}}, True)
    return row["pose"] + " · " + row["region"] + " · 已定位 " + str(len(faces)) + " 个抽样面"
