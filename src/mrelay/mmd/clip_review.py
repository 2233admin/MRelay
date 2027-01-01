# SPDX-License-Identifier: GPL-3.0-only
"""Sample the actual evaluated clip against the undeformed character, in armature space."""

import re
import threading
from itertools import islice

import bpy
import numpy as np

from . import pose_quality, rig, skinning
from .backend import Model
from .mesh_health import _read

_LIMIT = 24
_TEXT = dict(
    gap="接缝分离",
    stretch="边拉长",
    collapse="边压缩",
    skirt_leg="裙腿相交",
    hair_arm="发臂相交",
    neck="衣身与颈部相交",
)
_AREAS = ("其他", "头发", "裙摆", "手臂", "腿部", "手指与手掌", "头颈", "袖子", "躯干")


def _samples(frames):
    if isinstance(frames, range):
        if len(frames) > _LIMIT:
            return sorted(frames[int(i)] for i in np.linspace(0, len(frames) - 1, _LIMIT))
    selected = sorted(set(int(f) for f in islice(frames, 100001)))
    if len(selected) > 100000:
        raise ValueError("请缩短检查帧范围")
    if len(selected) > _LIMIT:
        return [selected[int(i)] for i in np.linspace(0, len(selected) - 1, _LIMIT)]
    return selected


def _parts(root, arm, meshes, points, edges, slices):
    body = rig.map_body(arm)
    parts = np.zeros(len(points), np.uint8)
    if root.get("mr_autobind"):
        bones = [b for b in arm.data.bones if b.use_deform]
        if 0 < len(bones) <= 128:
            heads, tails, origin, scale, side, roles = skinning._frame(bones)
            xyz = (points - origin) / scale
            raw = np.zeros(len(points), np.uint8)
            skinning._fit_islands(
                xyz,
                np.zeros((len(points), len(bones)), np.float32),
                skinning._Surface(xyz, edges),
                heads,
                tails,
                roles,
                side,
                [],
                {},
                raw,
            )
            parts[:] = np.array(
                [
                    {"hair": 1, "skirt": 2, "arm": 3, "leg": 4, "sleeve": 7, "torso": 8}.get(k, 0)
                    for k in skinning.PARTS
                ],
                np.uint8,
            )[raw]
    else:
        from .recognition import Recognition

        rec = Recognition(arm, meshes, [], {"skirt": "PROXY", "hair": "SPRING", "_inspection": True})
        body.update(rec.body)
        for name, ii in (rec.influenced or {}).items():
            kind = rec.kind(name)
            if kind in ("hair", "skirt"):
                parts[ii] = 1 if kind == "hair" else 2
        for o, start, _ in slices:
            if rec.extra.get(o):
                parts[np.array(list(rec.extra[o])) + start] = 2
    mapping = {}
    for role, b in body.items():
        if role.startswith(("upper_arm.", "forearm.")):
            mapping[b.name] = 3
        elif role.startswith(("thigh.", "shin.", "foot.", "toe.")):
            mapping[b.name] = 4
            # Native MMD rigs often transfer leg motion onto a parallel D chain.
            for suffix in ("D", "Ｄ"):
                if b.name + suffix in arm.data.bones:
                    mapping[b.name + suffix] = 4
        elif role.startswith("hand."):
            mapping[b.name] = 5
        elif role in ("spine.004", "spine.006"):
            mapping[b.name] = 6
    deform = {b.name for b in arm.data.bones if b.use_deform}
    for obj, start, end in slices:
        # Import metadata such as mmd_edge_scale can carry 1.0 on every vertex.
        # Only actual skin influences participate in the dominant-bone test.
        groups = {
            g.index: mapping.get(
                g.name,
                4
                if re.search(r"足指|toe", g.name, re.I)
                else 5
                if re.search(r"指|thumb|finger|f_(index|pinky|middle|ring)", g.name, re.I)
                else 0,
            )
            for g in obj.vertex_groups
            if g.name in deform
        }
        for v in obj.data.vertices:
            i = start + v.index
            if parts[i] in (1, 2, 7):
                continue
            top = max((g for g in v.groups if g.group in groups), key=lambda g: g.weight, default=None)
            if top and top.weight > 0.22 and groups.get(top.group):
                parts[i] = groups[top.group]
    return parts


def _seams(points, tri):
    # Only match pairs on originally open edges. Duplicated interior triangles
    # and pre-existing non-manifold seams do not prove an animation crack.
    sides = np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
    sides.sort(axis=1)
    unique, counts = np.unique(sides, axis=0, return_counts=True)
    rim = unique[counts == 1]
    if not len(rim):
        return np.empty((0, 2), np.int32)
    result = []
    for phase in (0.0, 0.5):
        _, keys = np.unique(np.floor(points / 0.00015 + phase).astype(np.int64), axis=0, return_inverse=True)
        keys = keys.ravel()
        pair = np.where((keys[rim[:, 0]] < keys[rim[:, 1]])[:, None], rim, rim[:, ::-1])
        _, index, num = np.unique(keys[pair], axis=0, return_inverse=True, return_counts=True)
        order = np.argsort(index.ravel())
        stop = np.cumsum(num)[num == 2]
        twins = np.stack((pair[order[stop - 2]], pair[order[stop - 1]]), axis=2).reshape(-1, 2)
        result.append(np.sort(twins[twins[:, 0] != twins[:, 1]], axis=1))
    # Adjacent neck/hand strips are sometimes slightly offset even at rest.
    # Require mutual nearest endpoints and another matching rim edge.
    vertices = np.unique(rim)
    if len(vertices) <= 30000:
        from mathutils.kdtree import KDTree

        tree = KDTree(len(vertices))
        for i in vertices:
            tree.insert(points[i], int(i))
        tree.balance()
        opposite = {}
        for i in vertices:
            for _, j, d in tree.find_n(points[i], 2):
                if i != j and d < 0.0006:
                    opposite[int(i)] = j
                    break
        links = set(map(tuple, rim.tolist()))
        adjacent = []
        for i, j in links:
            a, b = opposite.get(i), opposite.get(j)
            if (
                a is not None
                and b is not None
                and a != j
                and b != i
                and opposite.get(a) == i
                and opposite.get(b) == j
                and (min(a, b), max(a, b)) in links
            ):
                adjacent.extend(((min(i, a), max(i, a)), (min(j, b), max(j, b))))
        if adjacent:
            result.append(np.array(adjacent, dtype=np.int32))
    return np.unique(np.vstack(result), axis=0)


def _shape(obj, indices):
    """Annotate affected areas. Do not hide a stretch solely because a key exists."""
    keys = obj.data.shape_keys
    if not keys or not keys.use_relative or not len(indices):
        return ""
    for key in keys.key_blocks[1:]:
        if key.mute or abs(key.value) < 0.001 or not key.relative_key:
            continue
        affected = sum(
            (key.data[i].co - key.relative_key.data[i].co).length > 1e-7 for i in indices[:32].tolist()
        )
        if affected * 2 >= min(32, len(indices)):
            return key.name
    return ""


def _contact(coords, tri, outer, inner):
    if not len(outer) or not len(inner):
        return np.empty(0, np.int32)
    a, b = coords[tri[outer]], coords[tri[inner]]

    def near(x, y):
        return ((x.max(axis=1) >= y.min(axis=(0, 1))) & (x.min(axis=1) <= y.max(axis=(0, 1)))).all(axis=1)

    outer, inner = outer[near(a, b)], inner[near(b, a)]
    if not len(outer) or not len(inner):
        return np.empty(0, np.int32)
    if len(outer) * len(inner) > 30000000:
        return None
    return pose_quality._contacts(coords, tri, outer, inner)


def _neck_sets(arm, points, edges, tri, h):
    """Only compare a detached short throat connected to the jaw against long torso panels."""
    from mathutils.kdtree import KDTree

    from .mesh_health import _components

    mapping = rig.map_body(arm)
    neck = mapping.get("spine.004")
    if not neck:
        return
    xyz = points - np.array(neck.head_local) / h
    band = (np.abs(xyz[:, 0]) < 0.08) & (np.abs(xyz[:, 1]) < 0.09) & (np.abs(xyz[:, 2]) < 0.065)
    if not 20 < band.sum() < 30000:
        return
    components = _components(len(points), edges)
    low = np.full(len(points), np.inf)
    high = -low
    np.minimum.at(low, components, xyz[:, 2])
    np.maximum.at(high, components, xyz[:, 2])
    long = low[components] < -0.12
    outer = np.flatnonzero((band & long)[tri].all(axis=1))
    if not len(outer):
        return
    jaw = np.flatnonzero(band & (high[components] > 0.055) & ~long)
    if not len(jaw):
        return
    tree = KDTree(len(jaw))
    for i in jaw:
        tree.insert(xyz[i], int(i))
    tree.balance()
    possible = np.unique(components[band])
    possible = possible[
        (low[possible] > -0.045) & (low[possible] < 0) & (high[possible] > 0.003) & (high[possible] < 0.05)
    ]
    if len(possible) > 64:
        return
    matches = []
    for index in possible:
        ids = np.flatnonzero(components == index)
        if not 12 <= len(ids) <= 3000 or not band[ids].all():
            continue
        if sum(tree.find(xyz[i])[2] < 0.0004 for i in ids) >= 4:
            matches.append(index)
    if len(matches) != 1:
        return
    inner = np.flatnonzero((components[tri] == matches[0]).all(axis=1))
    if len(inner):
        return outer, inner


def _measure(root, chosen, report, *, vertex_budget=1700000):
    scene = bpy.context.scene
    if not root:
        raise ValueError("请先选择绑定角色")
    model = Model(root)
    arm = model.armature()
    meshes = [o for o in model.meshes() if len(o.data.polygons)]
    if not arm or not meshes:
        raise ValueError("没有可检查的绑定网格")
    cost = sum(len(o.data.vertices) + len(o.data.loops) // 2 for o in meshes)
    if cost > 620000:
        raise ValueError("网格过大，已跳过动作抽检")
    if cost > 310000 and len(chosen) > 8:
        chosen = [chosen[int(i)] for i in np.linspace(0, len(chosen) - 1, 8)]
    if any(o.mode != "OBJECT" or o.name not in bpy.context.view_layer.objects for o in meshes):
        raise ValueError("角色网格不在当前视图层，或正在编辑")
    points, edges, slices = skinning._geometry(arm, meshes)
    h = float(np.ptp(np.percentile(points[:, 2], [0.15, 99.85])))
    if not np.isfinite(points).all() or not h > 1e-7:
        raise ValueError("静止网格坐标异常")
    if len(chosen) * len(points) > vertex_budget:
        chosen = [
            chosen[int(i)] for i in np.linspace(0, len(chosen) - 1, max(2, vertex_budget // len(points)))
        ]
    parts = _parts(root, arm, meshes, points, edges, slices)
    ends = np.array([end for _, _, end in slices])
    triangles, topology = [], []
    for obj, start, end in slices:
        obj.data.calc_loop_triangles()
        triangles.append(_read(obj.data.loop_triangles, "vertices", 3) + start)
        topology.append(_read(obj.data.edges, "vertices", 2))
    tri = np.vstack(triangles)
    points /= h
    twins = _seams(points, tri)
    report["seam_pairs"] = len(twins)

    def lengths(p, indices):
        return np.linalg.norm(p[indices[:, 0]] - p[indices[:, 1]], axis=1)

    ref = lengths(points, edges)
    gaps = lengths(points, twins)
    pairs = {}
    neck = _neck_sets(arm, points, edges, tri, h)
    if neck:
        baseline = _contact(points, tri, *neck)
        if baseline is not None:
            pairs["neck"] = (*neck, baseline)
            report["baseline"]["neck"] = len(baseline)
    report["neck_checked"] = "neck" in pairs
    if not report["neck_checked"]:
        report["tips"].append("没有可靠的独立颈部对照，未测领口穿插。")
    for code, cloth, body in (("skirt_leg", 2, (4,)), ("hair_arm", 1, (3, 5, 7))):
        outer = np.flatnonzero((parts[tri] == cloth).sum(axis=1) >= 2)
        skin = np.isin(parts, body)
        skin[tri[outer]] = False
        inner = np.flatnonzero(skin[tri].all(axis=1))
        if not len(outer) or not len(inner):
            report["skipped"].append(_TEXT[code] + "缺少可靠分区")
            continue
        baseline = _contact(points, tri, outer, inner)
        if baseline is None:
            report["skipped"].append(_TEXT[code] + "区域过密")
            continue
        report["baseline"][code] = len(baseline)
        pairs[code] = (outer, inner, baseline)
    moved = np.empty_like(points)
    for frame in chosen:
        scene.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        inv = arm.evaluated_get(deps).matrix_world.inverted_safe()
        for (obj, start, end), reference in zip(slices, topology):
            ev = obj.evaluated_get(deps)
            data = ev.data
            if (
                len(data.vertices) != end - start
                or len(data.edges) != len(reference)
                or not np.array_equal(_read(data.edges, "vertices", 2), reference)
            ):
                raise ValueError("动画修改器改变了拓扑，无法对照顶点")
            matrix = np.asarray(inv @ ev.matrix_world, dtype=np.float32)
            co = _read(data.vertices, "co", 3, np.float32)
            moved[start:end] = (co @ matrix[:3, :3].T + matrix[:3, 3]) / h
        if not np.isfinite(moved).all():
            raise ValueError("动画在第 %d 帧包含无效顶点" % frame)
        counts = dict.fromkeys(_TEXT, 0)

        def record(code, rows, error=None):
            if not len(rows):
                return
            counts[code] = len(rows)
            regions = parts[rows].max(axis=1)
            # Joint-specific labels take precedence at a region boundary.
            for k in (6, 5):
                regions[(parts[rows] == k).any(axis=1)] = k
            owners = np.searchsorted(ends, rows[:, 0], side="right")
            for key in np.unique(owners * 10 + regions):
                j, label = divmod(int(key), 10)
                mask = (owners == j) & (regions == label)
                obj, start, end = slices[j]
                ii = np.unique(rows[mask])
                local = ii[(ii >= start) & (ii < end)] - start
                area = _TEXT[code] if code in pairs else _AREAS[label]
                shape = _shape(obj, local) if code in ("stretch", "collapse") else ""
                if shape:
                    area += "（形态键 " + shape + "）"
                report["details"].append(
                    dict(
                        frame=frame,
                        code=code,
                        mesh=obj.name,
                        region=area,
                        count=int(mask.sum()),
                        vertices=local[:64].tolist(),
                        shape=shape,
                        peak=round(float(np.max(error[mask])), 6) if error is not None else None,
                    )
                )

        diff = lengths(moved, twins) - gaps
        mask = diff > 0.0012
        record("gap", twins[mask], diff[mask])
        current = lengths(moved, edges)
        delta = current - ref
        ratio = current / np.maximum(ref, 0.00015)
        mask = (delta > 0.0012) & (ratio > 1.65)
        record("stretch", edges[mask], ratio[mask])
        mask = (delta < -0.0012) & (ratio < 0.34)
        record("collapse", edges[mask], 1 - ratio[mask])
        for code, (outer, inner, baseline) in pairs.items():
            now = _contact(moved, tri, outer, inner)
            if now is None:
                report["skipped"].append(f"第 {frame} 帧{_TEXT[code]}区域过密")
            else:
                record(code, tri[np.setdiff1d(now, baseline)])
        report["frames"].append(frame)
        report["by_frame"][str(frame)] = counts
        for k, n in counts.items():
            report["counts"][k] = max(report["counts"][k], n)


def inspect(root, frames, *, short_clip=False):
    """JSON-ready read-only clip report. Counts are peaks, not sums over time."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("请在主线程抽检动作")
    report = dict(
        summary="",
        counts=dict.fromkeys(_TEXT, 0),
        baseline={},
        frames=[],
        by_frame={},
        warnings=[],
        tips=[],
        details=[],
        skipped=[],
        needs_review=False,
    )
    scene = bpy.context.scene
    saved = scene.frame_current, scene.frame_subframe
    try:
        # Cover every frame of a short bake. Keep the public inspection budget
        # unchanged and honour _measure's stricter limits for dense meshes.
        chosen = (
            list(frames)
            if short_clip and isinstance(frames, range) and frames.step == 1 and len(frames) <= 48
            else _samples(frames)
        )
        if not chosen:
            raise ValueError("未指定检查帧")
        if bpy.context.screen and bpy.context.screen.is_animation_playing:
            raise ValueError("请暂停播放后再检查动作")
        budget = 2800000 if short_clip and isinstance(frames, range) and len(frames) <= 48 else 1700000
        _measure(root, chosen, report, vertex_budget=budget)
    except (ValueError, RuntimeError, ReferenceError) as exc:
        report["skipped"].append(str(exc)[:140])
    finally:
        if (scene.frame_current, scene.frame_subframe) != saved:
            scene.frame_set(saved[0], subframe=saved[1])
    report["details"].sort(key=lambda r: -r["count"])
    for k, n in report["counts"].items():
        if n:
            f = next(f for f, row in report["by_frame"].items() if row[k] == n)
            rows = [r for r in report["details"] if r["code"] == k and r["frame"] == int(f)]
            area = rows[0]["region"] if rows else ""
            if area == _TEXT[k]:
                area = ""
            elif len(rows) > 1:
                area += "等部位"
            report["warnings"].append(f"第 {f} 帧{area}{_TEXT[k]} {n}")
    report["details"] = report["details"][:128]
    report["needs_review"] = bool(report["warnings"] or report["skipped"])
    report["summary"] = "抽检 %d 帧" % len(report["frames"])
    if report["warnings"]:
        report["summary"] += " · " + " · ".join(report["warnings"][:3])
        report["tips"].append("按帧核对局部变形。相交统计为较静止网格新增的外层三角面数。")
    elif report["skipped"]:
        report["summary"] += " · 检查不完整"
    else:
        report["summary"] += " · 未发现明显新增异常"
    return report
