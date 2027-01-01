# SPDX-License-Identifier: GPL-3.0-only
"""Fit a hidden support to the bind pose. Project the draped cloth in armature space."""

import numpy as np

from . import sway_fabric, sway_fold, sway_gravity_skirt, sway_mounts
from .mesh_health import _components, _read
from .sway_gravity_skirt import _unit


def _projector(arm, rest, roots, tips, capsules, weights, stats):
    center = roots.mean(axis=0)
    up = _unit((roots - tips).mean(axis=0))
    span = np.median((roots - tips) @ up)

    def planar(p):
        d = p - center
        return d - np.outer(d @ up, up)

    # Keep the angular profile of an oval or asymmetric underskirt. Each panel
    # can slide over it and outside it, but may not collapse through the support.
    ring = planar(roots)
    base = planar(rest)
    radius = np.linalg.norm(base, axis=1)
    kernel = np.exp(8.0 * (_unit(base) @ _unit(ring).T - 1.0))
    wall = (kernel @ np.linalg.norm(ring, axis=1)) / np.maximum(kernel.sum(axis=1), 1.0e-8)
    minimum = np.minimum(radius, 0.94 * wall)
    segments = []
    for name, r in capsules:
        bone = arm.data.bones[name]
        a, b = np.array(bone.head_local), np.array(bone.tail_local)
        if np.linalg.norm(a - center) > 2.2 * span + np.linalg.norm(b - a) + r:
            continue
        segments.append((a, b - a, 1.0 / max(1.0e-10, np.sum((b - a) ** 2)), r + 0.007 * span))
    stats["support_contacts"] = 0

    def project(stage, points):
        d = planar(points)
        encroachment = np.maximum(0.0, minimum - np.linalg.norm(d, axis=1)) * weights
        points += _unit(d) * encroachment[:, None]
        stats["support_contacts"] += int(np.count_nonzero(encroachment > 1.0e-6 * span))
        for a, axis, inv, r in segments:
            off = points - a
            off -= np.outer(np.clip((off @ axis) * inv, 0.0, 1.0), axis)
            correction = np.maximum(0.0, r - np.linalg.norm(off, axis=1)) * weights
            points += _unit(off) * correction[:, None]

    return project


def _fabric(arm, obj, rest, targets, ids, weights, roots, tips, capsules, stats):
    mesh = obj.data
    edges = _read(mesh.edges, "vertices", 2).astype(int)
    mesh.calc_loop_triangles()
    tri = _read(mesh.loop_triangles, "vertices", 3).astype(int)
    components = _components(len(rest), edges)
    active = weights > 1.0e-6
    for piece in ids:
        active[piece] = False
    selected = np.isin(components, np.unique(components[active]))
    idx = np.flatnonzero(selected)
    if not len(idx):
        return
    remap = np.full(len(rest), -1)
    remap[idx] = np.arange(len(idx))
    edges = remap[edges[selected[edges[:, 0]]]]
    tri = remap[tri[selected[tri[:, 0]]]]
    if len(idx) > 20000 or len(idx) * len(targets) > 140000 or not len(edges) or not len(tri):
        return
    w = np.clip(weights[idx] / 0.65, 0.0, 1.0)
    w[~active[idx]] = 0.0
    body = _projector(arm, rest[idx], roots, tips, capsules, w, stats)
    solved = sway_fabric.relax(rest[idx], targets[:, idx], edges, tri, w, stats, body=body)
    targets[:, idx] = solved
    stats["soft_vertices"] = int((w > 0).sum())
    return True


def prepare(root, arm, frames, gravity, poses, chains, capsules, stats, mode, progress):
    rows = chains["skirt"]
    original = lambda: sway_gravity_skirt.corrective(root, frames, gravity, poses, chains, stats)
    if mode == "BASIC" or not rows:
        return original(), {}
    roots = np.array([arm.data.bones[line[0]].head_local for line in rows])
    tips = np.array([arm.data.bones[line[-1]].tail_local for line in rows])
    r0 = np.median(np.linalg.norm(roots - roots.mean(axis=0), axis=1))
    r1 = np.median(np.linalg.norm(tips - tips.mean(axis=0), axis=1))
    span = np.linalg.norm(np.mean(roots - tips, axis=0))
    if span < 1.0e-6 or (mode == "AUTO" and (r1 < 1.14 * r0 or r1 < 0.74 * span)):
        return original(), {}
    progress(0.814, "拟合虚拟裙撑 · 区分布片和硬饰件")
    plan = sway_fold.plans(root, frames, gravity, poses, chains, stats)
    outer = stats.pop("_outer_mobility", None)
    ids = stats.pop("_skirt_rigid", [])
    if plan is None:
        return original(), {}
    obj, entries = plan
    from .sway_corrective import _eligible

    if not _eligible(obj, arm) or len(entries) * len(obj.data.vertices) > 1600000:
        return original(), {}
    m = np.array(arm.matrix_world.inverted_safe() @ obj.matrix_world)
    vertices = obj.data.shape_keys.reference_key.data if obj.data.shape_keys else obj.data.vertices
    rest = _read(vertices, "co", 3, np.float32) @ m[:3, :3].T + m[:3, 3]
    values = np.array([x[1] for x in entries])
    targets = np.array([rest + delta @ m[:3, :3].T for delta, _ in entries])
    group_ids = {obj.vertex_groups[n].index for line in rows for n in line if n in obj.vertex_groups}
    weights = np.asarray([sum(w.weight for w in v.groups if w.group in group_ids) for v in obj.data.vertices])
    if outer is not None:
        weights = outer
    progress(0.816, "求解裙布边长、撑圈和裙片间碰撞")
    if not values.any():
        stats["soft_vertices"] = int((weights > 1.0e-6).sum() - sum(map(len, ids)))
        stats["skirt_fold_stages"] = 0
    elif not _fabric(arm, obj, rest, targets, ids, weights, roots, tips, capsules, stats):
        return original(), {}
    progress(0.818, "绑定独立硬饰件并核对支点")
    rotations = sway_mounts.bind(root, obj, ids, rest, targets, values, chains)
    for piece in ids:
        targets[:, piece] = rest[piece]
    stats["rigid_plates"] = len(rotations)
    stats["virtual_support"] = True
    stats["skirt_corrected_vertices"] = (
        int(np.any(np.linalg.norm(targets - rest, axis=2) > 1.0e-7, axis=0).sum()) if values.any() else 0
    )
    deltas = (targets - rest) @ np.linalg.inv(m[:3, :3]).T
    return (obj, list(zip(deltas, values))), rotations
