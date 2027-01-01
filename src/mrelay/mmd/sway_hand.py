# SPDX-License-Identifier: GPL-3.0-only
"""Reversible finger-base correctives for isolated compression in a generated rig."""

import bpy
import numpy as np
from mathutils.kdtree import KDTree

from . import rig, skinning
from .mesh_health import _read
from .rigid_parts import _targets
from .sway_corrective import _PREFIX, _add, _eligible, _remove, verify
from .sway_corrective import restore as restore
from .sway_corrective import toggle as toggle


def _region(obj, body):
    # Both endpoints must use bones on one hand, allowing residual forearm support.
    side = np.zeros(len(obj.data.vertices), np.uint8)
    for k, suffix in enumerate((".L", ".R"), 1):
        wrist = body.get("hand" + suffix)
        elbow = body.get("forearm" + suffix)
        if not wrist or not elbow:
            continue
        fingers = {b.name for b in wrist.children_recursive if b.use_deform and "指" in b.name}
        if not fingers:
            continue
        names = fingers | {wrist.name, elbow.name}
        allowed = {g.index for g in obj.vertex_groups if g.name in names and not g.lock_weight}
        digits = {g.index for g in obj.vertex_groups if g.name in fingers}
        if not allowed & digits:
            continue
        for v in obj.data.vertices:
            if any(g.group in digits and g.weight > 0.01 for g in v.groups) and all(
                g.group in allowed for g in v.groups
            ):
                side[v.index] = k
    return side


def _lengths(x, e):
    return np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)


def _sample(obj, arm, frames, edges, height, progress, offset, vertices):
    values = np.empty((len(frames), len(edges)), np.float32)
    patch = np.empty((len(frames), len(vertices), 3), np.float32)
    for i, t in enumerate(frames):
        if progress and i % 24 == 0:
            progress(offset + 0.43 * i / len(frames), "复核掌指修正" if offset else "逐帧检查掌指压缩")
        bpy.context.scene.frame_set(t)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        if len(ev.data.vertices) != len(obj.data.vertices):
            raise ValueError("掌指网格拓扑改变")
        matrix = np.asarray(arm.evaluated_get(dg).matrix_world.inverted_safe() @ ev.matrix_world, dtype="f")
        v = _read(ev.data.vertices, "co", 3, np.float32)
        x = (v @ matrix[:3, :3].T + matrix[:3, 3]) / height
        values[i] = _lengths(x, edges)
        patch[i] = x[vertices]
    if not np.isfinite(values).all() or not np.isfinite(patch).all():
        raise ValueError("掌指变形数据异常")
    return values, patch


def _safe_faces(before, after, tri):
    # A good edge length alone does not rule out a locally inverted triangle.
    if not 1 <= len(tri) <= 240:
        return False

    def normals(x):
        a, b, c = (x[:, tri[:, i]] for i in range(3))
        return np.cross(b - a, c - a)

    old, new = normals(before), normals(after)
    a = np.linalg.norm(old, axis=-1)
    b = np.linalg.norm(new, axis=-1)
    return bool(np.all((a > 1.0e-12) & (b > 0.5 * a) & (np.sum(old * new, axis=-1) > 0.5 * a * b)))


def _risks(lengths, rest):
    # Use clip_review's existing armature-space thresholds without exemptions.
    delta = lengths - rest
    ratio = lengths / np.maximum(rest, 0.00015)
    return (delta < -0.0012) & (ratio < 0.34), (delta > 0.0012) & (ratio > 1.65)


def repair(root, frames, progress=None):
    """Correct only isolated, fully validated short edges. Never edit weights or the input action."""
    skip = {"applied": False}
    if (
        not root
        or not root.get("mr_autobind")
        or root.get("mr_late_original")
        or bpy.context.mode != "OBJECT"
    ):
        return skip
    arm, meshes = _targets(root)
    frames = list(frames)
    if (
        not arm
        or not 4 <= len(frames) <= 720
        or frames != list(range(frames[0], frames[-1] + 1))
        or sum(len(o.data.vertices) for o in meshes) * len(frames) > 32000000
    ):
        return skip
    frames = list(map(int, frames))
    body = rig.map_body(arm)
    options = []
    for o in meshes:
        if not _eligible(o, arm):
            continue
        keys = o.data.shape_keys
        if keys and any(k.name.startswith(_PREFIX) for k in keys.key_blocks):
            return skip
        side = _region(o, body)
        if side.any():
            options.append((o, side))
    if len(options) != 1:
        return skip
    obj, side = options[0]
    all_points, _, slices = skinning._geometry(arm, meshes)
    h = float(np.ptp(np.percentile(all_points[:, 2], [0.15, 99.85])))
    if not np.isfinite(h) or h < 1.0e-7:
        return skip
    points = next(all_points[a:b] / h for o, a, b in slices if o == obj)
    edges = _read(obj.data.edges, "vertices", 2)
    edges = edges[(side[edges] > 0).any(axis=1)]
    if not 1 <= len(edges) <= 6000:
        return skip
    obj.data.calc_loop_triangles()
    tri = _read(obj.data.loop_triangles, "vertices", 3)
    tri = tri[(side[tri] > 0).any(axis=1)]
    vertices = np.unique(tri)
    if not len(vertices) or len(vertices) * len(frames) > 2400000:
        return skip
    rest = _lengths(points, edges)
    scene = bpy.context.scene
    time = scene.frame_current, scene.frame_subframe
    active = obj.active_shape_key_index
    keys = obj.data.shape_keys
    record = None
    track = None
    keep = False
    try:
        baseline, original = _sample(obj, arm, frames, edges, h, progress, 0.0, vertices)
        before, long_before = _risks(baseline, rest)
        bad = np.flatnonzero(before.any(axis=0))
        if not len(bad):
            return skip
        trouble = edges[bad]
        if (
            len(bad) > 6
            or len(np.unique(trouble)) != 2 * len(bad)
            or np.any(side[trouble[:, 0]] != side[trouble[:, 1]])
            or np.any(rest[bad] > 0.012)
            or not np.isin(trouble, vertices).all()
        ):
            return skip
        local = np.searchsorted(vertices, tri[np.isin(tri, trouble).any(axis=1)])
        # Reject split seams and vertices already animated by a hand-authored key.
        tree = KDTree(len(all_points))
        for i, co in enumerate(all_points):
            tree.insert(co, i)
        tree.balance()
        plans = []
        for j in bad:
            a, b = map(int, edges[j])
            for i in (a, b):
                if len(tree.find_range(points[i] * h, 0.0006 * h)) != 1:
                    return skip
                if keys and any(
                    (k.data[i].co - keys.reference_key.data[i].co).length > 1.0e-7
                    for k in keys.key_blocks[1:]
                ):
                    return skip
            u = np.clip((0.49 - baseline[:, j] / rest[j]) / 0.15, 0.0, 1.0)
            delta = np.zeros((len(points), 3), dtype="f")
            delta[a] = (obj.data.vertices[a].co - obj.data.vertices[b].co) * 0.17
            delta[b] = -delta[a]
            plans.append((delta, u * u * (3.0 - 2.0 * u)))
        record, track = _add(obj, frames, plans, "hand")
        record.update(
            edges=trouble.tolist(),
            frames=[frames[i] for i in np.flatnonzero(before.any(axis=1))],
            before=int(before.sum()),
            minimum_before=float((baseline[:, bad] / rest[bad]).min()),
        )
        after, corrected = _sample(obj, arm, frames, edges, h, progress, 0.53, vertices)
        short, long = _risks(after, rest)
        record.update(after=int(short.sum()), minimum_after=float((after[:, bad] / rest[bad]).min()))
        if short.any() or (long & ~long_before).any() or record["minimum_after"] < 0.37:
            return skip
        if not _safe_faces(original, corrected, local):
            return skip
        verify(root, record)
        if progress:
            progress(1.0, "已逐帧复核掌指支撑")
        keep = True
        return record
    finally:
        if record and not keep:
            _remove(obj, record, track)
        obj.active_shape_key_index = active
        scene.frame_set(time[0], subframe=time[1])
