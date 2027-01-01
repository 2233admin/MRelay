# SPDX-License-Identifier: GPL-3.0-only
"""Conservative mouth expressions for upright, disconnected head/eye/oral meshes."""

import numpy as np

_NAMES = ("微笑", "嘴角下垂", "轻嘟嘴")


def _islands(data):
    edges = np.empty((len(data.edges), 2), np.int32)
    data.edges.foreach_get("vertices", edges.ravel())
    tree = np.arange(len(data.vertices), dtype=np.int32)
    while True:
        a, b = tree[edges].T
        if np.array_equal(a, b):
            break
        np.minimum.at(tree, np.maximum(a, b), np.minimum(a, b))
        while not np.array_equal(tree, tree[tree]):
            tree = tree[tree]
    order = tree.argsort()
    return [v for v in np.split(order, np.flatnonzero(np.diff(tree[order])) + 1) if len(v) >= 24]


def _landmark(head, patches, points):
    """Require symmetric eye shells and multiple separate internal mouth pieces."""
    skin = points[head]
    lo, hi = skin.min(axis=0), skin.max(axis=0)
    size = hi - lo
    mid = (lo[0] + hi[0]) * 0.5
    eyes, mouth = [], []
    for indices in patches:
        if indices is head:
            continue
        p = (points[indices] - [mid, lo[1], lo[2]]) / size
        a, b = p.min(axis=0), p.max(axis=0)
        x, z, depth = (a + b) * 0.5
        w, h, length = b - a
        if a[2] < 0.51 or b[2] > 1.03:
            continue
        if (
            0.11 < abs(x) < 0.34
            and 0.33 < z < 0.56
            and depth > 0.70
            and 0.16 < w < 0.46
            and 0.135 < h < 0.40
            and 0.07 < length < 0.45
            and a[0] * b[0] > 0
            and len(p) >= 40
        ):
            eyes.append((x, z, depth, w, h))
        elif (
            abs(x) < 0.045
            and 0.09 < z < 0.235
            and 0.07 < w < 0.34
            and 0.024 < h < 0.155
            and 0.07 < length < 0.40
            and b[2] > 0.80
        ):
            mouth.append((a[1], b[1]))
    if len(eyes) != 2 or len(mouth) < 2:
        return
    left, right = sorted(eyes)
    if (
        left[0] * right[0] >= 0
        or abs(left[0] + right[0]) > 0.033
        or np.max(np.abs(np.subtract(left[1:], right[1:]))) > 0.045
    ):
        return
    # Locate the actual lip seam as a dense transverse band. An oral prop
    # without an articulated upper/lower lip is insufficient.
    x, z, d = ((skin - [mid, lo[1], lo[2]]) / size).T
    region = (np.abs(x) < 0.10) & (z > 0.08) & (z < 0.25) & (d > 0.84)
    if region.sum() < 45:
        return
    levels = np.sort(z[region])
    stop = np.searchsorted(levels, levels + 0.012, side="right")
    start = int(np.argmax(stop - np.arange(len(levels))))
    lip = np.median(levels[start : stop[start]])
    seam = region & (np.abs(z - lip) < 0.012)
    if (
        seam.sum() < 20
        or min((x[seam] < -0.035).sum(), (x[seam] > 0.035).sum()) < 4
        or np.ptp(d[seam]) < 0.023
        or not 0.105 < lip < 0.225
        or not any(a < lip < b for a, b in mouth)
        or min(left[1], right[1]) - lip < 0.19
    ):
        return
    return np.array([mid, lo[1] + lip * size[1], np.median(skin[seam, 2])]), size[0]


def _falloff(value, inner, outer):
    k = np.clip((outer - np.abs(value)) / (outer - inner), 0, 1)
    return k * k * (3 - 2 * k)


def _deltas(p):
    x, z, d = p.T
    edge = _falloff(x, 0.15, 0.23) * _falloff(z, 0.075, 0.114) * _falloff(d, 0.113, 0.17)
    # Only the outside of the lips may move. The lip seam curves back
    # towards each corner, so the oral cavity needs a deeper central guard.
    center = _falloff(x, 0.038, 0.074)
    surface = np.clip((d + 0.05 - 0.06 * center) / 0.044, 0, 1)
    edge *= surface * surface * (3 - 2 * surface)
    k = (np.abs(x) / 0.092) ** 2.55
    influence = np.exp(-((z / 0.071) ** 2) - (d / 0.115) ** 4) * edge
    corner = k * np.exp(1 - k) * influence
    for dx, dz, depth in ((0.18, 0.026, -0.007), (-0.06, -0.015, 0.004)):
        yield np.column_stack(
            (dx * x * corner, dz * corner + 0.001 * np.exp(-((x / 0.025) ** 2)) * influence, depth * corner)
        )
    pout = edge * np.exp(-((x / 0.10) ** 2) - (z / 0.075) ** 2 - (d / 0.112) ** 4)
    yield np.column_stack((-0.30 * x * pout, np.zeros_like(x), 0.035 * pout))


def _limit_strain(data, co, changed, targets, linear, height):
    """Smooth only excessive displacement gradients on newly seeded lip keys."""
    edges = np.empty((len(data.edges), 2), np.int32)
    data.edges.foreach_get("vertices", edges.ravel())
    a, b = edges[changed[edges].any(axis=1)].T
    rest = (co[a] - co[b]) @ linear.T
    lengths = np.linalg.norm(rest, axis=1)
    budget = np.maximum(0.52 * lengths, 0.00085 * height)
    for target in targets:
        delta = target - co
        movable = np.any(delta != 0, axis=1)
        for _ in range(12):
            diff = delta[a] - delta[b]
            size = np.linalg.norm(diff @ linear.T, axis=1)
            over = size > budget * 1.01
            if not over.any():
                break
            i, j = a[over], b[over]
            step = diff[over] * (1.0 - budget[over] / size[over])[:, None]
            step /= np.maximum(1, movable[i].astype(int) + movable[j])[:, None]
            shift = np.zeros_like(delta)
            np.add.at(shift, i, -step)
            np.add.at(shift, j, step)
            count = np.bincount(np.r_[i, j], minlength=len(co))
            ids = np.flatnonzero(movable & (count > 0))
            delta[ids] += shift[ids] / count[ids, None]
        target[movable] = co[movable] + delta[movable]


def _stabilize(data, co, changed, targets):
    data.calc_loop_triangles()
    tri = np.empty((len(data.loop_triangles), 3), np.int32)
    data.loop_triangles.foreach_get("vertices", tri.ravel())
    all_tri = tri
    tri = tri[changed[tri].any(axis=1)]
    if len(tri) < 40:
        return False

    def normals(p):
        a, b, c = p[tri].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    original = normals(co)
    area = np.sum(original**2, axis=1)
    # Thin triangles on the inner lip can turn inside out when pulled as
    # far as the outer lip. Attenuate them locally, including a transition
    # ring. Recheck all seven combinations after each adjustment.
    for _ in range(8):
        bad = np.zeros(len(tri), bool)
        for mask in range(1, 8):
            result = co + sum((v - co for i, v in enumerate(targets) if mask & (1 << i)))
            dot = np.sum(normals(result) * original, axis=1)
            if not np.isfinite(dot).all():
                return False
            bad |= dot < 0.18 * area
        if not bad.any():
            return _clearance(co, targets, all_tri, changed)
        factors = np.ones(len(co), np.float32)
        risk = np.unique(tri[bad])
        neighbors = np.unique(tri[np.isin(tri, risk).any(axis=1)])
        factors[neighbors] = 0.8
        factors[risk] = 0.45
        for target in targets:
            target[neighbors] = co[neighbors] + (target[neighbors] - co[neighbors]) * factors[neighbors, None]
    return False


def _clearance(co, targets, tri, changed):
    """Reject new contacts near the lips while allowing existing interior seams."""
    from mathutils.bvhtree import BVHTree

    moving = changed[tri].any(axis=1)
    local = np.unique(tri[moving])
    start = co[local]
    shifts = np.array([v[local] - start for v in targets])
    lo = (start + np.minimum(shifts, 0).sum(axis=0)).min(axis=0)
    hi = (start + np.maximum(shifts, 0).sum(axis=0)).max(axis=0)
    nearby = np.ones(len(tri), bool)
    for axis in range(3):
        coord = co[:, axis][tri]
        nearby &= (coord.min(axis=1) <= hi[axis]) & (coord.max(axis=1) >= lo[axis])
    keep = moving | nearby
    if keep.sum() > 5000:
        return False
    moving = moving[keep]
    indices, compact = np.unique(tri[keep].ravel(), return_inverse=True)
    faces = compact.reshape(-1, 3).tolist()

    def collisions(coords):
        tree = BVHTree.FromPolygons(coords.tolist(), faces, all_triangles=True)
        return {
            (min(i, j), max(i, j))
            for i, j in tree.overlap(tree)
            if (moving[i] or moving[j]) and not set(faces[i]).intersection(faces[j])
        }

    start = co[indices]
    base = collisions(start)
    shifts = [v[indices] - start for v in targets]
    from itertools import product

    for factors in product((0.0, 0.5, 1.0), repeat=3):
        if not any(factors):
            continue
        delta = sum(v * k for v, k in zip(shifts, factors))
        if collisions(start + delta) - base:
            return False
    return True


def _plan(meshes):
    parts = []
    for obj in meshes:
        if obj.type != "MESH" or not obj.data.vertices:
            continue
        data = obj.data
        if data.shape_keys:
            return None, "已有形态键，保留原表情"
        co = np.empty((len(data.vertices), 3), np.float32)
        data.vertices.foreach_get("co", co.ravel())
        mat = np.asarray(obj.matrix_world, dtype=np.float64)
        world = co @ mat[:3, :3].T + mat[:3, 3]
        if not np.isfinite(world).all():
            return None, "网格坐标异常"
        parts.append((obj, co, world, mat[:3, :3]))
    if not parts:
        return None, "缺少可分析的角色网格"
    low, high = np.percentile(np.concatenate([p[:, 2] for _, _, p, _ in parts]), [0.15, 99.85])
    h = high - low
    if h < 1e-6:
        return None, "无法确认角色高度"
    candidates = []
    for obj, co, world, linear in parts:
        if (
            obj.mode != "OBJECT"
            or obj.library
            or obj.data.library
            or obj.data.users != 1
            or len(co) < 400
            or abs(np.linalg.det(linear)) < 1e-12
        ):
            continue
        patches = _islands(obj.data)
        for head in patches:
            if len(head) < 240:
                continue
            q = world[head]
            w, d, z = np.ptp(q, axis=0)
            if (
                not 0.065 * h < z < 0.22 * h
                or not 0.52 * z < w < 1.36 * z
                or not 0.57 * z < d < 1.4 * z
                or q[:, 2].min() < low + 0.64 * h
                or q[:, 2].max() < low + 0.83 * h
            ):
                continue
            for sign in (-1, 1):
                pts = world[:, [0, 2, 1]].copy()
                pts[:, 2] *= sign
                landmark = _landmark(head, patches, pts)
                if landmark is not None:
                    center, width = landmark
                    candidates.append((obj, co, linear, head, sign, (pts[head] - center) / width, width))
    if len(candidates) != 1:
        return None, "未能唯一确认独立脸部、双眼、口腔与唇线，保留原网格"
    obj, co, linear, head, sign, normalized, width = candidates[0]
    inverse = np.linalg.inv(linear)
    targets = []
    for delta in _deltas(normalized):
        movement = np.linalg.norm(delta, axis=1)
        if (movement > 0.002).sum() < 20 or not 0.009 < movement.max() < 0.05:
            return None, "唇部有效顶点不足或位移异常"
        target = co.copy()
        target[head] += (delta[:, [0, 2, 1]] * [1, sign, 1] * width) @ inverse.T
        targets.append(target)
    changed = np.logical_or.reduce([(p != co).any(axis=1) for p in targets])
    _limit_strain(obj.data, co, changed, targets, linear, h)
    if not _stabilize(obj.data, co, changed, targets):
        return None, "试算发现唇部可能翻面、塌陷或穿插，已跳过"
    for target in targets:
        movement = np.linalg.norm((target[head] - co[head]) @ linear.T, axis=1) / width
        if (movement > 0.002).sum() < 20 or movement.max() < 0.009:
            return None, "唇部有效位移不足，已跳过"
    return (obj, targets), ""


def inspect(meshes):
    """Read-only, never creates an empty Basis."""
    plan, reason = _plan(meshes)
    return dict(
        summary=reason or "已确认嘴唇与独立口腔，可创建三个嘴部表情",
        candidates=[] if reason else list(_NAMES),
        warnings=[reason] if reason else ["未验证眼睑闭合，保留眼区原状"],
    )


def build(meshes, notes=None):
    """Create actual local-space key blocks only on an unkeyed private copy."""
    plan, reason = _plan(meshes)
    if plan is None:
        if notes is not None:
            notes.append(reason)
        return []
    obj, targets = plan
    try:
        obj.shape_key_add(name="Basis", from_mix=False)
        for name, target in zip(_NAMES, targets):
            key = obj.shape_key_add(name=name, from_mix=False)
            key.data.foreach_set("co", target.ravel())
            key.value = 0.0
        obj.active_shape_key_index = 0
        obj.data.update()
    except Exception:
        if obj.data.shape_keys:
            obj.shape_key_clear()
        raise
    if notes is not None:
        notes.append("已创建微笑、嘴角下垂和轻嘟嘴，保留眼区原状")
    return list(_NAMES)
