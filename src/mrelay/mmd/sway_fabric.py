# SPDX-License-Identifier: GPL-3.0-only
"""Local, reversible position constraints for staged skirt deformations.

No topology changes. Distances and contact envelopes use measured edge units.
The native KD-tree and BVH are only needed during a bake.
"""

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


def _norm(d):
    return np.sqrt(np.einsum("ij,ij->i", d, d))


def _sum(ids, vec, n):
    return np.column_stack([np.bincount(ids, weights=x, minlength=n) for x in vec.T])


def _close(p, tol):
    tree = KDTree(len(p))
    for i, v in enumerate(p):
        tree.insert(v, i)
    tree.balance()
    pairs = []
    for i, v in enumerate(p):
        for _, j, _ in tree.find_range(v, tol):
            if j > i:
                pairs.append((i, j))
        if len(pairs) > 4 * len(p):
            raise ValueError("裙片重合点过多，已保留原网格")
    return np.asarray(pairs, dtype=np.int32).reshape(-1, 2)


def _seams(rest, weights, scale):
    parent = np.arange(len(rest))
    for a, b in _close(rest, 0.012 * scale):
        while parent[a] != a:
            a = parent[a]
        while parent[b] != b:
            b = parent[b]
        parent[max(a, b)] = min(a, b)
    while np.any(parent[parent] != parent):
        parent = parent[parent]
    size = np.bincount(parent, minlength=len(rest))
    shared = np.flatnonzero(size[parent] > 1)
    if len(shared):
        # A pinned member pins its seam partners. Average displacements, not
        # coordinates, so pre-existing narrow offsets are not welded away.
        weights[np.isin(parent, parent[weights == 0])] = 0.0

    def align(x):
        if not len(shared):
            return
        ids = parent[shared]
        delta = _sum(ids, x[shared] - rest[shared], len(rest))
        x[shared] = rest[shared] + delta[ids] / size[ids, None]

    return parent, align, len(shared)


def _crossings(p, tri, aliases, ignore, moving=None):
    if not len(tri):
        return np.empty((0, 2), dtype=int)
    # Batch large triangle sets to bound allocation even on folded layers.
    coords = p.tolist()
    tree = BVHTree.FromPolygons(coords, tri.tolist(), all_triangles=True)
    size = len(tri)
    blocks = []
    faces = np.arange(size) if moving is None else np.flatnonzero(moving)
    step = size if size <= 1700 else max(8, 1400000 // size)
    for begin in range(0, len(faces), step):
        block = faces[begin : begin + step]
        part = (
            tree
            if len(block) == size
            else BVHTree.FromPolygons(coords, tri[block].tolist(), all_triangles=True)
        )
        pairs = part.overlap(tree)
        if len(pairs) > 200000:
            raise ValueError("裙片相交过密，请先清理重叠面")
        if not pairs:
            continue
        a, b = np.asarray(pairs, dtype=np.int64).T
        a = block[a]
        a, b = np.minimum(a, b), np.maximum(a, b)
        keep = (a < b) & ~np.any(aliases[a, :, None] == aliases[b, None, :], axis=(1, 2))
        blocks.append(a[keep] * size + b[keep])
    if not blocks:
        return np.empty((0, 2), dtype=int)
    keys = np.unique(np.concatenate(blocks))
    if len(ignore):
        keys = np.setdiff1d(keys, ignore, assume_unique=True)
    return np.column_stack((keys // size, keys % size))


def _separate(x, rest, tri, pairs, weights, scale):
    # Each pair has two candidate separating planes. Choose the smaller
    # projection and share the correction according to mobility.
    a, b = tri[pairs[:, 0]], tri[pairs[:, 1]]

    def plane(u, v):
        face = x[u]
        n = np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0])
        size = _norm(n)
        n /= np.maximum(size[:, None], scale**2 * 1.0e-10)
        depth = np.einsum("ijk,ik->ij", x[v] - face[:, :1], n)
        side = depth.mean(axis=1)
        # Respect the original layering when all opposite vertices were on
        # the same side. Centroid order alone can flip a panel through its peer.
        ru = rest[u]
        normal = np.cross(ru[:, 1] - ru[:, 0], ru[:, 2] - ru[:, 0])
        prior = np.einsum("ijk,ik->ij", rest[v] - ru[:, :1], normal)
        separate = (prior.min(axis=1) > 0.0) | (prior.max(axis=1) < 0.0)
        rv = rest[v]
        other = np.cross(rv[:, 1] - rv[:, 0], rv[:, 2] - rv[:, 0])
        parallel = np.abs(np.sum(normal * other, axis=1)) > 0.99 * _norm(normal) * _norm(other)
        keep = (separate & parallel) | (np.abs(side) < 0.002 * scale)
        side[keep] = prior[keep].mean(axis=1)
        sign = np.where(side < 0.0, -1.0, 1.0)
        gap = np.min(depth * sign[:, None], axis=1)
        return n * sign[:, None], np.where(size > scale**2 * 1.0e-9, 0.045 * scale - gap, np.inf)

    n1, p1 = plane(a, b)
    n2, p2 = plane(b, a)
    distance = np.minimum(p1, p2)
    normal = np.where((p1 < p2)[:, None], n1, -n2)
    good = np.isfinite(distance) & (distance > 0.0)
    d = normal[good] * np.minimum(distance[good, None], 0.65 * scale)
    return _distribute(x, a[good], b[good], 1.4 * d, weights)


def _distribute(x, a, b, d, weights):
    if not len(d):
        return 0
    ma = weights[a]
    mb = weights[b]
    mass = np.maximum(ma.mean(1) + mb.mean(1), 1.0e-6)
    correction = d / mass[:, None]
    ids = np.concatenate((a, b)).ravel()
    moves = np.concatenate((-ma[:, :, None] * correction[:, None], mb[:, :, None] * correction[:, None]))
    x += (
        _sum(ids, moves.reshape(-1, 3), len(x)) / np.maximum(1.0, np.bincount(ids, minlength=len(x)))[:, None]
    )
    return len(d)


def _repel(x, rest, weights, edges, scale):
    # Resolve vertex contacts as well, including coincident parallel layers
    # for which a triangle-plane test alone gives no useful signed depth.
    gap = 0.10 * scale
    a, b = _close(x, gap).T
    keep = (
        (weights[a] + weights[b] > 0)
        & (_norm(rest[b] - rest[a]) > 2.0 * gap)
        & ~np.isin(a * len(x) + b, edges)
    )
    a, b = a[keep], b[keep]
    delta = x[b] - x[a]
    size = _norm(delta)
    fallback = rest[b] - rest[a]
    direction = np.where(
        (size > gap * 1.0e-5)[:, None],
        delta / np.maximum(size[:, None], 1.0e-15),
        fallback / np.maximum(_norm(fallback)[:, None], 1.0e-15),
    )
    return _distribute(x, a[:, None], b[:, None], direction * (gap - size[:, None]), weights)


def relax(rest, targets, edges, tri, weights, stats, *, body=None):
    """Project absolute stages onto the rest mesh constraints in its own space.

    body(stage_index, xyz) may edit xyz in place or return corrected positions.
    Zero-weight points always retain their rest coordinates.
    """
    r = np.asarray(rest, dtype=np.float64)
    result = np.asarray(targets, dtype=np.float64).copy()
    w = np.asarray(weights, dtype=np.float64).copy()
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    if (
        r.ndim != 2
        or r.shape[1] != 3
        or w.shape != (len(r),)
        or result.ndim != 3
        or result.shape[1:] != r.shape
        or not all(np.isfinite(p).all() for p in (r, result, w))
        or any(len(q) and (q.min() < 0 or q.max() >= len(r)) for q in (edges, tri))
    ):
        raise ValueError("裙片拓扑或目标坐标无效")
    np.clip(w, 0.0, 1.0, out=w)
    result[:, w == 0] = r[w == 0]
    if not np.any(w) or not len(result):
        return result
    if not len(edges) and len(tri):
        edges = np.concatenate((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
    pairs = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = pairs.T
    lengths = _norm(r[b] - r[a])
    valid = (lengths > 0) & (w[a] + w[b] > 0)
    if not valid.any():
        return result
    scale = float(np.median(lengths[valid]))
    valid &= lengths > scale * 1.0e-5
    a, b, lengths = a[valid], b[valid], lengths[valid]
    links = a * len(r) + b
    ids, align, seam_count = _seams(r, w, scale)
    fixed = w == 0
    moving = np.any(w[tri] > 0, axis=1)
    aliases = ids[tri]
    source = _crossings(r, tri, aliases, (), moving)
    baseline = source[:, 0] * len(tri) + source[:, 1]
    ia = w[a] / np.maximum(1.0e-10, w[a] + w[b])
    ib = 1.0 - ia
    # Normalize the Jacobi correction by local edge length. Uniform weights
    # allow a long diagonal to stretch a fine trim edge several times over.
    importance = np.clip(scale / lengths, 0.08, 12.0) ** 1.8
    ia *= importance
    ib *= importance
    degree = np.maximum(
        0.001, np.bincount(np.r_[a, b], weights=np.r_[importance, importance], minlength=len(r))
    )[:, None]
    ratio_before = []
    ratio_after = []
    initial = []
    final = []
    contact_updates = 0
    near_updates = 0

    def strain(x):
        return float(np.percentile(np.abs(_norm(x[b] - x[a]) / lengths - 1.0), 95))

    def crossing(x):
        return _crossings(x, tri, aliases, baseline, moving)

    def project(x, steps):
        for _ in range(steps):
            u = x[b] - x[a]
            d = _norm(u)
            corr = u * (1.0 - lengths / np.maximum(d, scale * 1.0e-8))[:, None]
            tiny = d < scale * 1.0e-7
            if tiny.any():
                corr[tiny] = r[a[tiny]] - r[b[tiny]]
            x += 1.45 * (_sum(a, ia[:, None] * corr, len(r)) - _sum(b, ib[:, None] * corr, len(r))) / degree
            x[fixed] = r[fixed]
            align(x)

    def support(stage, x):
        if body is not None:
            projected = body(stage, x)
            if projected is not None:
                x[:] = projected
        x[fixed] = r[fixed]
        align(x)
        if not np.isfinite(x).all():
            raise ValueError("裙片约束不稳定，请检查模型比例")

    for stage, x in enumerate(result):
        x[fixed] = r[fixed]
        align(x)
        ratio_before.append(strain(x))
        overlap = crossing(x)
        initial.append(len(overlap))
        proposed = x.copy()
        for block in range(7):
            project(x, 2)
            near_updates += _repel(x, r, w, links, scale)
            overlap = crossing(x)
            if len(overlap):
                contact_updates += _separate(x, r, tri, overlap, w, scale)
            if block == 6:
                project(x, 3)
                for _ in range(2):
                    u = x[b] - x[a]
                    d = _norm(u)
                    limit = (d > 1.50 * lengths) | (d < 0.48 * lengths)
                    if not limit.any():
                        break
                    excess = np.clip(d[limit], 0.48 * lengths[limit], 1.5 * lengths[limit]) - d[limit]
                    step = u[limit] * (excess / np.maximum(d[limit], scale * 1e-9))[:, None]
                    _distribute(x, a[limit, None], b[limit, None], step, w)
                    x[fixed] = r[fixed]
                    align(x)
            support(stage, x)
        hits = len(crossing(x))
        if hits > initial[-1]:
            # A wide fold may move an intersection through a neighbouring
            # layer. Backtrack without relaxing the pins or support collider.
            solved = x.copy()
            for ratio in (0.65, 0.35, 0.0):
                trial = proposed + (solved - proposed) * ratio
                support(stage, trial)
                count = len(crossing(trial))
                if count < hits:
                    x[:] = trial
                    hits = count
                if hits <= initial[-1]:
                    break
        final.append(hits)
        ratio_after.append(strain(x))
    if stats is not None:
        stats["fabric"] = dict(
            stages=len(result),
            edges=len(a),
            seam_vertices=seam_count,
            baseline=len(source),
            contacts_before=initial,
            contacts_after=final,
            triangle_updates=contact_updates,
            vertex_updates=near_updates,
            strain_before=[round(v, 5) for v in ratio_before],
            strain_after=[round(v, 5) for v in ratio_after],
        )
    return result
