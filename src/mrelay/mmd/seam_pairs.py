# SPDX-License-Identifier: GPL-3.0-only
"""Read-only candidate pairs for weight continuity, never weld geometry or UVs."""

import numpy as np

from .mesh_health import _components, _read


def _squared(v):
    return np.einsum("ij,ij->i", v, v)


def _split_fans(vertices, ids, next_loop, loops, edges):
    """Reject a vertex shared by disconnected surfaces, even a closed inner fan."""
    focus = np.zeros(int(ids.max()) + 1, bool)
    focus[vertices] = True
    prev = np.empty_like(next_loop)
    prev[next_loop] = np.arange(len(next_loop))
    indices = np.flatnonzero(focus[ids])
    v = ids[indices]
    # In a single vertex fan the incoming/outgoing edge ends connect through
    # successive corners. Identifying an edge end is local to that vertex.
    incident = np.column_stack((loops[prev[indices]], loops[indices]))
    ends = 2 * incident + (edges[incident, 1] == v[:, None])
    parent = _components(len(edges) * 2, ends)
    fan = parent[ends[:, 0]]
    representative = np.empty(len(focus), np.int32)
    representative[v] = fan
    return v[representative[v] != fan]


def _voxel_pairs(points, query, radius):
    """Eight adjacent cells cover a query cube of width 2r, including cell boundaries."""
    width = 2.00001 * radius
    strides = np.array([1, 1 << 20, 1 << 40], dtype=np.int64)
    # Coordinates are shifted to the bounding box minimum. At r >= 1e-6
    # of its diagonal, fewer than 500001 cells per dimension are needed.
    codes = np.floor(points / width).astype(np.int64) @ strides
    order = np.argsort(codes)
    codes = codes[order]
    offsets = np.array([0, 1, 1 << 20, (1 << 20) + 1], dtype=np.int64)
    offsets = np.r_[offsets, offsets + (1 << 40)]
    crowded = np.zeros(len(points), bool)
    left, right = [], []
    for pos in range(0, len(query), 16384):
        block = query[pos : pos + 16384]
        first = np.floor((points[block] - radius) / width).astype(np.int64) @ strides
        keys = first[:, None] + offsets
        lo = np.searchsorted(codes, keys)
        sizes = np.searchsorted(codes, keys, side="right") - lo
        # A stack of coincident layers must not generate quadratic allocations.
        many = sizes.sum(axis=1) > 32
        crowded[block[many]] = True
        sizes[many] = 0
        bins = np.flatnonzero(sizes)
        counts = sizes.ravel()[bins]
        starts = lo.ravel()[bins]
        rows = np.repeat(block[bins // 8], counts)
        index = np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(len(rows))
        cols = order[index]
        keep = (rows != cols) & (_squared(points[rows] - points[cols]) <= radius * radius)
        left.append(rows[keep])
        right.append(cols[keep])
    return np.concatenate(left), np.concatenate(right), crowded


def find(obj):
    """Return unique vertex twins on complementary open edges, in mesh-local space.

    edges and near count edge pairs. ambiguous counts rejected coincident pairs
    plus individual edges skipped in very dense stacks. Different UV coordinates
    remain independent. Only deform weights are intended to use the result.
    """
    result = dict(pairs=[], groups=[], edges=0, ambiguous=0, near=0)
    if not obj or obj.type != "MESH":
        return result
    data = obj.data
    if len(data.polygons) < 2 or data.is_editmode:
        return result
    xyz = _read(data.vertices, "co", 3, np.float32).astype(np.float64)
    if not len(xyz) or not np.isfinite(xyz).all():
        return result
    xyz -= xyz.min(axis=0)
    tol = float(np.linalg.norm(xyz.max(axis=0))) * 1.0e-6
    if tol <= 0:
        return result
    edges = _read(data.edges, "vertices", 2)
    loops = _read(data.loops, "edge_index")
    uses = np.bincount(loops, minlength=len(edges))
    boundary = np.flatnonzero(uses == 1)
    if len(boundary) < 2:
        return result
    mids = (xyz[edges[:, 0]] + xyz[edges[:, 1]]) * 0.5
    # Query all edges, including interior edges, to reject doubled faces and
    # layered surfaces. Never create candidates from a near miss.
    near = tol * 10
    a, b, crowded = _voxel_pairs(mids, boundary, near)
    result["ambiguous"] = int(crowded.sum())
    keep = (uses[b] != 1) | (a < b)
    a, b = a[keep], b[keep]
    if not len(a):
        return result
    x, y = edges[a].T
    u, v = edges[b].T
    difference = np.minimum(
        np.maximum(_squared(xyz[x] - xyz[u]), _squared(xyz[y] - xyz[v])),
        np.maximum(_squared(xyz[x] - xyz[v]), _squared(xyz[y] - xyz[u])),
    )
    close = (difference <= near**2) & (difference > tol**2)
    result["near"] = int(np.count_nonzero(close & (uses[b] == 1)))
    # A third layer just outside the weld tolerance makes even an exact
    # two-way match unsafe. Keep its count, not its weights.
    crowded[a[close]] = True
    crowded[b[close]] = True
    same = difference <= tol**2
    a, b = a[same], b[same]
    result["ambiguous"] += len(a)
    if not len(a):
        return result
    match_count = np.bincount(np.r_[a, b], minlength=len(edges))
    keep = (uses[b] == 1) & (match_count[a] == 1) & (match_count[b] == 1) & ~crowded[a] & ~crowded[b]
    sharp = data.attributes.get("sharp_edge")
    if sharp and sharp.domain == "EDGE":
        sharp_edges = _read(sharp.data, "value", dtype=np.bool_)
        keep &= ~sharp_edges[a] & ~sharp_edges[b]
    a, b = a[keep], b[keep]
    if not len(a):
        return result

    # Reconstruct winding from polygon loops. MeshEdge.vertices has no winding.
    ids = _read(data.loops, "vertex_index")
    starts = _read(data.polygons, "loop_start")
    lengths = _read(data.polygons, "loop_total")
    face = np.repeat(np.arange(len(starts), dtype=np.int32), lengths)
    next_loop = np.arange(1, len(loops) + 1, dtype=np.int32)
    next_loop[starts + lengths - 1] = starts
    corner = np.empty(len(edges), dtype=np.int32)
    corner[loops] = np.arange(len(loops))
    i, j = corner[a], corner[b]
    f, g = face[i], face[j]
    x, y, u, v = ids[i], ids[next_loop[i]], ids[next_loop[j]], ids[j]
    direction = xyz[y] - xyz[x]
    length2 = _squared(direction)
    keep = (f != g) & (length2 > (tol * 16) ** 2) & ((x != u) | (y != v))
    keep &= (_squared(xyz[x] - xyz[u]) <= tol**2) & (_squared(xyz[y] - xyz[v]) <= tol**2)
    materials = _read(data.polygons, "material_index")
    smooth = _read(data.polygons, "use_smooth", dtype=np.bool_)
    keep &= (materials[f] == materials[g]) & (smooth[f] == smooth[g])
    normal = _read(data.polygons, "normal", 3, np.float32)
    keep &= np.einsum("ij,ij->i", normal[f], normal[g]) >= 0.707107
    # Project face centres perpendicular to the common edge. Coincident or
    # same-side faces cannot be a continuous sheet even on split normals.
    centres = np.add.reduceat(xyz[ids], starts, axis=0) / lengths[:, None]
    lhs = np.cross(direction, centres[f] - xyz[x])
    rhs = np.cross(direction, centres[g] - xyz[x])
    radius2 = _squared(lhs) * _squared(rhs)
    keep &= radius2 > (length2 * tol**2) ** 2
    keep &= np.einsum("ij,ij->i", lhs, rhs) < -0.707106 * np.sqrt(radius2)
    if data.has_custom_normals:
        normals = _read(data.corner_normals, "vector", 3, np.float32)
        if len(normals) != len(ids):
            return result
        for one, two in ((i, next_loop[j]), (next_loop[i], j)):
            keep &= np.einsum("ij,ij->i", normals[one], normals[two]) >= 0.939693
    if not keep.any():
        return result
    endpoint = np.stack((x, y, u, v), axis=1)[keep]
    # A split rim has two boundary edges per vertex. An endpoint may already
    # be shared at the end of a cut; only its distinct twin needs coordination.
    bad = np.bincount(edges[boundary].ravel(), minlength=len(xyz)) != 2
    bad[edges[uses > 2].ravel()] = True
    vertices = np.unique(endpoint)
    src, _, crowded = _voxel_pairs(xyz, vertices, tol)
    counts = np.bincount(src, minlength=len(xyz))
    bad |= crowded | (counts > 1)
    bad[edges[uses == 0].ravel()] = True
    bad[_split_fans(vertices, ids, next_loop, loops, edges)] = True
    endpoint = endpoint[~bad[endpoint].any(axis=1)]
    if not len(endpoint):
        return result
    groups = np.sort(endpoint.reshape(-1, 2, 2).transpose(0, 2, 1), axis=2)
    result["groups"] = [[(x, y) for x, y in row if x != y] for row in groups.tolist()]
    result["pairs"] = sorted({pair for group in result["groups"] for pair in group})
    result["edges"] = len(endpoint)
    result["ambiguous"] -= len(endpoint)
    return result
