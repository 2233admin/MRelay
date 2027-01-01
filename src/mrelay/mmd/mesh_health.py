# SPDX-License-Identifier: GPL-3.0-only
"""Read-only rest mesh diagnostics. No selection, operators or topology edits."""

from collections import Counter, OrderedDict
from copy import deepcopy
from hashlib import blake2b

import numpy as np

# Priority selects a single coherent group for the viewport. Remaining findings
# are available separately, including ambiguous features that need human context.
_LABELS = {
    "invalid_vertices": "坐标异常点",
    "degenerate_faces": "退化面",
    "duplicate_faces": "重复面",
    "multi_face_edges": "多面共边",
    "winding_conflicts": "相邻面方向冲突",
    "zero_length_edges": "零长度边",
    "inward_faces": "疑似内向面",
    "isolated_vertices": "孤立点",
    "loose_edges": "松散边",
    "suspected_holes": "疑似小孔",
    "coincident_faces": "位置重合面",
    "seam_vertices": "同位置分离点",
    "small_islands": "独立小片",
    "boundary_edges": "边界边",
}
_KEYS = ("vertices", "edges", "faces", "components", "boundary_loops", "loose_vertices", *_LABELS)
_WARNINGS = (
    "invalid_vertices",
    "degenerate_faces",
    "duplicate_faces",
    "multi_face_edges",
    "winding_conflicts",
    "zero_length_edges",
    "inward_faces",
)
_REVIEW = ("isolated_vertices", "loose_edges", "suspected_holes")


def _read(items, key, width=1, dtype=np.int32):
    data = np.empty(len(items) * width, dtype=dtype)
    if len(data):
        items.foreach_get(key, data)
    return data.reshape(-1, width) if width > 1 else data


def _groups(rows):
    """Group fixed-width integer tuples without building Python sets per triangle."""
    rows = np.ascontiguousarray(rows)
    keys = rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).ravel()
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return inverse.ravel(), counts


def _components(size, edges):
    """Union by smaller index, with path compression. Wires do not join surfaces."""
    tree = np.arange(size, dtype=np.int32)
    while len(edges):
        a, b = tree[edges].T
        mismatch = a != b
        if not mismatch.any():
            break
        a, b = a[mismatch], b[mismatch]
        np.minimum.at(tree, np.maximum(a, b), np.minimum(a, b))
        while True:
            short = tree[tree]
            if np.array_equal(short, tree):
                break
            tree = short
        edges = edges[mismatch]
    return tree


def _duplicate_rows(ids, starts, lengths):
    duplicate = np.zeros(len(starts), bool)
    for width in np.unique(lengths):
        faces = np.flatnonzero(lengths == width)
        if len(faces) < 2:
            continue
        rows = ids[starts[faces, None] + np.arange(width)]
        if width == 3:
            rows.sort(axis=1)
        else:
            # Same cyclic sequence under rotation/reversal. Equal vertex sets
            # alone cannot identify duplicate concave polygons.
            first = np.argmin(rows, axis=1)
            i = np.arange(len(rows))
            step = np.where(rows[i, (first + 1) % width] < rows[i, (first - 1) % width], 1, -1)
            rows = rows[i[:, None], (first[:, None] + step[:, None] * np.arange(width)) % width]
        group, counts = _groups(rows)
        duplicate[faces] = counts[group] > 1
    return duplicate


# Keep bounded reports only. Re-read geometry in bulk so editing, undo and
# undoing a rename cannot accidentally return an old index set.
_cache = OrderedDict()


def _arrays(data):
    return (
        _read(data.vertices, "co", 3, np.float32),
        _read(data.edges, "vertices", 2),
        _read(data.loops, "vertex_index"),
        _read(data.loops, "edge_index"),
        _read(data.polygons, "loop_start"),
        _read(data.polygons, "loop_total"),
    )


def signature(arrays):
    stamp = blake2b(digest_size=16)
    for values in arrays:
        stamp.update(len(values).to_bytes(8, "little"))
        stamp.update(values)
    return stamp.hexdigest()


def _mesh(obj):
    arrays = _arrays(obj.data)
    key = signature(arrays)
    if key not in _cache:
        _cache[key] = _measure(obj, *arrays)
        if len(_cache) > 24:
            _cache.popitem(last=False)
    else:
        _cache.move_to_end(key)
    row = deepcopy(_cache[key])
    row.update(name=obj.name, signature=key)
    return row


def _measure(obj, coords, edges, ids, eid, starts, lengths):
    p = coords.astype(np.float64)
    n, m, f = len(p), len(edges), len(starts)
    detail = dict.fromkeys(_KEYS, 0)
    detail.update(
        name=obj.name,
        vertices=n,
        edges=m,
        faces=f,
        samples={},
        priority="",
        priority_label="",
        vertices_to_check=[],
        faces_to_check=[],
    )
    samples = {}

    def record(key, amount, verts=(), faces=()):
        if not amount:
            return
        detail[key] = int(amount)
        v = np.unique(np.asarray(verts).ravel())[:256].astype(int).tolist()
        fs = np.unique(np.asarray(faces).ravel())[:256].astype(int).tolist()
        samples[key] = (v, fs)
        detail["samples"][key] = {"vertices": v[:8], "faces": fs[:8]}

    if not n:
        return detail
    invalid = ~np.isfinite(p).all(axis=1)
    record("invalid_vertices", invalid.sum(), np.flatnonzero(invalid))
    p[invalid] = 0
    p -= p.mean(axis=0)
    size = float(np.linalg.norm(np.ptp(p, axis=0)))
    tol = max(1e-15, size * 1e-7)
    near = np.rint(p / tol).astype(np.int64)
    welded, multiplicity = _groups(near)
    seams = multiplicity[welded] > 1
    record("seam_vertices", seams.sum(), np.flatnonzero(seams))
    collapsed = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1) <= tol
    record("zero_length_edges", collapsed.sum(), edges[collapsed])
    uses = np.bincount(eid, minlength=m)
    degree = np.bincount(edges.ravel(), minlength=n)
    isolated = np.flatnonzero(degree == 0)
    wires = np.flatnonzero(uses == 0)
    record("isolated_vertices", len(isolated), isolated)
    record("loose_edges", len(wires), edges[wires])
    detail["loose_vertices"] = int(np.sum((degree > 0) & (np.bincount(ids, minlength=n) == 0)))
    if f:
        fid = np.repeat(np.arange(f, dtype=np.int32), lengths)
        nxt = np.roll(ids, -1)
        nxt[starts + lengths - 1] = ids[starts]
        center = p[ids[starts]]
        a = p[ids] - center[fid]
        b = p[nxt] - center[fid]
        area = np.add.reduceat(np.cross(a, b), starts, axis=0)
        degenerate = (np.linalg.norm(area, axis=1) <= 2 * tol * tol) | np.logical_or.reduceat(
            collapsed[eid], starts
        )
        dup = _duplicate_rows(ids, starts, lengths)
        co = _duplicate_rows(welded[ids], starts, lengths) & ~dup
        for key, mask in [
            ("degenerate_faces", degenerate),
            ("duplicate_faces", dup),
            ("coincident_faces", co),
        ]:
            record(key, mask.sum(), ids[mask[fid]], np.flatnonzero(mask))
        direction = np.bincount(eid, weights=(ids < nxt), minlength=m)
        conflict = (uses == 2) & (direction != 1)
        multi = uses > 2
        boundary = uses == 1
        for key, mask in [
            ("multi_face_edges", multi),
            ("winding_conflicts", conflict),
            ("boundary_edges", boundary),
        ]:
            record(key, mask.sum(), edges[mask], fid[mask[eid]])
        components = _components(n, edges[uses > 0])
        c = components[ids[starts]]
        counts = np.bincount(c, minlength=n)
        detail["components"] = int(np.count_nonzero(counts))
        tiny = (counts > 0) & (counts <= 4) & (detail["components"] > 1)
        record("small_islands", tiny.sum(), ids[tiny[c[fid]]], np.flatnonzero(tiny[c]))
        # A volume sign is only meaningful on consistent closed, connected shells.
        valid = counts >= 4
        valid[c[dup | degenerate]] = False
        valid[components[edges[boundary | multi | conflict, 0]]] = False
        volume = np.einsum("ij,ij->i", center - p[c], area)
        signed = np.bincount(c, weights=volume, minlength=n)
        magnitude = np.bincount(c, weights=np.abs(volume), minlength=n)
        inward = valid & (signed < -np.maximum(magnitude * 1e-6, tol**3))
        record("inward_faces", inward[c].sum(), ids[inward[c[fid]]], np.flatnonzero(inward[c]))
        if boundary.any():
            # Count closed rims separately. A tiny inward-oriented rim surrounded
            # by a larger skin is a possible hole, not a recommendation to fill.
            # Ignore overlapping UV seams and all branched/non-manifold boundaries.
            be = edges[boundary]
            parts = _components(n, be)
            br = parts[be[:, 0]]
            rims = np.bincount(br, minlength=n)
            valid = rims >= 3
            d = np.bincount(be.ravel(), minlength=n)
            valid[parts[(d > 0) & (d != 2)]] = False
            detail["boundary_loops"] = int(np.count_nonzero(valid))
            bag = np.sort(welded[edges], axis=1)
            key, overlap = _groups(bag)
            valid[parts[edges[boundary & (overlap[key] > 1), 0]]] = False
            valid[parts[edges[multi | conflict].ravel()]] = False
            possible = np.flatnonzero(valid & (rims <= 20) & (counts[components] >= 16))
            loc = np.flatnonzero(boundary[eid])
            r = parts[ids[loc]]
            # Area and local face normals have opposite signs on an inner rim.
            v1, v2 = ids[loc], nxt[loc]
            rings = np.cross(p[v1] - p[r], p[v2] - p[r])
            normals = area[fid[loc]]
            normals = normals / np.maximum(np.linalg.norm(normals, axis=1)[:, None], tol * tol)

            def sum_at(values):
                return np.stack([np.bincount(r, weights=col, minlength=n) for col in values.T], axis=1)

            if len(possible):
                vector = sum_at(rings)[possible]
                normal = sum_at(normals)[possible]
                perimeter = np.bincount(r, weights=np.linalg.norm(p[v1] - p[v2], axis=1), minlength=n)[
                    possible
                ]
                reach = np.zeros(n)
                np.maximum.at(reach, components, np.linalg.norm(p - p[components], axis=1))
                surface = np.linalg.norm(vector, axis=1)
                score = np.einsum("ij,ij->i", vector, normal)
                holes = possible[
                    (score < -0.45 * surface * rims[possible])
                    & (perimeter < 0.12 * size)
                    & (perimeter < 0.4 * reach[components[possible]])
                    & (surface > 0.035 * perimeter**2)
                ]
                check = np.isin(r, holes)
                record("suspected_holes", len(holes), v1[check], fid[loc[check]])
    # Keep ordinary open hems and disconnected styling pieces out of the
    # automatic locator. Their representative indices remain in samples.
    for key in _WARNINGS + _REVIEW:
        if key in samples:
            detail["priority"] = key
            detail["priority_label"] = _LABELS[key]
            detail["vertices_to_check"], detail["faces_to_check"] = samples[key]
            break
    return detail


def inspect(meshes):
    """Return only JSON data. Indices refer to original object data, never evaluated copies."""
    details = [_mesh(obj) for obj in meshes if obj and obj.type == "MESH"]
    totals = Counter(dict.fromkeys(_KEYS, 0))
    warnings = []
    tips = []
    for row in details:
        totals.update({key: row[key] for key in _KEYS})
        issues = [f"{_LABELS[key]} {row[key]}" for key in _WARNINGS if row[key]]
        if not row["vertices"]:
            issues.append("空网格")
        if issues:
            warnings.append(row["name"] + " · " + "，".join(issues))
    if totals["isolated_vertices"] or totals["loose_edges"]:
        tips.append(
            f"孤立点 {totals['isolated_vertices']}，松散边 {totals['loose_edges']}。先核对辅助线和绑定用途。"
        )
    if totals["winding_conflicts"] or totals["inward_faces"]:
        tips.append("检查面朝向。封闭内层也可能有意朝内，双面材质不能证明法线正确。")
    if totals["multi_face_edges"]:
        tips.append("检查三片以上面共用的边。MMD 饰品连接处可有意共边，做布料前宜单独检查模拟网格。")
    if totals["boundary_edges"]:
        tips.append(
            f"边界边 {totals['boundary_edges']}，其中疑似小孔 {totals['suspected_holes']} 处。衣领、袖口与裙摆通常需要开口。"
        )
    if totals["coincident_faces"] or totals["seam_vertices"]:
        tips.append("同位置顶点或面可能用于纹理接缝、硬边、描边或多层材质。合并前核对形态键和权重。")
    if totals["small_islands"]:
        tips.append(f"独立小片 {totals['small_islands']} 组，发片、睫毛和饰品可能本来就分离。")
    if not details:
        summary = "没有可检查的网格"
    else:
        summary = f"{len(details)} 个网格 · {totals['faces']:,} 面 · {len(warnings)} 个网格有几何警告"
    return dict(summary=summary, warnings=warnings, tips=tips, details=details, totals=dict(totals))
