"""How smooth a solved piece lies, measured piece by piece as one looks at a pressed garment.

A garment can be at rest, closed and free of crossings, and still look like something out of the laundry
basket. Two things tell a crumpled piece from a hanging one: folds tighter than a finger, and cloth pushed
together along itself."""

import numpy as np

TIGHT = 0.012  # metres: a fold that bends round less than this is a crease nobody drew
CRUSHED = 0.94  # cloth shorter than this along itself is pushed together, not hanging
ROUGH, GATHERED = 0.32, 0.5  # share of a piece that may be creased: a plain one, one that is gathered
PUSHED = 0.24  # share that may be crushed
RUFFLE = 0.1  # metres: a gathered strip narrower than this is a frill, and all folds


def creased(points, tri):
    """For every inner edge: its two triangles, and how sharply the cloth bends there, one over metres."""
    a, b, c = (points[tri[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-15)[:, None]
    middle = (a + b + c) / 3
    ends = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    face = np.tile(np.arange(len(tri)), 3)
    order = np.lexsort((ends[:, 1], ends[:, 0]))
    ends, face = ends[order], face[order]
    twin = np.flatnonzero((ends[1:] == ends[:-1]).all(1))
    f, g = face[twin], face[twin + 1]
    angle = np.arccos(np.clip((normal[f] * normal[g]).sum(1), -1, 1))
    return f, g, angle / np.maximum(np.linalg.norm(middle[f] - middle[g], axis=1), 1e-9), ends[twin]


def stretches(points, uv, tri):
    """The least and the most stretch of every triangle against the flat piece."""
    flat = np.stack([uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]], 2)
    worn = np.stack([points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]]], 2)
    s = np.linalg.svd(worn @ np.linalg.inv(flat), compute_uv=False)
    return s[:, 1], s[:, 0]


def measure(points, uv, tri, drawn=()):
    """Shares of the area of one piece: "creased" and "crushed". `drawn` are the points of fold lines, where a
    crease belongs."""
    edge = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
    area = np.abs(edge[0][:, 0] * edge[1][:, 1] - edge[0][:, 1] * edge[1][:, 0]) / 2
    f, g, bend, ends = creased(points, tri)
    wanted = np.isin(ends, np.asarray(list(drawn), int)).all(1)
    sharp = np.zeros(len(tri), bool)
    hit = (bend > 1 / TIGHT) & ~wanted
    sharp[f[hit]] = sharp[g[hit]] = True
    low, _ = stretches(points, uv, tri)
    over = low < CRUSHED
    return {
        "creased": round(float(area[sharp].sum() / area.sum()), 3),
        "crushed": round(float(area[over].sum() / area.sum()), 3),
        "too_long": round(float(1 - np.median(low[over])), 3) if over.any() else 0.0,
    }


def verdict(got, gathered, wide):
    """What a fitter would say of one piece, or None where it hangs as it should."""
    if gathered and wide < RUFFLE:
        return None
    if got["crushed"] > PUSHED:
        return f"有 {got['crushed']:.0%} 的布被挤短约 {got['too_long']:.0%}：这块比缝到的地方长，改短或收窄"
    if got["creased"] > (GATHERED if gathered else ROUGH):
        return f"有 {got['creased']:.0%} 是碎折：布太软就加 bend 或 fused，太宽就收窄，抽褶太多就减 spread"
    return None
