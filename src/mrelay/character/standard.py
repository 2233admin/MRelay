# SPDX-License-Identifier: GPL-3.0-only
"""Compare the edge flow of a body with that of a finished game model: enough loops where it bends, clean everywhere."""

from __future__ import annotations

import numpy as np

# place: bone, how far along it, fewest points round the limb, fewest rows across the joint, how far to look.
# Rounded down from a finished game body of about 19 000 triangles.
PLACES = {
    "上臂": ("upper_arm.L", 0.5, 16, 2.5, 0.45),
    "肘": ("upper_arm.L", 1.0, 16, 3.5, 0.45),
    "手腕": ("forearm.L", 1.0, 16, 4.5, 0.45),
    "大腿": ("thigh.L", 0.5, 18, 3.5, 0.45),
    "膝": ("thigh.L", 1.0, 18, 5.0, 0.45),
    "脚踝": ("shin.L", 0.95, 18, 4.0, 0.45),
    "脖子": ("neck", 0.4, 20, 5.0, 0.9),
}
QUADS = 0.93
HAND = 550  # points beyond the wrist, one hand


def edges(faces):
    pairs = [(f[i], f[(i + 1) % len(f)]) for f in faces for i in range(len(f))]
    return np.unique(np.sort(np.array(pairs), axis=1), axis=0, return_counts=True)


def ring(points, pairs, centre, axis, reach):
    """Points round a limb where a plane cuts it, and its mean radius. Only the loop nearest the bone counts."""
    d = (points - centre) @ axis
    a, b = d[pairs[:, 0]], d[pairs[:, 1]]
    cut = a * b < 0
    t = a[cut] / (a[cut] - b[cut])
    q = points[pairs[cut, 0]] + (points[pairs[cut, 1]] - points[pairs[cut, 0]]) * t[:, None]
    far = np.linalg.norm(q - centre, axis=1)
    far = far[far < reach]
    return len(far), float(far.mean()) if len(far) else 0.0


def around(points, pairs, head, tail, where, reach):
    """Points round the limb at a place, and rows of points within one radius either side of it."""
    head, tail = np.array(head, float), np.array(tail, float)
    long = np.linalg.norm(tail - head)
    axis, centre = (tail - head) / long, head + (tail - head) * where
    # look slightly off the row so that the plane never runs through points
    count, size = ring(points, pairs, centre + axis * long * 1e-3, axis, reach * long)
    along = (points - centre) @ axis
    off = np.linalg.norm(points - centre - along[:, None] * axis, axis=1)
    near = (np.abs(along) < size) & (off < reach * long)
    return count, float(near.sum() / max(count, 1))


def shape(points, faces):
    pairs, uses = edges(faces)
    touch = np.bincount(pairs.ravel(), minlength=len(points))
    four = sum(len(f) == 4 for f in faces)
    return {
        "points": len(points),
        "faces": len(faces),
        "quads": 2 * four / (2 * four + len(faces) - four),
        "open_edges": int((uses == 1).sum()),
        "bad_edges": int((uses > 2).sum()),
        "poles": int((touch >= 6).sum()),
    }


def check(points, faces, bones):
    """Rows of place, what it has, what it needs, whether that is enough. `bones`: name to (head, tail)."""
    pairs, _ = edges(faces)
    rows = []
    for place, (bone, where, wide, many, reach) in PLACES.items():
        count, across = around(points, pairs, *bones[bone], where, reach)
        good = count >= wide and round(across, 1) >= many
        rows.append(
            {"place": place, "round": count, "rows": round(across, 1), "need": [wide, many], "ok": good}
        )
    hand = int((points[:, 0] > bones["forearm.L"][1][0]).sum())
    rows.append({"place": "手", "points": hand, "need": HAND, "ok": hand >= HAND})
    found = shape(points, faces)
    rows.append(
        {"place": "四边面", "share": round(found["quads"], 3), "need": QUADS, "ok": found["quads"] >= QUADS}
    )
    broken = found["open_edges"] + found["bad_edges"]
    rows.append({"place": "破口和坏边", "count": broken, "need": 0, "ok": broken == 0})
    return rows, found
