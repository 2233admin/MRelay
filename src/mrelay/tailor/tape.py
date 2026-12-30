# SPDX-License-Identifier: GPL-3.0-only
"""A tape measure for a standing figure: girths of the trunk, neck, legs and arms. No bpy here."""

from __future__ import annotations

import numpy as np


def _hull(p):
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(points):
        out = []
        for q in points:
            while len(out) > 1:
                (ax, ay), (bx, by) = out[-2], out[-1]
                if (bx - ax) * (q[1] - ay) - (by - ay) * (q[0] - ax) > 0:
                    break
                out.pop()
            out.append((q[0], q[1]))
        return out[:-1]

    return np.array(half(p) + half(p[::-1]))


def section(points, triangles, start, along, near=None):
    """The cut across `along` through `start`: its loops as (points in the plane, middle), nearest first."""
    along = np.asarray(along, float) / np.linalg.norm(along)
    u = np.cross(along, (0.0, 1.0, 0.0) if abs(along[1]) < 0.9 else (1.0, 0.0, 0.0))
    u /= np.linalg.norm(u)
    w = np.cross(along, u)
    d = (points - start) @ along
    d = np.where(np.abs(d) < 1e-7, 1e-7, d)
    side = d[triangles] > 0
    cut = triangles[side.any(1) & ~side.all(1)]
    if not len(cut):
        return []
    ends, place = [], {}
    for t in cut:
        pair = []
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if (d[a] > 0) != (d[b] > 0):
                key = (min(a, b), max(a, b))
                if key not in place:
                    s = d[key[0]] / (d[key[0]] - d[key[1]])
                    place[key] = points[key[0]] + s * (points[key[1]] - points[key[0]])
                pair.append(key)
        ends.append(pair)
    root = {k: k for k in place}

    def top(k):
        while root[k] != k:
            root[k] = root[root[k]]
            k = root[k]
        return k

    for a, b in ends:
        root[top(a)] = top(b)
    loops = {}
    for k, p in place.items():
        loops.setdefault(top(k), []).append(p)
    found = []
    for p in loops.values():
        p = np.array(p) - start
        flat = np.c_[p @ u, p @ w]
        if len(flat) > 5:
            found.append((flat, (flat.min(0) + flat.max(0)) / 2, start + p.mean(0)))
    aim = np.zeros(2) if near is None else np.array([(near - start) @ u, (near - start) @ w])
    return sorted(found, key=lambda f: np.linalg.norm(f[1] - aim))


LIMBS = {
    "arm": np.arange(0.04, 0.25, 0.01),
    "leg": np.arange(0.05, 0.43, 0.02),
    "nec": np.arange(0.835, 0.875, 0.005),
}  # of the figure's height, from where the axis starts


def bends(points, triangles, guides):
    """The guides with, for neck, arms and legs, how far their real middle runs from the straight axis."""
    out = dict(guides)
    high = float(points[:, 2].max())
    for axis, (start, along) in guides.items():
        limb = LIMBS.get(axis[:3])
        if limb is None:
            continue
        start, along = np.asarray(start, float), np.asarray(along, float)
        along = along / np.linalg.norm(along)
        seen, last, middle = [], start + limb[len(limb) // 2] * high * along, start
        half = len(limb) // 2
        order = [*range(half, len(limb)), *range(half - 1, -1, -1)]  # from the middle to both ends
        for k in order:
            if k == half - 1:
                last = middle
            loops = section(points, triangles, start + limb[k] * high * along, along, last)
            if not loops or np.ptp(loops[0][0], axis=0).max() > 0.13 * high:
                continue  # the cut runs into the trunk or both legs
            last = loops[0][2]
            if k == half:
                middle = last
            at = start + limb[k] * high * along
            seen.append([limb[k] * high, *(last - at - ((last - at) @ along) * along)])
        if len(seen) > 2:
            line = np.array(sorted(seen))
            wide = np.pad(line[:, 1:], ((2, 2), (0, 0)), mode="edge")
            line[:, 1:] = sum(wide[k : k + len(line)] for k in range(5)) / 5  # a limb has no corners
            out[axis] = [start.tolist(), along.tolist(), line.tolist()]
    return out


def girth(points, triangles, start, along):
    """As a tape goes round: over hollows, not into them. None where there is nothing."""
    loops = section(points, triangles, np.asarray(start, float), along)
    if not loops:
        return None
    ring = _hull(loops[0][0])
    return float(np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1).sum())


def measure(points, triangles, guides):
    """Named girths in metres and where they are: heights, and for arms the distance from the shoulder."""
    high = float(points[:, 2].max() - points[:, 2].min())
    foot = float(points[:, 2].min())

    def row(axis, places):
        start, along = (np.asarray(v, float) for v in guides[axis][:2])
        along = along / np.linalg.norm(along)
        got = [(float(s), girth(points, triangles, start + s * along, along)) for s in places]
        return [(s, g) for s, g in got if g]

    trunk = row("body", foot + np.arange(0.46, 0.80, 0.01) * high)
    waist = min((r for r in trunk if 0.58 < (r[0] - foot) / high < 0.68), key=lambda r: r[1])
    hip = max((r for r in trunk if r[0] < waist[0]), key=lambda r: r[1])
    # above the armpit the arms hang on and the girth jumps
    bust = max(
        (r for r in trunk if waist[0] < r[0] < foot + 0.755 * high and r[1] < 1.9 * waist[1]),
        key=lambda r: r[1],
    )
    out = {
        "height": round(high, 3),
        "waist": waist, "hip": hip, "bust": bust,
        "trunk": trunk[:: 2],
        "neck": min(row("neck", foot + np.arange(0.80, 0.88, 0.01) * high), key=lambda r: r[1]),
    }  # fmt: skip
    for axis in guides:
        if axis.startswith("arm"):
            out[axis] = row(axis, np.arange(0.06, 0.56, 0.05))
        elif axis.startswith("leg"):
            out[axis] = row(axis, foot + np.arange(0.10, 0.44, 0.04) * high)
    return {k: _short(v) for k, v in out.items()}


def _short(v):
    if isinstance(v, (list, tuple)):
        return [_short(x) for x in v]
    return round(v, 3)
