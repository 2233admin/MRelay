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
    "arm": np.arange(0.04, 0.285, 0.01),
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


def sizes(points, triangles, guides, got):
    """What a pattern maker writes on the card, in metres, for "size" of a pattern."""
    foot = float(points[:, 2].min())
    high = float(points[:, 2].max()) - foot
    waist, hip = got["waist"][0], got["hip"][0]
    nape = foot + 0.853 * high  # the seventh neck bone
    back = []
    for z in np.linspace(waist, nape, 24):
        back.append((z, _reach(points, z)))
    ends = _taut(np.array(back))
    # from the neck where the shoulder begins, over the bust and down to the waist
    side = 0.045 * high
    top = float(
        points[(np.abs(points[:, 0] - side) < 0.006 * high) & (points[:, 2] < nape + 0.03 * high), 2].max()
    )
    ahead = [(z, _reach(points, z, side, -1.0)) for z in np.linspace(waist, top, 30)]
    near = np.abs(points[:, 2] - got["bust"][0]) < 0.012 * high
    front = points[near & (points[:, 0] > 0.02 * high) & (points[:, 0] < 0.09 * high)]
    peak = front[front[:, 1].argmin()]
    out = {
        "bust": got["bust"][1], "waist": got["waist"][1], "hip": got["hip"][1],
        "back length": ends, "front length": _taut(np.array(ahead)), "waist height": waist, "hip depth":
        waist - hip,
        "bust points": 2 * abs(float(peak[0])), "bust drop": nape - got["bust"][0],
    }  # fmt: skip
    middle = (_reach(points, waist) - _reach(points, waist, way=-1.0)) / 2
    below = [g for z, g in got["trunk"] if got["bust"][0] - 0.05 * high < z < got["bust"][0] - 0.035 * high]
    if below:
        out["under bust"] = min(below)
    out["front bust"] = _in_front(points, triangles, got["bust"][0], middle)
    if "arm L" in guides:
        start, along = (np.asarray(v, float) for v in guides["arm L"][:2])
        along = along / np.linalg.norm(along)
        # across the shoulders where the arms begin, less the round of the arm on either side
        level = np.abs(points[np.abs(points[:, 2] - start[2]) < 0.006 * high, 0]).max(initial=0.0)
        if level < 0.17 * high:  # else the arms are held out level, and there is no telling
            out["back width"] = 2 * (level - 0.025 * high)
        run = [
            (s, girth(points, triangles, start + s * along, along))
            for s in np.arange(0.05, 0.36, 0.01) * high
        ]
        run = [(s, g) for s, g in run if g and g > 0.065 * high]  # thinner than that is a finger
        last = [r for r in run if 0.24 * high < r[0] < 0.33 * high] or run
        at, wrist = min(last, key=lambda r: r[1])
        out |= {
            "arm length": _round_the_elbow(guides["arm L"], at) - 0.012 * high,
            "wrist": wrist,
            "upper arm": max(g for s, g in run if s < 0.13 * high),
        }
    head = [girth(points, triangles, (0, 0, foot + k * high), (0, 0, 1)) for k in np.arange(0.92, 0.97, 0.01)]
    out["head"] = max((g for g in head if g), default=0.56)
    return {k: _short(float(v)) for k, v in out.items()}


def _round_the_elbow(guide, at):
    """The way along the middle of a bent arm to the distance `at` on its axis."""
    if len(guide) < 3:
        return at
    bent = np.asarray(guide[2], float)
    t = np.linspace(0, at, 40)
    line = np.c_[[t, *(np.interp(t, bent[:, 0], bent[:, k]) for k in (1, 2, 3))]].T
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def _in_front(points, triangles, z, side):
    """How much of the girth at this height lies in front of the side line, straight up from the
    middle of the waist: the side seam belongs there, and a full bust has more than half in front."""
    ring = section(points, triangles, np.array((0.0, side, z)), np.array((0.0, 0.0, 1.0)))[0][0]
    ring = _hull(ring * (1, -1))  # the cut has the front above
    after = np.roll(ring, -1, axis=0)
    a, b = np.minimum(ring[:, 1], after[:, 1]), np.maximum(ring[:, 1], after[:, 1])
    part = np.where(b <= 0, 1.0, np.where(a >= 0, 0.0, -a / np.maximum(b - a, 1e-12)))
    return float((np.linalg.norm(after - ring, axis=1) * part).sum())


def _reach(points, z, x=0.0, way=1.0):
    """How far the body reaches back (or with -1 forwards) at this height, on the line down from `x`."""
    near = points[
        (np.abs(points[:, 2] - z) < 0.015)
        & (points[:, 0] > x - 0.03)
        & (points[:, 0] < x + 0.05 * (x > 0) + 0.03 * (x <= 0))
    ]
    return float((way * near[:, 1]).max()) if len(near) else 0.0


def _taut(line):
    """The length of a tape laid over (height, depth) points: over the hollows."""
    out = []
    for q in line:
        while len(out) > 1 and np.cross(np.r_[out[-1] - out[-2], 0], np.r_[q - out[-2], 0])[2] > 0:
            out.pop()
        out.append(q)
    return float(np.linalg.norm(np.diff(out, axis=0), axis=1).sum())


def _short(v):
    if isinstance(v, (list, tuple)):
        return [_short(x) for x in v]
    return round(v, 3)
