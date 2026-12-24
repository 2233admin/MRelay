# SPDX-License-Identifier: GPL-3.0-only
"""A thin part on a surface (lash, brow): one flat quad net, points pulled out of its edges, then thickness. No bpy.

2D is the front view, [x, z]. The net runs between a top and a low line; a spur (a flick, the wing of a lash) is
extruded from edges the net already has, so the whole part stays one mesh.
"""

from __future__ import annotations

import itertools

import numpy as np


def along(line, at):
    """Points of a polyline at shares 0..1 of its length."""
    p = np.asarray(line, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    return np.stack([np.interp(np.asarray(at) * s[-1], s, p[:, c]) for c in (0, 1)], 1)


def share(line, point):
    """Where on the line, 0..1, the closest spot to the point is."""
    t = np.linspace(0, 1, 801)
    return float(t[np.argmin(((along(line, t) - point) ** 2).sum(1))])


def net(top, low, spurs=(), columns=14, rows=3):
    """Returns 2D points, quads, thickness share, how far each point is from the low line (0..1), and the tips."""
    if len(top) < 2 or len(low) < 2:
        raise ValueError("top 和 low 各至少 2 个 [x, z] 点")
    roots = []
    for s in spurs:
        if s["side"] not in ("top", "low"):
            raise ValueError("spur 的 side 是 top 或 low")
        line = top if s["side"] == "top" else low
        a, b = share(line, s["left"][0]), share(line, s["right"][0])
        if abs(a - b) < 1e-3:
            raise ValueError("spur 的左右两边在同一点，没有底边可以挤出")
        roots.append((a, b))
    fixed = sorted({round(x, 4) for pair in roots for x in pair} | {0.0, 1.0})
    if np.diff(fixed).min() < 0.015:
        raise ValueError("两个 spur 的底边太近，合用一条边线或移开")
    # Even columns between the roots: a narrow column next to a wide one shows as a fold.
    cuts = np.concatenate(
        [np.linspace(p, q, max(1, round((q - p) * columns)) + 1)[:-1] for p, q in itertools.pairwise(fixed)]
        + [[1.0]]
    )
    a, b = along(top, cuts), along(low, cuts)
    n = len(cuts)
    ends = np.clip(np.sin(np.pi * cuts), 0, 1) ** 0.5
    points, thick, height = [], [], []
    for r in range(rows + 1):
        t = r / rows
        points += list(a * (1 - t) + b * t)
        thick += list((0.15 + 0.85 * ends) * (0.75 + 0.25 * np.sin(np.pi * t)))
        height += [1 - t] * n
    quads = [
        (r * n + i, (r + 1) * n + i, (r + 1) * n + i + 1, r * n + i + 1)
        for r in range(rows)
        for i in range(n - 1)
    ]
    pins = [r * n + c for r in range(rows + 1) for c in (0, n - 1)]
    for s, (u, v) in zip(spurs, roots, strict=True):
        first, last = (int(np.argmin(np.abs(cuts - x))) for x in (u, v))
        turn = 1 if last > first else -1
        row = 0 if s["side"] == "top" else rows * n
        base = [row + i for i in range(first, last + turn, turn)]
        across = np.linspace(0, 1, len(base))[:, None]
        left, right = [*s["left"], s["tip"]], [*s["right"], s["tip"]]
        size = np.hypot(*(points[base[0]] - points[base[-1]]))
        body = [thick[i] for i in base]
        segments = int(s.get("cuts", 3))
        outward = (s["side"] == "top") == (turn > 0)
        for k in range(1, segments + 1):
            t = k / segments
            p, q = along(left, [t])[0], along(right, [t])[0]
            if k == segments:  # a narrow end instead of a point keeps it all quads
                way = (points[base[-1]] - points[base[0]]) * min(0.12, 0.006 / size)
                p, q = p - way / 2, q + way / 2
            new = list(range(len(points), len(points) + len(base)))
            points += list(p * (1 - across) + q * across)
            thick += [w * (1 - 0.8 * t) for w in body]
            height += [height[base[0]]] * len(base)
            for i in range(len(base) - 1):
                quad = (base[i], base[i + 1], new[i + 1], new[i])
                quads.append(quad if outward else quad[::-1])
            base = new
        pins += base
    return np.array(points), quads, np.array(thick), np.array(height), pins


def drape(quads, wanted, gap, pins, passes=300):
    """Depths of a sheet pulled taut over the surface: pinned at its tips, it bridges hollows and never goes behind.

    Front is -Y; NaN is where the ray missed.
    """
    beside = [set() for _ in range(len(wanted))]
    for q in quads:
        for a, b in zip(q, (*q[1:], q[0]), strict=True):
            beside[a].add(b)
            beside[b].add(a)
    known = ~np.isnan(wanted)
    if not known.any():
        raise ValueError("这片在头的正面投影里找不到表面")
    y = np.where(known, wanted, np.nanmean(wanted))
    limit = np.where(known, wanted, np.inf)
    held = np.zeros(len(wanted), bool)
    held[list(pins)] = True
    held &= known
    start = np.concatenate([[0], np.cumsum([len(n) for n in beside])[:-1]])
    flat = np.concatenate([sorted(n) for n in beside])
    size = np.array([len(n) for n in beside])

    def around(values):
        return np.add.reduceat(values[flat], start) / size

    for _ in range(passes):
        y = np.where(held, limit, np.minimum(around(y), limit))
    # A taut sheet kinks where it leaves an edge of the surface: ease forward around the kink, less toward the tips.
    free = np.where(held, 0.0, 1.0)
    for _ in range(3):
        free = np.where(held, 0.0, around(free))
    eased = np.minimum(y, np.minimum.reduceat(y[flat], start))
    for _ in range(6):
        eased = around(eased)
    y = np.minimum(y * (1 - free) + eased * free, limit)
    return y - gap


def thicken(points, quads, normals, thick, edge=0.6):
    """Extrude the net along its normals: outer skin, inner skin and walls, creased along the outline."""
    from .hair import close

    creases: dict = {}
    outer = points + normals * thick[:, None]
    return np.vstack([outer, points]), close(quads, len(points), creases, edge), creases
