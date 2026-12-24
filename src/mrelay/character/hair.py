# SPDX-License-Identifier: GPL-3.0-only
"""Hair as a few large figure pieces: draw the edge lines first, the lines span one closed quad mesh. No bpy.

A piece is a sheet of N clumps between N + 1 lines. Neighbours share their line from the root to the notch; below the
notch each clump keeps its own two edges down to its tip. So the piece stays one mesh, like a cast figure part.
"""

from __future__ import annotations

import numpy as np

COLUMNS = np.array([0, 0.16, 0.34, 0.5, 0.66, 0.84, 1])
RIDGE = np.array([0, 0.72, 1.0, 1.0, 1.0, 0.72, 0])
N = len(COLUMNS)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _points(value, label, least=2):
    p = np.asarray(value, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < least or not np.isfinite(p).all():
        raise ValueError(f"{label} 至少 {least} 个 [x, y, z] 点")
    return p


def length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def spline(points, count, before=None):
    """`count` even samples of a centripetal Catmull-Rom curve; `before` keeps the tangent across a join."""
    head = 2 * points[0] - points[1] if before is None else before
    p = np.vstack([head, points, 2 * points[-1] - points[-2]])
    gaps = np.maximum(np.linalg.norm(np.diff(p, axis=0), axis=1), 1e-6) ** 0.5
    k = np.concatenate([[0], np.cumsum(gaps)])
    dense = [points[:1]]
    for i in range(1, len(p) - 2):
        t = np.linspace(k[i], k[i + 1], 25)[1:, None]

        def mix(a, b, lo, hi, t=t):
            return ((hi - t) * a + (t - lo) * b) / (hi - lo)

        a = [mix(p[j], p[j + 1], k[j], k[j + 1]) for j in (i - 1, i, i + 1)]
        b = [mix(a[0], a[1], k[i - 1], k[i + 1]), mix(a[1], a[2], k[i], k[i + 2])]
        dense.append(mix(b[0], b[1], k[i], k[i + 1]))
    d = np.vstack(dense)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))])
    want = np.linspace(0, s[-1], count)
    return np.stack([np.interp(want, s, d[:, c]) for c in range(d.shape[1])], axis=1)


def close(faces, count, creases, edge):
    """Add the inner skin (vertex i + count under vertex i) and the walls along every open edge."""
    used = {}
    for face in faces:
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            used.setdefault(tuple(sorted((a, b))), []).append((a, b))
    skin = [tuple(v + count for v in reversed(face)) for face in faces]
    walls = []
    for key, sides in used.items():
        if len(sides) == 1:
            a, b = sides[0]
            walls.append((b, a, a + count, b + count))
            creases[key] = creases[tuple(sorted((a + count, b + count)))] = edge
    return [*faces, *skin, *walls]


def outlines(lines, clumps, rows):
    """Both edges of every clump, `rows` + 1 points each, and the row where every line splits."""
    lines = [_points(line, f"第 {i} 条边线") for i, line in enumerate(lines)]
    if len(lines) != len(clumps) + 1 or not clumps:
        raise ValueError(f"{len(clumps)} 束要 {len(clumps) + 1} 条边线，现在是 {len(lines)} 条")
    lower = []
    for i, c in enumerate(clumps):
        tip = _points([c["tip"]], f"第 {i} 束的发尖", 1)
        sides = [
            np.vstack([_points(c[s], f"第 {i} 束 {s}", 1), tip]) if c.get(s) else tip
            for s in ("left", "right")
        ]
        lower.append([np.vstack([lines[i + k][-1:], side]) for k, side in enumerate(sides)])
    split = []
    for i, line in enumerate(lines):
        below = [length(lower[c][k]) for c, k in ((i - 1, 1), (i, 0)) if 0 <= c < len(clumps)]
        share = length(line) / (length(line) + sum(below) / len(below))
        split.append(int(np.clip(round(rows * share), 2, rows - 2)))
    upper = [spline(line, r + 1) for line, r in zip(lines, split, strict=True)]
    edges = []
    for i, pair in enumerate(lower):
        both = [
            np.vstack([upper[i + k], spline(side, rows - split[i + k] + 1, before=lines[i + k][-2])[1:]])
            for k, side in enumerate(pair)
        ]
        across = _unit(both[1][-3] - both[0][-3])
        blunt = 0.06 * np.linalg.norm(both[1][-3] - both[0][-3])
        both[0][-1] -= across * blunt
        both[1][-1] += across * blunt
        edges.append(both)
    return edges, split


def piece(lines, clumps, *, center, rows=16, ridge=0.22, carve=0.35, sink=0.1, thickness=0.1):
    """Returns verts, quads, {edge: crease} and the measured shape."""
    center = np.asarray(center, float)
    edges, split = outlines(lines, clumps, rows)

    def polar(p):
        out = p - center
        out[..., 2] = np.maximum(out[..., 2], 0)
        return out

    outer, inner, index, creases = [], [], {}, {}
    for i, (left, right) in enumerate(edges):
        a, b = polar(left.copy()), polar(right.copy())
        width = np.linalg.norm(right - left, axis=1)
        if width[: rows - 1].min() < 1e-5:
            raise ValueError(f"第 {i} 束两条边在中途重合")
        cut, puff = clumps[i].get("carve", carve), clumps[i].get("ridge", ridge)
        fade = np.sin(np.pi * np.clip(np.linspace(0.04, 1, rows + 1), 0, 1)) ** 0.5
        for r in range(rows + 1):
            for c, u in enumerate(COLUMNS):
                flat = left[r] * (1 - u) + right[r] * u
                way = _unit(a[r] * (1 - u) + b[r] * u)
                radius = np.linalg.norm(a[r]) * (1 - u) + np.linalg.norm(b[r]) * u
                arc = radius - np.linalg.norm(a[r] * (1 - u) + b[r] * u)
                edge = c in (0, N - 1)
                line = i + (c == N - 1)
                shared = edge and r <= split[line] and 0 < line < len(edges)
                if shared and c == 0:
                    index[i, r, c] = index[i - 1, r, N - 1]
                    continue
                lift = arc + width[r] * puff * (RIDGE[c] - (cut * fade[r] if c == N // 2 else 0))
                if shared:
                    lift -= sink * width[r] * min(1.0, (split[line] - r) / 2)
                thick = min(thickness, 0.45 * width[r]) * (0.4 if edge else 1.0)
                index[i, r, c] = len(outer)
                outer.append(flat + way * lift)
                inner.append(flat + way * (min(lift, arc) - thick))
    faces = []
    for i in range(len(edges)):
        for r in range(rows):
            for c in range(N - 1):
                faces.append((index[i, r, c], index[i, r + 1, c], index[i, r + 1, c + 1], index[i, r, c + 1]))
            for c, value in ((0, 0.5), (N - 1, 0.5), (N // 2, 0.3 if carve else 0.0)):
                if value:
                    creases[tuple(sorted((index[i, r, c], index[i, r + 1, c])))] = (
                        value if cut or c != N // 2 else 0
                    )
    faces = close(faces, len(outer), creases, 0.5)
    widths = np.array(
        [np.linalg.norm(r[: rows * 2 // 3] - s[: rows * 2 // 3], axis=1).max() for s, r in edges]
    )
    total = [length(np.vstack([e[0]])) for e in edges]
    measured = {
        "clumps": len(edges),
        "width": [round(float(w), 3) for w in widths],
        "width_spread": round(float(widths.std() / widths.mean()), 3),
        "notch_depth": [round(1 - s / rows, 2) for s in split[1:-1]],
        "length": [round(t, 3) for t in total],
    }
    return np.array(outer + inner), faces, creases, measured, edges


def restyle(style, *, length=1.0, volume=1.0, curl=0.0, uneven=0.0, seed=0):
    """The same edge lines, longer, fuller, curlier or less regular; pieces keep sharing their lines."""
    cx, cy, _ = style["center"]
    pivot = style["pivot"]
    low = min(p[2] for s in _sheets(style) for c in s["clumps"] for p in [c["tip"]])

    def move(p):
        x, y, z = p
        drop = max(0.0, pivot - z) / (pivot - low)
        grow = 1 + (volume - 1) * min(1.0, max(0.0, (7.0 - z) / 1.5))
        turn = curl * drop**2 * (1 if x >= cx else -1)
        dx, dy = (x - cx) * grow, (y - cy) * grow
        z = z if z >= pivot else pivot - (pivot - z) * length
        return [cx + dx * np.cos(turn) - dy * np.sin(turn), cy + dx * np.sin(turn) + dy * np.cos(turn), z]

    rng = np.random.default_rng(seed)

    def sheet(s):
        clumps = []
        for c in s["clumps"]:
            tip = np.array(c["tip"], float)
            shift = rng.normal(0, 1, 3) * uneven * np.array([0.10, 0.06, 0.16])
            count = max(len(c.get("left", ())), len(c.get("right", ())), 1)
            side = {
                k: [
                    move(np.array(p) + shift * (i + 1) / (count + 1) * 0.6)
                    for i, p in enumerate(c.get(k, ()))
                ]
                for k in ("left", "right")
            }
            clumps.append({**c, **side, "tip": move(tip + shift)})
        return {"lines": [[move(p) for p in line] for line in s["lines"]], "clumps": clumps}

    out = {}
    for name, spec in style["pieces"].items():
        shape = {k: v for k, v in spec.items() if k not in ("sheets", "lines", "clumps")}
        sheets = [sheet(s) for s in spec.get("sheets", [spec])]
        out[name] = {**shape, "sheets": sheets}
    return out


def _sheets(style):
    return [s for spec in style["pieces"].values() for s in spec.get("sheets", [spec])]
