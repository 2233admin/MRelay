# SPDX-License-Identifier: GPL-3.0-only
"""Hair the way figure and game modelers build it: a few large pieces, whole at the root and broken up at the end. No bpy.

`panel` is the main tool: two or more flow lines give the form, group sizes say how the end parts. `plate` is the same
piece before any cut, to judge the big form. `lock` is a single J-shaped end or loose strand set onto a piece. All of
them give a low-poly cage of quads, two faces across each lock; subdivision only comes on top at the very end.
"""

from __future__ import annotations

import numpy as np

COLUMNS = np.array([0, 0.5, 1])  # an edge, the ridge, an edge
RIDGE = np.array([0, 1.0, 0])
LOW = np.array([1.0, 0.14, 0])  # the lock that lies under dips slowly toward the seam
STEP = np.array([1.0, 0, 0])  # the one on top ends in a step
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


def hug(line, nearest, low, high, until=1.0):
    """Lay a flow line on the head: down to share `until` it stands no nearer than `low` and no farther than `high`.

    `nearest(point)` gives the closest point of the head and the way out of it there. Below `until` the line lets go
    softly. This is what keeps a side fringe from standing off like the peak of a cap.
    """
    p = np.array(line, float)
    share = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    share /= max(share[-1], 1e-9)
    for i, s in enumerate(share):
        hold = 1 - float(_ease((s - until) / max(0.25, 1 - until))) if s > until else 1.0
        spot, out = nearest(p[i])
        off = float((p[i] - spot) @ out)
        p[i] += (spot + np.asarray(out) * np.clip(off, low, high) - p[i]) * hold
    return p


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


def _ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def plate(guides, *, center, rows=12, across=2, thickness=0.06):
    """The first pass of a piece: one uncut low-poly plate through the flow lines. Only its outline and volume count."""
    g = np.stack([spline(_points(x, f"第 {i} 条走向线"), rows + 1) for i, x in enumerate(guides)])
    where = np.arange(len(g), dtype=float)
    slope = np.gradient(g, where, axis=0, edge_order=2 if len(g) > 2 else 1)
    cols = []
    for u in np.linspace(0, len(g) - 1, (len(g) - 1) * across + 1):
        k = min(int(u), len(g) - 2)
        t = u - k
        cols.append(
            g[k] * (1 + 2 * t) * (1 - t) ** 2
            + slope[k] * t * (1 - t) ** 2
            + g[k + 1] * t * t * (3 - 2 * t)
            - slope[k + 1] * t * t * (1 - t)
        )
    p = np.stack(cols, axis=1)  # rows, columns, xyz
    normal = _unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
    if np.sum(normal * (p - np.asarray(center, float))) < 0:
        normal = -normal
    n = p.shape[1]
    faces = [
        (r * n + c, (r + 1) * n + c, (r + 1) * n + c + 1, r * n + c + 1)
        for r in range(rows)
        for c in range(n - 1)
    ]
    creases = {}
    faces = close(faces, rows * n + n, creases, 0.5)
    verts = np.vstack([p.reshape(-1, 3), (p - normal * thickness).reshape(-1, 3)])
    measured = {"clumps": 1, "length": [round(length(p[:, 0]), 3), round(length(p[:, -1]), 3)]}
    return verts, faces, creases, measured, [(p[:, 0], p[:, -1])]


def rhythm(groups, *, deep=0.55, shallow=0.8, uneven=0.5, flick=0.0, lean=0.0, seed=0):
    """Uneven tips for `panel` from group sizes: [3, 4, 3] is three branches with three, four and three points.

    Branches part at `deep` (share of the length), the points of one branch only at `shallow`. In a branch one tip is
    wide and long, its neighbours are slimmer and shorter. `flick` turns the tips away from the panel's middle, `lean` turns
    them all to one side: above 0 toward the last guide.
    """
    rng = np.random.default_rng(seed)
    total = sum(groups)
    tips, splits = [], []
    for g, size in enumerate(groups):
        lead = int(rng.integers(0, size)) if size < 3 else 1 + int(rng.integers(0, size - 2))
        for k in range(size):
            far = abs(k - lead) / max(size - 1, 1)
            wide = 1 - uneven * (0.25 + 0.75 * far) * rng.uniform(0.45, 1.0) if k != lead else 1.0
            reach = (
                1 - uneven * (0.05 + 0.13 * far) * rng.uniform(0.5, 1.2)
                if k != lead
                else 1 - 0.05 * uneven * rng.uniform()
            )
            place = (len(tips) + 0.5) / total * 2 - 1
            aside = (
                lean
                + flick * place
                + 0.35 * abs(flick) * (k - lead) / size
                + 0.12 * uneven * rng.uniform(-1, 1)
            )
            tips.append(
                {
                    "width": max(0.42, float(wide)),
                    "length": float(reach),
                    "flick": float(aside),
                    "lift": float(0.5 * ((k + g) % 2) - 0.2),
                }
            )
            if k + 1 < size:
                splits.append(float(shallow + 0.08 * uneven * rng.uniform(-1, 1)))
        if g + 1 < len(groups):
            splits.append(float(deep + 0.12 * uneven * rng.uniform(-1, 1)))
    return tips, splits


def panel(guides, tips, splits, *, at=None, seams=None, taper=1.7, lift=0.05, curl=0.0, depth=0.04, fade=0.3):
    """One large piece, whole at the root and broken up at the end, as a sheet for `piece`.

    `guides` are two or more flow lines from the root to the hem, left to right; the surface runs smoothly through them.
    Every tip is {"width", "length", "flick", "lift"}: share of the panel, share of the guides' length, how many of its
    own widths the point turns aside, and how far it stands out. `splits` holds, for each pair of neighbours, where they
    part. A tip with a "path" follows that line, drawn off the picture, from where it is free of both neighbours: that is
    how an end gets its own swing and its own J. "wide" is its width there, else the width it has at the split.
    A seam shows a little (`fade`) before its split; `seams` {line number: [start, over]} makes a long one.
    """
    g = [spline(_points(x, f"第 {i} 条走向线"), 49) for i, x in enumerate(guides)]
    if len(g) < 2 or len(splits) != len(tips) - 1:
        raise ValueError(
            f"走向线至少两条；{len(tips)} 个尖要 {len(tips) - 1} 个分叉，现在是 {len(splits)} 个"
        )
    where = np.linspace(0, 1, len(g)) if at is None else np.asarray(at, float)
    g = np.stack(g)
    slope = np.gradient(g, where, axis=0, edge_order=2 if len(g) > 2 else 1)

    def surface(u, v):
        """A point at share u across and v down, past the sides and the hem too, and the way out of the surface."""

        def spot(u, v):
            r = np.clip(v, 0, 1) * 48
            i = min(int(r), 47)
            row = g[:, i] + (g[:, i + 1] - g[:, i]) * (r - i)
            m = slope[:, i] + (slope[:, i + 1] - slope[:, i]) * (r - i)
            q = min(max(u, 0), 1)
            k = int(np.clip(np.searchsorted(where, q) - 1, 0, len(where) - 2))
            h = where[k + 1] - where[k]
            t = (q - where[k]) / h
            p = (
                row[k] * (1 + 2 * t) * (1 - t) ** 2
                + m[k] * h * t * (1 - t) ** 2
                + row[k + 1] * t * t * (3 - 2 * t)
                - m[k + 1] * h * t * t * (1 - t)
            )
            if u != q:
                p = p + (u - q) * m[0 if u < 0 else -1]
            if v > 1:
                p = p + (g[:, 48] - g[:, 46]).mean(0) * 24 * (v - 1)
            return p

        across = spot(u + 0.01, v) - spot(u - 0.01, v)
        down = spot(u, v + 0.01) - spot(u, v - 0.01) if v > 0.01 else spot(u, 0.02) - spot(u, 0.0)
        return spot(u, v), _unit(np.cross(down, across))

    share = np.array([t.get("width", 1.0) for t in tips], float)
    cuts = np.concatenate([[0], np.cumsum(share / share.sum())])
    part = [None, *splits, None]
    ends = [float(t.get("length", 1.0)) for t in tips]
    # The outer sides of the panel start to narrow with the first tip, not at the root.
    part[0] = part[-1] = None
    part = [
        min(p, ends[max(i - 1, 0)] - 0.06, ends[min(i, len(tips) - 1)] - 0.06) if p is not None else None
        for i, p in enumerate(part)
    ]
    part[0], part[-1] = min(0.75, ends[0] - 0.12), min(0.75, ends[-1] - 0.12)
    lines = [
        [surface(u, v)[0].tolist() for v in np.linspace(0, p, 11)] for u, p in zip(cuts, part, strict=True)
    ]
    clumps = []
    for i, tip in enumerate(tips):
        lo, hi, end = cuts[i], cuts[i + 1], ends[i]
        point = (lo + hi) / 2 + tip.get("flick", 0.0) * (hi - lo)
        first = min(part[i], part[i + 1])

        def side(u0, start, point=point, end=end, first=first, tip=tip):
            out = []
            for t in np.linspace(0, 1, 9)[1:]:
                v = start + (end - start) * t
                mid = u0 + (point - u0) * t**taper
                p, n = surface(mid, v)
                k = _ease((v - first) / max(end - first, 1e-6))
                out.append((p + n * (lift * tip.get("lift", 0.0) * k - curl * k**2)).tolist())
            return out

        if tip.get("path"):
            free = max(part[i], part[i + 1])
            corners = [surface(u, free)[0] for u in (lo, hi)]
            follow = follow_path(*corners, surface((lo + hi) / 2, free)[1], tip, taper, lift)
            left, right = (
                [surface(u, v)[0].tolist() for v in np.linspace(start, free, 5)[1:] if free - start > 1e-6]
                + line
                for u, start, line in zip((lo, hi), (part[i], part[i + 1]), follow, strict=True)
            )
        else:
            left, right = side(lo, part[i]), side(hi, part[i + 1])
        clumps.append({"left": left[:-1], "right": right[:-1], "tip": left[-1]})
    marks = [[1.0, 0, 0.0] for _ in lines]
    for j in range(1, len(lines) - 1):
        start, over = (seams or {}).get(
            j, (None, 1 if tips[j].get("lift", 0) > tips[j - 1].get("lift", 0) else -1)
        )
        marks[j] = [
            max(0.0, 1 - fade / part[j]) if start is None else start,
            over,
            depth * (1.0 if start is None else 1.3),
        ]
    return {"lines": lines, "clumps": clumps, "seams": marks}


def follow_path(left, right, out, tip, taper, lift):
    """Both edges of an end that runs on from `left` and `right` along the tip's drawn path; the last point is shared."""
    c = spline(_points(tip["path"], "发尾的走向", 3), 49)
    t = np.linspace(0, 1, 49)
    root = (left + right) / 2
    # The drawn line need not start exactly where the piece parts; it is met within the first half.
    c = c + (root - c[0]) * (1 - _ease(t / 0.55))[:, None]
    way = _unit(np.gradient(c, axis=0))
    across = np.empty_like(c)
    across[0] = _unit(right - left)
    for i in range(1, len(c)):
        across[i] = _unit(across[i - 1] - way[i] * (way[i] @ across[i - 1]))
    up = np.cross(across, way)
    up *= 1 if up[0] @ out >= 0 else -1
    begin = float(np.linalg.norm(right - left))
    width = begin + (float(tip.get("wide", begin)) - begin) * _ease(t / 0.4)
    half = across * (width / 2 * (1 - t**taper))[:, None]
    c = c + up * (lift * tip.get("lift", 0.0) * _ease(t / 0.5))[:, None]
    rows = np.arange(4, 49, 4)
    return (c - half)[rows].tolist(), (c + half)[rows].tolist()


def lock(
    center, path, width, *, root=0.4, rise=0.3, taper=1.8, tips=1, fork=0.62, open=0.3, stagger=0.3, roll=0.0
):
    """One lock on its own center path from the root to the tip, as a sheet for `piece`.

    It starts `root` times its width, reaches the full width after `rise`, and from `fork` on splits into `tips` small
    ends of uneven size and length. `roll` tilts it about its path, so one edge lies over the neighbour.
    """
    c = spline(_points(path, "一束的走向", 3), 61)
    way = _unit(np.gradient(c, axis=0))
    s = np.linspace(0, 1, len(c))
    heart = np.stack([np.full(61, center[0]), np.full(61, center[1]), np.minimum(c[:, 2], center[2])], axis=1)
    side = np.cross(way, _unit(c - heart))
    across = np.zeros_like(c)
    first = side[0]
    if np.linalg.norm(first) < 1e-3:  # it starts straight away from the head: any direction across will do
        first = np.cross(way[0], np.eye(3)[np.argmin(np.abs(way[0]))])
    across[0] = _unit(first)
    for i in range(1, len(c)):
        a = across[i - 1] - way[i] * (way[i] @ across[i - 1])
        want = side[i] * (1 if side[i] @ a >= 0 else -1)
        across[i] = _unit(_unit(a) + 0.25 * want * (np.linalg.norm(side[i]) > 0.35))
    up = np.cross(across, way)
    up *= 1 if np.sum(up[:20] * (c - heart)[:20]) >= 0 else -1
    turn = np.radians(roll)
    across, up = across * np.cos(turn) + up * np.sin(turn), up * np.cos(turn) - across * np.sin(turn)
    span = width * (root + (1 - root) * _ease(s / rise))
    f = round(60 * (fork if tips > 1 else 0.5))
    share = np.array([1.0, 0.72, 0.86, 0.66][:tips])
    cuts = np.concatenate([[0], np.cumsum(share / share.sum())]) - 0.5
    rows = np.unique(np.linspace(0, f, 7).round().astype(int))
    lines = [(c[rows] + across[rows] * (span[rows] * u)[:, None]).tolist() for u in cuts]
    clumps = []
    for j in range(tips):
        end = 60 - round(stagger * (60 - f) * (0, 1, 0.45, 0.8)[j])
        at = np.unique(np.linspace(f, end, 8).round().astype(int))[1:]
        t = (at - f) / (end - f)
        mid = (cuts[j] + cuts[j + 1]) / 2 * span[f] * (1 - (1 - open) * t)
        half = (cuts[j + 1] - cuts[j]) / 2 * span[f] * (1 - t**taper)
        lift = 0.10 * span[f] * _ease(t) * (0, -1, 1, -1)[j]
        mid_line = c[at] + across[at] * mid[:, None] + up[at] * lift[:, None]
        reach = across[at] * half[:, None]
        clumps.append(
            {
                "left": (mid_line - reach)[:-1].tolist(),
                "right": (mid_line + reach)[:-1].tolist(),
                "tip": mid_line[-1].tolist(),
            }
        )
    return {"lines": lines, "clumps": clumps}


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


def _slopes(edges, split, rows):
    """Slope across at both edges of every clump, so the sheet is round over all its lines and not flat between them.

    Below a notch the neighbour is gone; there the slope returns to the clump's own width within a few rows.
    """
    n = len(edges)
    chord = [right - left for left, right in edges]
    size = [np.maximum(np.linalg.norm(c, axis=1), 1e-9)[:, None] for c in chord]
    out = [[None, None] for _ in edges]
    for k in range(1, n):
        a, b = k - 1, k
        mean = (chord[a] / size[a] * size[b] + chord[b] / size[b] * size[a]) / (size[a] + size[b])
        hold = 1 - _ease((np.arange(rows + 1) - split[k]) / max(3, rows // 5))[:, None]
        out[a][1] = chord[a] + (mean * size[a] - chord[a]) * hold
        out[b][0] = chord[b] + (mean * size[b] - chord[b]) * hold
    if n == 1:
        return [[chord[0], chord[0]]]
    out[0][0] = 2 * chord[0] - out[0][1]
    out[-1][1] = 2 * chord[-1] - out[-1][0]
    return out


def piece(lines, clumps, *, center, rows=16, ridge=0.22, sink=0.1, thickness=0.1, crest=0.0, seams=None):
    """Returns verts, quads, {edge: crease} and the measured shape.

    `crest` 0..1 is how sharp the ridge of each clump gets toward the tip.
    `seams` says for every line where its seam starts (share of the line), which side lies on top (-1 the clump before
    the line, 1 the one after, 0 neither) and how deep it is: [start, over, depth]. Without it every inner line is a
    groove of `sink` times the width.
    """
    if seams is not None and (len(seams) != len(lines) or any(len(x) != 3 for x in seams)):
        raise ValueError(f"seams 要给每条边线一项 [起点, 谁压谁, 深度]，共 {len(lines)} 项")
    center = np.asarray(center, float)
    edges, split = outlines(lines, clumps, rows)
    slopes = _slopes(edges, split, rows)
    outer, inner, index, creases, rise = [], [], {}, {}, {}
    for i, (left, right) in enumerate(edges):
        width = np.linalg.norm(right - left, axis=1)
        if width[: rows - 1].min() < 1e-5:
            raise ValueError(f"第 {i} 束两条边在中途重合")
        down = np.gradient((left + right) / 2, axis=0)
        sheet = []
        for u in COLUMNS:
            a, b = u * u * (3 - 2 * u), u * (1 - u)
            sheet.append(left * (1 - a) + right * a + slopes[i][0] * (b * (1 - u)) - slopes[i][1] * (b * u))
        sheet = np.stack(sheet, axis=1)
        grid = np.gradient(sheet, axis=1)
        grid[-1] = grid[-2] = (right - left)[None, -3]
        normal = _unit(np.cross(grid, down[:, None]))
        half = max(2, min(split[i], split[i + 1]))
        if np.sum(normal[1:half, N // 2] * (sheet[1:half, N // 2] - center)) < 0:
            normal = -normal
        # The root row depends only on its own points, so two sheets that share a root line can be welded there.
        sheet[0] = left[0] + (right[0] - left[0]) * COLUMNS[:, None]
        normal[0] = _unit(sheet[0] - center)
        inside = [k for k in (0, 1) if 0 < i + k < len(edges)]  # sides that have a neighbour
        for r in range(rows + 1):
            dip, grow = np.zeros(N), 1.0
            if seams is not None:
                grown = []
                for k in inside:
                    (start, over, depth), at = seams[i + k], split[i + k]
                    share = (r / at - start) / max(1 - start, 1e-6)
                    grown.append(float(_ease(share)))
                    gone = 1 - float(_ease((r - at) / max(3, rows // 6)))
                    profile = STEP if over == (1, -1)[k] else LOW
                    dip += depth * float(_ease(share * 2.5)) * gone * (profile[::-1] if k else profile)
                grow = min(grown, default=1.0)
            for c in range(N):
                k = int(c == N - 1)
                edge = c != N // 2
                shared = edge and k in inside and r <= split[i + k]
                rise[i, r, c] = grow
                if shared and seams is not None:
                    start = seams[i + k][0]
                    rise[i, r, c] = float(_ease((r / split[i + k] - start) / max(1 - start, 1e-6) * 2.5))
                if shared and c == 0:
                    index[i, r, c] = index[i - 1, r, N - 1]
                    continue
                lift = width[r] * grow * ridge * RIDGE[c] - dip[c]
                if shared and seams is None:
                    lift -= sink * width[r] * min(1.0, (split[i + k] - r) / 2)
                thick = min(thickness, 0.45 * width[r])
                if edge and not shared:
                    thick *= 0.4
                index[i, r, c] = len(outer)
                outer.append(sheet[r, c] + normal[r, c] * lift)
                inner.append(sheet[r, c] + normal[r, c] * (min(lift, 0) - thick))
    faces = []
    for i in range(len(edges)):
        for r in range(rows):
            for c in range(N - 1):
                faces.append((index[i, r, c], index[i, r + 1, c], index[i, r + 1, c + 1], index[i, r, c + 1]))
            for c, value in ((0, 0.5), (N - 1, 0.5), (N // 2, 0.55 * crest)):
                if value:
                    key = tuple(sorted((index[i, r, c], index[i, r + 1, c])))
                    creases[key] = value * rise[i, r, c]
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
    """The same flow lines, longer, fuller, curlier or less regular. `uneven` adds to how ragged each piece is cut."""
    if caged := [name for name, spec in style["pieces"].items() if "cage" in spec]:
        raise ValueError(f"{caged} 是手工捏的 cage，不能自动改长短；直接改它的 rows")
    cx, cy, _ = style["center"]
    pivot = style["pivot"]
    low = min(
        p[2]
        for spec in style["pieces"].values()
        for x in [*spec.get("panels", []), *([spec["shell"]] if "shell" in spec else [])]
        for g in x["guides"]
        for p in g
    )

    def move(p):
        x, y, z = p
        drop = max(0.0, pivot - z) / (pivot - low)
        grow = 1 + (volume - 1) * min(1.0, max(0.0, (7.0 - z) / 1.5))
        turn = curl * drop**2 * (1 if x >= cx else -1)
        dx, dy = (x - cx) * grow, (y - cy) * grow
        z = z if z >= pivot else pivot - (pivot - z) * length
        return [
            float(v)
            for v in (
                cx + dx * np.cos(turn) - dy * np.sin(turn),
                cy + dx * np.sin(turn) + dy * np.cos(turn),
                z,
            )
        ]

    out = {}
    for name, spec in style["pieces"].items():
        spec = dict(spec)
        if "panels" in spec:
            spec["panels"] = [
                {**p, "guides": [[move(q) for q in g] for g in p["guides"]]} for p in spec["panels"]
            ]
            for p in spec["panels"]:
                if any("path" in t for t in p.get("tips", [])):
                    p["tips"] = [
                        t | {"path": [move(q) for q in t["path"]]} if "path" in t else t for t in p["tips"]
                    ]
                if "groups" in p:
                    p["uneven"] = min(1.5, p.get("uneven", 0.5) + 0.4 * uneven)
                    p["seed"] = p.get("seed", 0) + seed
        if "shell" in spec:
            sheet = dict(spec["shell"])
            sheet["guides"] = [[move(q) for q in g] for g in sheet["guides"]]
            sheet["sections"] = [
                {
                    **s,
                    "locks": [
                        k | {"path": [move(q) for q in k["path"]]} if k.get("path") else k for k in s["locks"]
                    ],
                }
                for s in sheet["sections"]
            ]
            spec["shell"] = sheet
        if "locks" in spec:
            spec["locks"] = [{**k, "path": [move(q) for q in k["path"]]} for k in spec["locks"]]
        out[name] = spec
    return out
