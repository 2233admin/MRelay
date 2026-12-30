# SPDX-License-Identifier: GPL-3.0-only
"""Hair as one surface that is cut from below, the way a modeler does it by hand. No bpy.

A cap runs through the flow lines from the parting to the hem. Side by side it is divided into locks, and every lock
keeps its own columns of faces from the root to the point. Above the cut two neighbours share their edge, so the head
stays one smooth sheet; below it each lock goes its own way, gets a belly, turns along a drawn path and forks. Rows are
spaced by length, not by share, so the squares keep one size over short and long hair alike. `flips` lifts small points
out of the finished sheet: they stay part of it.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .hair import _ease, _points, _unit, close, length, spline

LOCK = {"wide", "width", "faces", "path", "length", "fork", "tips", "lift", "belly", "taper", "name"}
TIP = {"share", "aside", "length", "lift"}
FLIP = {"lock", "at", "rows", "column", "faces", "long", "lift", "aside", "drop"}


class Cap:
    """The uncut surface: a smooth sheet across the flow lines, rows `step` apart along them."""

    def __init__(self, guides, step, rows):
        lines = [_points(g, f"第 {i} 条走向线", 3) for i, g in enumerate(guides)]
        self.long = np.array([length(spline(p, 97)) for p in lines])
        s = np.arange(rows + 1) * step
        out = []
        for p, long in zip(lines, self.long, strict=True):
            d = spline(p, 97)
            at = np.linspace(0, long, 97)
            row = np.stack([np.interp(s, at, d[:, c]) for c in range(3)], 1)
            past = np.maximum(s - long, 0)[:, None]
            out.append(row + _unit(d[-1] - d[-7]) * past)
        self.g = np.stack(out)  # guides, rows, xyz
        self.slope = np.gradient(self.g, axis=0, edge_order=2 if len(out) > 2 else 1)

    def at(self, u):
        """The flow line at place `u`, counted in guides."""
        k = int(np.clip(np.floor(u), 0, len(self.g) - 2))
        t = u - k
        return (
            self.g[k] * (1 + 2 * t) * (1 - t) ** 2
            + self.slope[k] * t * (1 - t) ** 2
            + self.g[k + 1] * t * t * (3 - 2 * t)
            - self.slope[k + 1] * t * t * (1 - t)
        )

    def reach(self, u):
        return float(np.interp(u, np.arange(len(self.long)), self.long))


def _frame(curve, first, out):
    """Across and up along a ribbon's middle, carried without twist; `first` is across at the start, `out` is up."""
    way = _unit(np.gradient(curve, axis=0))
    across = np.empty_like(curve)
    across[0] = _unit(first - way[0] * (way[0] @ first))
    for i in range(1, len(curve)):
        across[i] = _unit(across[i - 1] - way[i] * (way[i] @ across[i - 1]))
    up = np.cross(across, way)
    return across, up * (1 if up[0] @ out >= 0 else -1)


def _ribbon(surface, path, start, step, end):
    """The middle line below the cut: on along the surface at first, then over into the drawn path."""
    if path is None:
        count = max(4, round((end - start * step) / step))
        return surface[start : start + count + 1]
    p = spline(_points(path, "发尾的走向", 3), 193)
    near = int(np.argmin(np.linalg.norm(p[:150] - surface[start], axis=1)))
    p = p[near:]
    long = length(p) * end
    count = max(4, round(long / step))
    p = spline(p, 193)
    p = np.stack(
        [np.interp(np.linspace(0, end, count + 1), np.linspace(0, 1, 193), p[:, c]) for c in range(3)], 1
    )
    k = np.arange(count + 1)
    at = np.minimum(start + k * long / count / step, len(surface) - 1)  # as far along as the path is
    on = np.stack([np.interp(at, np.arange(len(surface)), surface[:, c]) for c in range(3)], 1)
    t = _ease(k / min(8, 0.6 * count))[:, None]
    return on * (1 - t) + p * t


def build(
    guides,
    sections,
    *,
    center,
    step=0.16,
    thickness=0.05,
    belly=0.16,
    depth=0.05,
    taper=2.2,
    crease=0.5,
    parting=False,
    flips=(),
):
    """One closed sheet. Returns verts, quads, {edge: crease}, the lock of every outer face, and measures.

    `sections`: [{"name": the color group, "guides": [first, last], "locks": [...], "cuts": [...]}] from left to right; together they cover the
    guides. A lock is {"width": share of its section, "faces": 2, "path": line of its own from the cut to the point,
    "wide": width there, "length": share, "fork": where it parts, "tips": [{"share", "aside", "length", "lift"}],
    "lift", "belly"}. `parting` sews the root line onto itself: its left half meets its right half. `flips` are
    small points lifted out of the sheet, see `_flip`. "cuts" gives for every lock the share of the flow line where its LEFT edge comes free, 1 for never.
    """
    center = np.asarray(center, float)
    locks, edges_u, cuts, groups = [], [], [], []
    for number, section in enumerate(sections):
        a, b = section["guides"]
        share = np.array([float(k.get("width", 1)) for k in section["locks"]])
        cum = np.concatenate([[0], np.cumsum(share / share.sum())])
        if len(section["cuts"]) != len(share):
            raise ValueError(f"每束要一个 cuts：{len(share)} 束，现在 {len(section['cuts'])} 个")
        for i, k in enumerate(section["locks"]):
            if odd := set(k) - LOCK:
                raise ValueError(f"束里不认识的字段：{sorted(odd)}；可用 {sorted(LOCK)}")
            locks.append(k)
            groups.append(str(section.get("name", number + 1)))
            edges_u.append((a + (b - a) * cum[i], a + (b - a) * cum[i + 1]))
            cuts.append(float(section["cuts"][i]))
    n = len(locks)
    if any(abs(edges_u[i][1] - edges_u[i + 1][0]) > 1e-6 for i in range(n - 1)):
        raise ValueError("各段的 guides 要首尾相接")
    rows = int(max(length(np.asarray(g, float)) for g in guides) / step) + 24
    cap = Cap(guides, step, rows)
    if edges_u[0][0] < 0 or edges_u[-1][1] > len(guides) - 1:
        raise ValueError("guides 的编号超出走向线")
    row_of = [max(2, round(c * cap.reach(u[0]) / step)) for c, u in zip(cuts, edges_u, strict=True)]
    ends = [cap.reach(sum(u) / 2) * float(k.get("length", 1)) for k, u in zip(locks, edges_u, strict=True)]
    # The outer edges of the sheet are free from the root, but they only start to draw in with their neighbours.
    row_of = [*row_of, 0]
    row_of[0] = min(row_of[1], round(ends[0] / step) - 4) if n > 1 else round(0.6 * ends[0] / step)
    row_of[n] = min(row_of[n - 1], round(ends[-1] / step) - 4) if n > 1 else row_of[0]
    grids = []
    verts, faces, owner, index, top = [], [], [], {}, []  # `top`: the first rows of every column

    def add(p):
        verts.append(p)
        return len(verts) - 1

    for i, (lock, (ua, ub)) in enumerate(zip(locks, edges_u, strict=True)):
        m = int(lock.get("faces", 2))
        x = np.linspace(-1, 1, m + 1)
        left, right = row_of[i], row_of[i + 1]
        free, first = max(left, right), min(left, right)
        columns = [cap.at(u) for u in np.linspace(ua, ub, m + 1)]
        sheet = np.stack(columns, 1)  # rows, columns, xyz
        mid = cap.at((ua + ub) / 2)
        lift, full = float(lock.get("lift", 0)) * depth, float(lock.get("belly", belly))
        side = [0.0 if j in (0, n) else 1.0 for j in (i, i + 1)]
        body = []
        for r in range(free + 1):
            row = sheet[r].copy()
            across, down = row[-1] - row[0], mid[r + 1] - mid[max(r - 1, 0)]
            wide = np.linalg.norm(across)
            out = _unit(np.cross(across, down))
            if out @ (mid[r] - center) < 0 and r > 1:
                out = -out
            rise = _ease((r - first + 5) / max(free - first + 5, 5))
            row += out * (full * wide * rise * (1 - x**2))[:, None]
            for e, (cut, inward) in enumerate(((left, across), (right, -across))):
                if r > cut:
                    gone = _ease((r - cut) / 5)
                    near = np.clip(1 + x if e else 1 - x, 0, 2) / 2
                    row += near[:, None] * (inward * 0.05 * gone * side[e] + out * lift * gone)
            body.append(row)
        # Below the cut: a ribbon along its own middle line.
        start = body[-1]
        surface = mid.copy()
        surface[free:] += (start[0] + start[-1]) / 2 - mid[free]
        path = lock.get("path")
        # A path is drawn from the cut to the point; without one the lock stays on the surface to its own length.
        line = _ribbon(surface, path, free, step, float(lock.get("length", 1)) if path else ends[i])
        count = len(line) - 1
        across = start[-1] - start[0]
        out = _unit(np.cross(across, line[1] - line[0]))
        if out @ (start.mean(0) - center) < 0:
            out = -out
        side_way, up = _frame(line, across, out)
        t = np.arange(count + 1) / count
        begin = float(np.linalg.norm(across))
        width = begin + (float(lock.get("wide", begin)) - begin) * _ease(t / 0.45)
        tips = lock.get("tips") or [{}]
        if any(set(tip) - TIP for tip in tips) or len(tips) > m:
            raise ValueError(f"第 {i} 束：尖最多和格子数一样多（{m}），字段只有 {sorted(TIP)}")
        share = np.array([float(tip.get("share", 1)) for tip in tips])
        parts = np.concatenate([[0], np.round(np.cumsum(share / share.sum()) * m)]).astype(int)
        for j in range(1, len(parts)):  # at least one face a tip
            parts[j] = max(parts[j], parts[j - 1] + 1)
        parts = np.minimum(parts, m - (len(tips) - np.arange(len(parts))))
        fork = (
            count
            if len(tips) == 1
            else int(np.clip(round(float(lock.get("fork", 0.5)) * count), 1, count - 3))
        )
        sharp, one = float(lock.get("taper", taper)), len(tips) == 1

        def shape(k, lo, hi, tip, last, x=x, one=one, fork=fork, sharp=sharp):
            """One row of a tip: places across and heights, before it is laid on the ribbon."""
            place = x[lo : hi + 1]
            if one:
                s = k / last
                narrow = 1 - s**sharp * 0.94
                turn = float(tip.get("aside", 0)) * _ease(s) * s
                flat = place * narrow + turn
                bend = 1 - place**2
                size = narrow
            else:
                s = max(0.0, (k - fork) / (last - fork))
                own = _ease((k - fork) / 4)
                middle, half = (place[0] + place[-1]) / 2, (place[-1] - place[0]) / 2
                local = (place - middle) / half
                narrow = 1 - s**sharp * 0.94
                flat = (
                    middle
                    + local * half * narrow * (1 - 0.06 * own)
                    + float(tip.get("aside", 0)) * _ease(s) * s
                )
                bend = (1 - place**2) * (1 - own) + (
                    (1 - local**2) * half * 1.3 + (1 - middle**2) * 0.35
                ) * own
                size = 1 - (1 - narrow) * own
            return flat, bend * size, s

        base = (
            line[0]
            + side_way[0] * (x * width[0] / 2)[:, None]
            + up[0] * (full * width[0] * (1 - x**2))[:, None]
        )
        rest = start - base
        grid = {}
        for r, row in enumerate(body):
            for c in range(m + 1):
                if c == 0 and i and r <= left:
                    grid[r, c, 0] = grid[r, c, 1] = index[i - 1, r]
                else:
                    grid[r, c, 0] = grid[r, c, 1] = add(row[c])
            if r <= right:
                index[i, r] = grid[r, m, 0]
        top += [[grid[r, c, 0] for r in range(min(5, free))] for c in range(int(i > 0), m + 1)]
        lasts = []
        for j, tip in enumerate(tips):
            lo, hi = parts[j], parts[j + 1]
            last = (
                count
                if len(tips) == 1
                else int(np.clip(round(count * float(tip.get("length", 1))), fork + 3, count))
            )
            lasts.append(last)
            for k in range(1, last + 1):
                flat, bend, s = shape(k, lo, hi, tip, last)
                keep = 1 - _ease(k / min(6, count))
                high = (
                    full * width[k] * bend
                    + float(tip.get("lift", 0)) * depth * _ease(s * 1.5)
                    + lift * (1 - keep)
                )
                row = line[k] + side_way[k] * (flat * width[k] / 2)[:, None] + up[k] * high[:, None]
                row += rest[lo : hi + 1] * keep
                for c in range(lo, hi + 1):
                    if j and c == lo and k <= fork:
                        grid[free + k, c, 0] = grid[free + k, c, 1]  # still one with the tip before it
                        continue
                    v = add(row[c - lo])
                    if c == lo:
                        grid[free + k, c, 0] = v
                        if lo != hi and j == 0:
                            grid[free + k, c, 1] = v
                    if c == hi:
                        grid[free + k, c, 1] = v
                    if lo < c < hi:
                        grid[free + k, c, 0] = grid[free + k, c, 1] = v
        for j in range(len(tips)):
            lo, hi = parts[j], parts[j + 1]
            for r in range(free + lasts[j]):
                for c in range(lo, hi):
                    a, b = grid[r, c, 0], grid[r + 1, c, 0]
                    d, e = grid[r, c + 1, 1], grid[r + 1, c + 1, 1]
                    faces.append((a, b, e, d))
                    owner.append(i)
        grids.append((grid, m, free, lock.get("name")))
    p = np.array(verts)
    if parting:
        if len(top) % 2 == 0:
            raise ValueError(f"缝发缝要左右格子数一样多，现在一共 {len(top) - 1} 格")
        sewn = {}
        for one, two in zip(top[: len(top) // 2], top[::-1], strict=False):
            meet = (p[one[0]] + p[two[0]]) / 2
            for column in (one, two):
                shift = meet - p[column[0]]
                for r, v in enumerate(column):
                    p[v] += shift * (1 - r / len(column))
            sewn[two[0]] = one[0]
        faces = [tuple(sewn.get(v, v) for v in face) for face in faces]
        p = _settle(p, faces, top, step)
    for flip in flips:
        p, faces, owner = _flip(p, faces, owner, grids, flip, center)
    f = np.array([(*face, face[-1])[:4] for face in faces])  # a triangle counts its last corner twice
    flat = np.cross(p[f[:, 2]] - p[f[:, 0]], p[f[:, 3]] - p[f[:, 1]])
    normal = np.zeros_like(p)
    for k in range(4):
        np.add.at(normal, f[:, k], _unit(flat))
    normal = _unit(normal)
    if np.sum(normal * (p - center)) < 0:
        normal = -normal
    seen = {}
    for face in faces:
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            key = (min(a, b), max(a, b))
            seen[key] = seen.get(key, 0) + 1
    rim = {v for key, k in seen.items() if k == 1 for v in key}
    thick = np.full(len(p), thickness)
    thick[list(rim)] *= 0.35
    creases = {}
    closed = close(faces, len(p), creases, crease)
    quads = f[[len(face) == 4 for face in faces]]
    size = np.linalg.norm(p[quads] - p[np.roll(quads, -1, 1)], axis=2)
    measured = {
        "clumps": n,
        "groups": groups,
        "faces": len(faces),
        "square": round(float(np.median(np.maximum(size[:, 0] / size[:, 1], size[:, 1] / size[:, 0]))), 2),
        "cuts": [int(r) for r in row_of[1:n]],
    }
    both = np.vstack([p, p - normal * thick[:, None]])
    used = np.unique(np.concatenate([np.ravel(face) for face in closed]))
    number = np.zeros(len(both), int)
    number[used] = np.arange(len(used))
    closed = [tuple(int(number[v]) for v in face) for face in closed]
    creases = {(int(number[a]), int(number[b])): c for (a, b), c in creases.items()}
    return both[used], closed, creases, owner, measured


def _settle(p, faces, top, step):
    """Even out the crown: where the parting ends many columns meet, and the sheet would dent."""
    edges = np.unique(
        np.sort([(a, b) for f in faces for a, b in zip(f, (*f[1:], f[0]), strict=True)], axis=1), axis=0
    )
    free = np.zeros(len(p))
    gaps = [np.linalg.norm(p[a[1]] - p[b[1]]) / step for a, b in pairwise(top)]
    for column, gap in zip(top, np.minimum([gaps[0], *gaps], [*gaps, gaps[-1]]), strict=True):
        for r, v in enumerate(column):
            free[v] = max(free[v], 0.6 * (1 - r / len(column)) * float(np.clip(1.6 - 2 * gap, 0, 1)))
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(p)), 1)
    for _ in range(6):
        mean = np.zeros_like(p)
        np.add.at(mean, edges[:, 0], p[edges[:, 1]])
        np.add.at(mean, edges[:, 1], p[edges[:, 0]])
        p = p + (mean / count[:, None] - p) * free[:, None]
    return p


def _flip(p, faces, owner, grids, flip, center):
    """Lift one small point out of the sheet: the patch rises like a lid, runs out to a point, and is closed below.

    {"lock": name or number, "at": share of the way to the cut where its root line lies, "rows": 3 of the patch,
    "column": first face across, "faces": 2, "long": how far it runs past the patch, "lift", "aside" in widths,
    "drop": how much the point comes back down}. No other point of the sheet moves.
    """
    if odd := set(flip) - FLIP:
        raise ValueError(f"flips 里不认识的字段：{sorted(odd)}；可用 {sorted(FLIP)}")
    names = [g[3] for g in grids]
    i = names.index(flip["lock"]) if flip.get("lock") in names else flip.get("lock")
    if not isinstance(i, int) or not 0 <= i < len(grids):
        raise ValueError(f"flips 的 lock 要是束的名字或编号：{[n for n in names if n]}")
    grid, m, free, _ = grids[i]
    rows, lo, n = int(flip.get("rows", 3)), int(flip.get("column", 0)), int(flip.get("faces", 2))
    top = max(1, round(float(flip.get("at", 0.5)) * free))
    low = top + rows
    if n != 2 or lo < 0 or lo + n > m or low > free:
        raise ValueError(f"第 {i} 束：掀起的一块要宽 2 格，落在 0 到 {m} 列、第 {free} 排以上")
    at = [[grid[r, c, 0] for c in range(lo, lo + n + 1)] for r in range(top, low + 1)]
    patch = {(at[r][c], at[r + 1][c], at[r + 1][c + 1], at[r][c + 1]) for r in range(rows) for c in range(n)}
    keep = [k for k, face in enumerate(faces) if tuple(face) not in patch]
    if len(faces) - len(keep) != rows * n:
        raise ValueError(f"第 {i} 束：这一块已经掀过，或压在发缝上，换个位置")
    faces, owner = [faces[k] for k in keep], [owner[k] for k in keep]
    base = p[np.array(at)]  # rows, columns, xyz
    across = base[-1][-1] - base[-1][0]
    wide = float(np.linalg.norm(across))
    down = _unit(base[-1].mean(0) - base[0].mean(0))
    out = _unit(np.cross(across, down))
    out *= 1 if out @ (base[-1].mean(0) - center) >= 0 else -1
    lift, long = float(flip.get("lift", 0.5)) * wide, float(flip.get("long", 2.0)) * wide
    new = []

    def add(q):
        new.append(q)
        return len(p) + len(new) - 1

    lid = [at[0]]
    for r in range(1, rows + 1):
        rise = lift * (r / rows) ** 1.6
        lid.append([add(base[r][c] + out * rise * (1.0 if c == 1 else 0.7)) for c in range(3)])
    steps = 4
    tip, under = [lid[-1]], [at[-1]]
    middle = base[-1].mean(0) + out * lift * 0.8
    for k in range(1, steps + 1):
        t = k / steps
        c = middle + down * long * t + across * float(flip.get("aside", 0.0)) * t * t
        c = c + out * lift * (0.9 * t - float(flip.get("drop", 0.6)) * 1.5 * t * t)
        half, high = across / 2 * (1 - t**1.7 * 0.93), out * wide * 0.16 * (1 - t**2 * 0.9)
        left, right = add(c - half), add(c + half)
        tip.append([left, add(c + high), right])
        under.append([left, add(c - high) if k < steps else tip[-1][1], right])
    made = []
    for sheet, turn in ((lid, False), (tip, False), (under, True)):
        for one, two in pairwise(sheet):
            for c in range(2):
                face = (one[c], two[c], two[c + 1], one[c + 1])
                made.append(face[::-1] if turn else face)
    for c, turn in (
        (0, False),
        (2, True),
    ):  # the two sides under the lid, and the corner where the point sets on
        for r in range(rows):
            side = [at[r][c], at[r + 1][c], lid[r + 1][c], lid[r][c]]
            side = side[:3] if side[0] == side[3] else side
            made.append(tuple(side[::-1] if turn else side))
        corner = (at[-1][c], tip[1][c], lid[-1][c])
        made.append(corner[::-1] if turn else corner)
    return np.vstack([p, new]), faces + made, owner + [i] * len(made)
