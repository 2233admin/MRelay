# SPDX-License-Identifier: GPL-3.0-only
"""Find the locks in a mesh somebody modelled: every loose piece that is a net of rings, a tube or a strip, is one lock."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from . import TIP


def _pieces(count, faces):
    at = list(range(count))

    def top(a):
        while at[a] != a:
            at[a] = at[at[a]]
            a = at[a]
        return a

    for f in faces:
        for v in f[1:]:
            at[top(v)] = top(f[0])
    out = {}
    for i, f in enumerate(faces):
        out.setdefault(top(f[0]), []).append(i)
    return list(out.values())


def _loops(edges):
    """Closed walks along border edges, or nothing when they branch."""
    near = {}
    for a, b in edges:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    if any(len(v) != 2 for v in near.values()):
        return None
    out, left = [], set(near)
    while left:
        loop = [min(left)]
        left.discard(loop[0])
        while (step := next((v for v in near[loop[-1]] if v in left), None)) is not None:
            loop.append(step)
            left.discard(step)
        out.append(loop)
    return out


def _rings(first, faces, count):
    """Walk from one end to the other, ring by ring; `count` rings in all."""
    beside = {}
    for f in faces:
        for a, b in zip(f, (*f[1:], f[0]), strict=False):
            beside.setdefault(a, set()).add(b)
            beside.setdefault(b, set()).add(a)
    rings, seen = [first], set(first)
    while len(rings) < count:
        ring = []
        for v in rings[-1]:
            new = [q for q in beside[v] if q not in seen]
            if len(new) != 1:
                return None
            ring.append(new[0])
        if len(set(ring)) != len(ring):
            return None
        rings.append(ring)
        seen |= set(ring)
    return rings


def _net(faces, points):
    """(rings from the root down, is it a tube) of one piece, or why it is no lock."""
    if any(len(f) != 4 for f in faces):
        return None, "有不是四边的面"
    uses = {}
    for f in faces:
        for a, b in zip(f, (*f[1:], f[0]), strict=False):
            uses[tuple(sorted((a, b)))] = uses.get(tuple(sorted((a, b))), 0) + 1
    loops = _loops([e for e, n in uses.items() if n == 1])
    total = len({v for f in faces for v in f})
    if loops is None or not loops:
        return None, "发根和发尖要开口，发尖是整圈缩小，不要合并成一个点或封口"
    if len(loops) == 2:
        k = len(loops[0])
        if len(loops[1]) != k or k < 4 or total % k:
            return None, "两头的点数不一样"
        rings, tube = _rings(loops[0], faces, total // k), True
    elif len(loops) == 1:
        many = {}
        for f in faces:
            for v in f:
                many[v] = many.get(v, 0) + 1
        loop = loops[0]
        corner = [i for i, v in enumerate(loop) if many[v] == 1]
        if not corner and len(loop) >= 4 and total % len(loop) == 0:  # a tube closed at the root
            rings = _rings(loop, faces, total // len(loop))
            return ((rings[::-1], True), "") if rings else (None, "一圈一圈对不上")
        if len(corner) != 4:
            return None, "不是一条规整的长片，也不是一根规整的管"
        loop = loop[corner[0] :] + loop[: corner[0]]
        corner = [i - corner[0] for i in corner] + [len(loop)]
        sides = [(loop + loop[:1])[a : b + 1] for a, b in pairwise(corner)]
        length = [np.linalg.norm(np.diff(points[s], axis=0), axis=1).sum() for s in sides]
        short, long = sorted((length[0] + length[2], length[1] + length[3]))
        end = 0 if length[0] + length[2] < length[1] + length[3] else 1
        # a broad fringe is wider than it is long: then the ends are the sides one of which lies over the other
        drop = [abs(points[a].mean(0)[2] - points[b].mean(0)[2]) for a, b in (sides[::2], sides[1::2])]
        if long < 3 * short and drop[1 - end] > 2 * drop[end]:
            end = 1 - end
        rings, tube = _rings(sides[end], faces, total // len(sides[end])), False
    else:
        return None, "开口多于两个"
    if rings is None or sum(map(len, rings)) != total:
        return None, "一圈一圈对不上"
    size = [np.ptp(points[r], axis=0).max() for r in (rings[0], rings[-1])]
    # the tip is the narrow end; when both are alike, the lower one
    if size[0] < size[1] * 0.8 or (
        size[0] < size[1] * 1.25 and points[rings[0]].mean(0)[2] < points[rings[-1]].mean(0)[2]
    ):
        rings.reverse()
    return (rings, tube), ""


def recognise(points, faces, group, middle):
    """Points in head units. Gives the lock data of the mesh and [(piece, why not)] for pieces that are none."""
    points = np.asarray(points, float)
    pieces = _pieces(len(points), faces)
    meta = {"group": group, "name": [], "split": [], "lines": [], "face": [0] * len(faces)}
    at, tips, bad = np.zeros((len(points), 3), int), [], []
    if not pieces:
        bad.append((np.asarray(middle).tolist(), "里面一个面都没有"))
    dot = "·" if group[-1:].isdigit() else ""  # or lock 11 of 刘海 and lock 1 of 刘海1 would have one name
    for piece in pieces:
        net, why = _net([faces[i] for i in piece], points)
        if net is None:
            bad.append((points[list(faces[piece[0]])].mean(0).tolist(), why))
            continue
        rings, tube = net
        if tube:  # the outer half, from the edge over the ridge to the other edge
            k = len(rings[0])
            ring = points[rings[len(rings) // 2]]
            half = k // 2
            wide = [np.linalg.norm(ring[i] - ring[i + half]) for i in range(half)]
            a = int(np.argmax(wide))
            one, two = ([(a + s * i) % k for i in range(half + 1)] for s in (1, -1))
            far = [np.linalg.norm(ring[c].mean(0) - middle) for c in (one, two)]
            columns = one if far[0] >= far[1] else two
        else:
            columns = list(range(len(rings[0])))
        n = len(meta["name"])
        meta["name"].append(f"{group}{dot}{n + 1}")
        meta["split"].append((0, 0))
        meta["lines"].append([[r[c] for r in rings] for c in columns])
        for i in piece:
            meta["face"][i] = n
        for r, ring in enumerate(rings):
            at[ring, 2] = r
        if np.ptp(points[rings[-1]], axis=0).max() < TIP:
            tips += rings[-1]
    meta["at"] = at
    return tips, meta, bad
