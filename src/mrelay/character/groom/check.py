# SPDX-License-Identifier: GPL-3.0-only
"""What is still wrong after the solve, measured on the subdivided faces themselves and not on the solver's own numbers."""

from __future__ import annotations

import numpy as np
from mathutils.bvhtree import BVHTree

from .guide import tree_of
from .solver import ROOT, Whole, strips, twist

DEEP = 0.01  # less than this is a touch, not a crossing (one pixel of the drawing)
FORK = 0.06  # next to the fork two locks still are one piece
ANGLE, WARP = 18.0, 0.01
WAYS = [[s * (k == n) for k in range(3)] for n in range(3) for s in (-1, 1)]


def _through(a, b):
    """How far one of the two faces of each pair sticks out through the other, at most."""
    out = []
    for p, q in ((a, b), (b, a)):
        normal = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
        s = ((p - q.mean(1)[:, None]) * normal[:, None]).sum(2)
        out.append(np.maximum(0, np.minimum(s.max(1), -s.min(1))))
    return np.minimum(*out)


def crossings(whole: Whole, fine, root=ROOT):
    """[(lock, other lock, faces of the one, faces of the other)], fine faces as rows of point numbers."""
    parts = []
    for ids, faces in whole.parts:
        p = fine[ids]
        parts.append((ids[faces], BVHTree.FromPolygons(p.tolist(), faces.tolist()), p.min(0), p.max(0)))
    mesh_of = [k for k, x in whole.meshes.items() for _ in x[5]["name"]]
    # as deep down the lock as the cage face it was cut from
    down = whole.face_down
    layer = [
        whole.layers.get(g, 2) or np.nan for g in whole.group
    ]  # the plates on the head only count as any other hair
    out = []
    for i, (fa, ta, la, ha) in enumerate(parts):
        for j in range(i):
            fb, tb, lb, hb = parts[j]
            if (la > hb).any() or (lb > ha).any():
                continue
            hit = np.array(ta.overlap(tb), int).reshape(-1, 2)
            if not len(hit):
                continue
            a, b = fa[hit[:, 0]], fb[hit[:, 1]]
            # a root may begin under other hair, but an inner lock may not come out through the middle of an outer one
            inside = np.nan_to_num(layer[i] - layer[j])
            mine = down[i][hit[:, 0]] if inside >= 0 else np.inf
            theirs = down[j][hit[:, 1]] if inside <= 0 else np.inf
            keep = np.minimum(mine, theirs) >= root
            if mesh_of[i] == mesh_of[j]:
                pa, pb = fine[a], fine[b]
                keep &= ~(np.abs(pa[:, :, None] - pb[:, None]).max(3) < 1e-5).any((1, 2))
                common = np.intersect1d(fa, fb)
                if len(common):
                    away = np.linalg.norm(pa.mean(1)[:, None] - fine[common][None], axis=2).min(1)
                    keep &= away > FORK
            keep &= _through(fine[a], fine[b]) > DEEP
            if keep.any():
                out.append((i, j, a[keep], b[keep]))
    return out


def _quads(x):
    """(numbers, corners) of the four-sided faces that may not be folded. The ends that are scaled down to a point do not
    count, nor do the plates on the head."""
    tips = set(x[4])
    at = [
        n for n, f in enumerate(x[1]) if len(f) == 4 and x[5]["lines"][x[5]["face"][n]] and not tips & set(f)
    ]
    return np.array(at, int), np.array([x[1][n] for n in at], int).reshape(-1, 4)


def _back(p, q):
    """Do the two halves of these faces look away from each other?"""
    a, b, c, d = (p[q[:, k]] for k in range(4))
    # over either diagonal: whichever way the face is cut in two for drawing, it would show its back
    one = (np.cross(b - a, c - a) * np.cross(c - a, d - a)).sum(1)
    two = (np.cross(c - b, d - b) * np.cross(d - b, a - b)).sum(1)
    return np.minimum(one, two) < 0


def folded(x, p):
    """Numbers of the four-sided faces that are folded over."""
    at, q = _quads(x)
    return at[_back(np.asarray(p, float), q)].tolist()


def unfold(x, p, most=0.06, rounds=30):
    """The points with folded faces laid flat, lock by lock: what is folded moves a little towards its neighbours again
    and again. A lock is only changed when that leaves it with fewer bad faces, twisted ones counted. Nothing goes further
    than `most`: a fold that needs more is a fault of the form, and that is for somebody who sees it."""
    start = np.array(p, float)
    at, q = _quads(x)
    owner = np.array(x[5]["face"])[at]
    strip = [(lock, f) for lock, _, f in strips(x)]
    whose, flat = np.array([w for w, _ in strip], int), np.array([f for _, f in strip], int).reshape(-1, 4)
    near = [set() for _ in start]
    for f in x[1]:
        for a, b in zip(f, (*f[1:], f[0]), strict=False):
            near[a].add(b)
            near[b].add(a)
    still = set(x[4])

    def twisted(p, rows):
        off, _, angle = twist(p, flat[rows])
        return (np.abs(off) > WARP) & (angle > ANGLE)

    out = start.copy()
    for lock in np.unique(owner[_back(start, q)]):
        p = out.copy()
        mine = q[owner == lock]
        inside = np.unique(mine)
        # its neighbours share points with it and may not pay for it
        touch, rows = np.isin(q, inside).any(1), np.isin(flat, inside).any(1)
        rows |= whose == lock

        def bad(p, touch=touch, rows=rows):
            return int(_back(p, q[touch]).sum()) + int(twisted(p, rows).sum())

        best, least = None, bad(p)
        for _ in range(rounds):
            wrong = _back(p, mine)
            if not wrong.any():
                break
            core = set(mine[wrong].ravel().tolist())
            move = {v: 0.5 for v in core} | {w: 0.2 for v in core for w in near[v] - core}
            new = p.copy()
            for v, share in move.items():
                if v not in still:
                    new[v] += share * (p[list(near[v])].mean(0) - p[v])
            off = new - start
            far = np.linalg.norm(off, axis=1, keepdims=True)
            p = start + off * np.minimum(1, most / np.maximum(far, 1e-12))
            if (many := bad(p)) < least:
                best, least = p, many
        if best is not None:
            out = best
    return out


def nothing(x):
    """For every face a point of it where an edge has no length, or None."""
    p, out = np.asarray(x[0], float), [None] * len(x[1])
    size = np.array([len(f) for f in x[1]], int)
    for k in np.unique(size):
        at = np.nonzero(size == k)[0]
        f = np.array([x[1][n] for n in at])
        far = np.linalg.norm(p[f] - p[np.roll(f, -1, axis=1)], axis=2)
        for i in np.nonzero(far.min(1) < 1e-5)[0]:
            out[at[i]] = int(f[i, far[i].argmin()])
    return out


def _inside(tree, points):
    """Do most of these points lie inside a skin? The nearest face says so first. Beside the edge of a skin that is open, at
    the neck or the shoulders, that may be wrong, so in most directions one has to look at a face from behind as well."""
    many = 0
    for p in points.tolist():
        c, normal, _, _ = tree.find_nearest(p)
        if c is None or sum((a - b) * n for a, b, n in zip(p, c, normal, strict=True)) >= 0:
            continue
        hits = [(tree.ray_cast(p, way), way) for way in WAYS]
        many += (
            sum(
                h[0] is not None and sum(a * b for a, b in zip(h[1], way, strict=True)) > 0 for h, way in hits
            )
            >= 4
        )
    return many * 2 > len(points)


def inspect(meshes, bodies, points=None, layers=None, over=()):
    """[{kind, lock, text, at}] for the hair as it stands."""
    if points is not None:
        meshes = {k: (points[k], *x[1:]) for k, x in meshes.items()}
    if not any(len(x[1]) for x in meshes.values()):
        return []
    whole = Whole(meshes, layers)
    fine = whole.up(whole.start)[: whole.fine]
    out = []
    for i, j, a, _b in crossings(whole, fine):
        at = fine[a].mean(1)
        at = at[np.argsort(at[:, 2])[len(at) // 2]]
        text = f"和{whole.names[j]}在高度 {at[2]:.2f} 交叉，{len(a)} 对面"
        out.append(
            {
                "kind": "发束互穿",
                "lock": whole.names[i],
                "other": whole.names[j],
                "text": text,
                "faces": len(a),
                "at": at.tolist(),
            }
        )
    from .over import upside_down

    for i, j, share, at in upside_down(whole, fine, over):
        text = f"该压在{whole.names[j]}上面，高度 {at[2]:.2f} 一带有 {share:.0%} 反而在下面"
        row = {"kind": "压反了", "lock": whole.names[i], "other": whole.names[j]}
        out.append(row | {"text": text, "at": at.tolist()})
    trees = [tree_of(*body) for body in bodies]
    for name, (ids, faces) in zip(whole.names, whole.parts, strict=False):
        tree = BVHTree.FromPolygons(fine[ids].tolist(), faces.tolist())
        for body in trees:
            hit = tree.overlap(body)
            if hit:
                at = fine[ids[faces[hit[len(hit) // 2][0]]]].mean(0)
                out.append(
                    {
                        "kind": "穿身体",
                        "lock": name,
                        "text": f"高度 {at[2]:.2f}，{len(hit)} 对面",
                        "faces": len(hit),
                        "at": at.tolist(),
                    }
                )
                continue
            # nothing crosses: it is all outside, or all of it is under the skin
            down = fine[ids[whole.fine_down[ids] > ROOT]]
            if len(down) and _inside(body, down[:: max(1, len(down) // 9)]):
                at = down.mean(0)
                row = {"kind": "穿身体", "lock": name, "faces": len(faces), "at": at.tolist()}
                out.append(row | {"text": f"整束都在皮肤里面，高度 {at[2]:.2f} 一带"})
    for x in meshes.values():
        faces = strips(x)
        if not faces:
            continue
        p = np.asarray(x[0], float)
        off, _, angle = twist(p, np.array([q for *_, q in faces]))
        for n in np.nonzero((np.abs(off) > WARP) & (angle > ANGLE))[0]:
            lock, column, q = faces[n]
            at = p[list(q)].mean(0)
            text = f"第 {column + 1} 列在高度 {at[2]:.2f} 拧了 {angle[n]:.0f} 度"
            out.append({"kind": "四边面拧了", "lock": x[5]["name"][lock], "text": text, "at": at.tolist()})
    for x in meshes.values():
        p = np.asarray(x[0], float)
        for n in folded(x, p):
            at = p[list(x[1][n])].mean(0)
            text = f"高度 {at[2]:.2f} 的一个面对折了"
            out.append(
                {"kind": "四边面折了", "lock": x[5]["name"][x[5]["face"][n]], "text": text, "at": at.tolist()}
            )
    for x in meshes.values():
        many = {}
        for a, own in zip(nothing(x), x[5]["face"], strict=False):
            if a is not None:
                many.setdefault(own, []).append(a)
        for own, spots in many.items():
            at = np.asarray(x[0], float)[spots[0]]
            text = f"高度 {at[2]:.2f} 有 {len(spots)} 个面的边长是零，布料会整个不动"
            out.append({"kind": "边长是零", "lock": x[5]["name"][own], "text": text, "at": at.tolist()})
    return out
