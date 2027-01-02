# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Even wires: squares of about one size that a subdivision surface can smooth, not long slivers from top to bottom.

In a net of fours every edge has an opposite one across its face, and so on round the part: one *chord*, the
rungs of a ladder. A whole chord can be folded away or cut in two without leaving a single face of three, so the
net is made even chord by chord and the lines keep running the way the part runs."""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise

import numpy as np

LONG = 4.0  # a face this many times as long as wide is a sliver
PASS = {"middle": 2.0, "long": 0.15}  # what a net may have at most


def sides(points, faces):
    """How long every side of every face is: (faces, 4)."""
    q = np.asarray(points, float)[np.asarray(faces)]
    return np.linalg.norm(np.roll(q, -1, 1) - q, axis=2)


def read(points, faces):
    """What the net is like: how long the faces are against their width (the middle one, and how much
    of the surface is slivers; the thin rim of a flat lock hardly counts) and how much bigger one is than the next."""
    fours = np.array([f for f in faces if len(f) == 4])
    if not len(fours):
        return {
            "faces": len(faces),
            "other": len(faces),
            "middle": np.inf,
            "long": 1.0,
            "jump": np.inf,
            "even": False,
        }
    s = sides(points, fours)
    a, b = s[:, 0] + s[:, 2], s[:, 1] + s[:, 3]
    ratio = np.maximum(a, b) / np.maximum(np.minimum(a, b), 1e-9)
    size = np.sqrt(a * b) / 2
    across = defaultdict(list)
    for n, f in enumerate(fours):
        for i in range(4):
            across[tuple(sorted((int(f[i]), int(f[(i + 1) % 4]))))].append(n)
    pairs = np.array([p for p in across.values() if len(p) == 2]).reshape(-1, 2)
    jump = np.abs(np.log(size[pairs[:, 0]] / size[pairs[:, 1]])) if len(pairs) else np.zeros(1)
    out = {
        "faces": len(faces),
        "other": len(faces) - len(fours),
        "middle": float(np.median(ratio)),
        "long": float((a * b)[ratio > LONG].sum() / (a * b).sum()),
        "jump": float(np.exp(np.percentile(jump, 95))),
    }
    return {**out, "even": out["middle"] <= PASS["middle"] and out["long"] <= PASS["long"]}


def chords(faces):
    """(faces, 2): which chord the sides 0 and 2 of a face are rungs of, and which the sides 1 and 3."""
    faces = np.asarray(faces)
    number, edge = {}, np.empty((len(faces), 4), int)
    for n, f in enumerate(faces):
        for i in range(4):
            edge[n, i] = number.setdefault(tuple(sorted((int(f[i]), int(f[(i + 1) % 4])))), len(number))
    up = np.arange(len(number))

    def top(e):
        while up[e] != e:
            up[e] = up[up[e]]
            e = up[e]
        return e

    for row in edge:
        for i in (0, 1):
            up[top(row[i])] = top(row[i + 2])
    name = {}
    return np.array([[name.setdefault(top(r[i]), len(name)) for i in (0, 1)] for r in edge])


def wanted(points, faces, size, hold=0.15):
    """How many pieces every chord's rungs ought to be in for the faces to come out square and about `size` wide.
    Below one: the chord is not needed. `hold` weighs the size against the squareness."""
    at, s = chords(faces), sides(points, faces)
    ab = np.log(np.maximum(np.stack([s[:, 0] + s[:, 2], s[:, 1] + s[:, 3]], 1) / 2, 1e-9))
    n = at.max() + 1
    w = np.exp(ab.sum(1))
    w = w / w.mean() + 0.2
    m, r = np.eye(n) * 1e-9, np.zeros(n)
    (a, b), (x, y) = at.T, ab.T
    for i, j, v in ((a, a, w), (b, b, w), (a, b, -w), (b, a, -w), (a, a, hold * w), (b, b, hold * w)):
        np.add.at(m, (i, j), v)
    np.add.at(r, a, w * (x - y) + hold * w * (x - np.log(size)))
    np.add.at(r, b, w * (y - x) + hold * w * (y - np.log(size)))
    return at, np.exp(np.linalg.solve(m, r))


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def rims(points, faces, turn=40):
    """The edges where the net folds by more than `turn` degrees: the sides of a flat lock, the corners of a tube."""
    points, faces = np.asarray(points, float), np.asarray(faces)
    q = points[faces]
    flat = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    beside = defaultdict(list)
    for n, f in enumerate(faces.tolist()):
        for i in range(4):
            beside[_edge(f[i], f[(i + 1) % 4])].append(n)
    least = np.cos(np.radians(turn))
    return {e for e, of in beside.items() if len(of) != 2 or flat[of[0]] @ flat[of[1]] < least}


def fold(points, faces, at, chord, rim=(), sharp=None):
    """The net without that chord, its rungs drawn together, or None where it would suffer: a chord that meets
    itself, faces that would fall onto each other, two rims that would become one. A point on a rim stays on it."""
    faces, sharp, rim = np.asarray(faces), sharp or {}, set(rim) | set(sharp or ())
    mine = at == chord
    rungs = set()
    for n, i in zip(*np.nonzero(mine), strict=True):
        for k in (i, i + 2):
            rungs.add(_edge(int(faces[n, k]), int(faces[n, (k + 1) % 4])))
    ends = [p for r in rungs for p in r]
    if len(ends) != len(set(ends)):
        return None
    on = {p for e in rim for p in e}
    many = (
        np.bincount([p for e in rim for p in e], minlength=len(points)) if rim else np.zeros(len(points), int)
    )
    to, moved = np.arange(len(points)), np.array(points, float)
    for a, b in rungs:
        if a in on and b in on:
            if (a, b) not in rim or (many[a] != 2 and many[b] != 2):
                return None
            corner = [p for p in (a, b) if many[p] != 2]  # where a rim ends or three meet: a tip
            at_ = points[corner[0]] if corner else (points[a] + points[b]) / 2
        else:
            at_ = points[a] if a in on else points[b] if b in on else (points[a] + points[b]) / 2
        to[b], moved[a] = a, at_
    left = to[faces[~mine.any(1)]]
    if not len(left) or any(len(set(f)) < 4 for f in left.tolist()):
        return None
    seen = defaultdict(int)
    for f in left.tolist():
        for i in range(4):
            seen[_edge(f[i], f[(i + 1) % 4])] += 1
    valence = np.bincount(left.ravel(), minlength=len(points))
    used = np.unique(left)
    if max(seen.values()) > 2 or valence[used].min() < 3 or valence.max() > 6:
        return None
    new = np.full(len(points), -1)
    new[used] = np.arange(len(used))
    hard = {}
    for (a, b), v in sharp.items():
        if (e := _edge(int(to[a]), int(to[b]))) in seen:
            hard[_edge(int(new[e[0]]), int(new[e[1]]))] = v
    return moved[used], new[left], hard


def split(points, faces, at, pieces, rim=(), sharp=None):
    """Every rung cut into as many pieces as its chord is to have; a face becomes a block of faces. The new points
    lie on a curve through the old ones, not on the straight way between them."""
    points, faces, sharp = np.asarray(points, float), np.asarray(faces), sharp or {}
    new, cut, beside, edges, hard = list(points), {}, defaultdict(set), defaultdict(set), {}
    rim = set(rim) | set(sharp)
    for n, f in enumerate(faces.tolist()):
        for i in range(4):
            e = _edge(f[i], f[(i + 1) % 4])
            beside[e].add(n)
            edges[f[i]].add(e)
            edges[f[(i + 1) % 4]].add(e)

    def leaving(a, b):
        """The direction of the line of edges a to b at a, as long as the edge."""
        way, e = points[b] - points[a], _edge(a, b)
        if e in rim:
            on = [o for o in edges[a] if o in rim and o != e]
        else:
            on = [o for o in edges[a] if o != e and not beside[o] & beside[e]] if len(edges[a]) == 4 else []
        if len(on) != 1:
            return way
        past = points[a] - points[sum(on[0]) - a]
        length, before = np.linalg.norm(way), np.linalg.norm(past)
        if past @ way < 0.3 * length * before:
            return way  # a corner
        along = way / length**2 + past / before**2  # the nearer neighbour counts for more
        return along / np.linalg.norm(along) * length

    def along(a, b, k):
        low, high = _edge(a, b)
        if (low, high) not in cut:
            p, q, u, v = points[low], points[high], leaving(low, high), -leaving(high, low)
            mid = []
            for t in np.arange(1, k) / k:
                mid.append(len(new))
                new.append((1 + 2 * t) * (1 - t) ** 2 * p + t * (1 - t) ** 2 * u)
                new[-1] += t * t * (3 - 2 * t) * q + t * t * (t - 1) * v
            cut[low, high] = mid
            if (low, high) in sharp:
                run = [low, *mid, high]
                hard.update({_edge(x, y): sharp[low, high] for x, y in pairwise(run)})
        mid = cut[low, high]
        return [a, *(mid if a == low else mid[::-1]), b]

    out = []
    for f, (c, d) in zip(faces.tolist(), at, strict=True):
        u, v = int(pieces[c]), int(pieces[d])
        low, right = along(f[0], f[1], u), along(f[1], f[2], v)
        high, left = along(f[3], f[2], u), along(f[0], f[3], v)
        grid, corner = [low], points[f]
        for j in range(1, v):
            row, t = [left[j]], j / v
            for i in range(1, u):
                s = i / u
                inside = (1 - t) * new[low[i]] + t * new[high[i]] + (1 - s) * new[left[j]] + s * new[right[j]]
                inside -= (1 - s) * ((1 - t) * corner[0] + t * corner[3])
                inside -= s * ((1 - t) * corner[1] + t * corner[2])
                row.append(len(new))
                new.append(inside)
            grid.append([*row, right[j]])
        grid.append(high)
        out += [
            [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]
            for j in range(v)
            for i in range(u)
        ]
    return np.array(new), np.array(out), hard


def evened(points, faces, size, sharp=None, most=400):
    """The same part with even wires: chords that crowd are folded away one at a time, the thinnest first, then
    the long faces are cut. The points should lie on the surface, as `limit` gives them, not on the cage around it.
    (points, faces, sharp)."""
    points, faces, sharp = np.asarray(points, float), np.asarray(faces), dict(sharp or {})
    for _ in range(most):
        at, want = wanted(points, faces, size)
        rim, less = rims(points, faces), None
        for chord in np.argsort(want):
            if want[chord] > 0.62:
                break
            if (less := fold(points, faces, at, chord, rim, sharp)) is not None:
                points, faces, sharp = less
                break
        if less is None:
            break
    at, want = wanted(points, faces, size)
    return split(points, faces, at, np.maximum(np.round(want), 1), rims(points, faces), sharp)


def limit(points, faces, sharp=None):
    """Where the points of a closed net end up on its subdivision surface (Catmull-Clark). `sharp` is {edge: how
    hard, 0 to 1}: along a hard line the surface follows the line, where three meet it stays at the point."""
    points, faces = np.asarray(points, float), np.asarray(faces)
    many = np.bincount(faces.ravel(), minlength=len(points))[:, None]
    beside, across = np.zeros_like(points), np.zeros_like(points)
    for i in range(4):  # each neighbour along an edge is met twice, once from either face
        np.add.at(beside, faces[:, i], (points[faces[:, (i + 1) % 4]] + points[faces[:, i - 1]]) / 2)
        np.add.at(across, faces[:, i], points[faces[:, (i + 2) % 4]])
    out = (many**2 * points + 4 * beside + across) / np.maximum(many * (many + 5), 1)
    along = defaultdict(list)
    for (a, b), hard in (sharp or {}).items():
        along[a].append((b, hard))
        along[b].append((a, hard))
    for p, to in along.items():
        if len(to) > 1:
            line = (4 * points[p] + points[to[0][0]] + points[to[1][0]]) / 6 if len(to) == 2 else points[p]
            hard = min(h for _, h in to)
            out[p] += hard * (line - out[p])
    return out


def laid(points, faces, onto, calm=3):
    """The points put onto the surface `onto` gives the nearest places of: straight out or in only, and together
    with their neighbours, since points that each go their own way to it ripple a thin lock."""
    q = points[faces]
    flat = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    out, many = np.zeros_like(points), np.maximum(np.bincount(faces.ravel(), minlength=len(points)), 1)
    for i in range(4):
        np.add.at(out, faces[:, i], flat)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    high = ((onto(points) - points) * out).sum(1)
    for _ in range(calm):
        total = np.zeros(len(points))
        for i in range(4):
            np.add.at(total, faces[:, i], (high[faces[:, (i + 1) % 4]] + high[faces[:, i - 1]]) / 2)
        high = (high + total / many) / 2
    return points + high[:, None] * out


def caged(points, faces, sharp=None, rounds=40):
    """The cage whose smooth surface goes through these points. Nothing slides, so no lock grows thin and no edge
    ripples."""
    cage = np.array(points, float)
    for _ in range(rounds):
        cage += points - limit(cage, faces, sharp)
    return cage
