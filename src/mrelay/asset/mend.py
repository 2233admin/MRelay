# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""One side of a head made again from the other. Which point answers to which is read off the wires and not off the
places alone, so a side that was dented still finds its like.

The way of pairing comes from a program evolved by Gemini against heads hurt on purpose; the rest of that program
guessed what kind of hurt it met, took dents on both sides for a whole face moved, and is left out. Saying which kind it
is falls to whoever looks at the picture of `around.look`.

Points are in any unit; `far`, the distance from eye to chin, is the measure. The middle of the head is x = 0."""

from __future__ import annotations

import numpy as np

SIDES = ("左", "右")  # the character's own: its left is above 0 in x


def _neighbours(faces, count):
    out = [set() for _ in range(count)]
    for face in faces:
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            out[a].add(b)
            out[b].add(a)
    return out


def _nearest(points, targets, chunk=512):
    """(number of the nearest of `points`, how far) for each target."""
    near, gap = np.empty(len(targets), int), np.empty(len(targets))
    size = (points**2).sum(1)
    for s in range(0, len(targets), chunk):
        t = targets[s : s + chunk]
        away = (t**2).sum(1)[:, None] + size - 2 * t @ points.T
        near[s : s + chunk] = k = away.argmin(1)
        gap[s : s + chunk] = np.linalg.norm(points[k] - t, axis=1)
    return near, gap


def pairs(points, faces, far):
    """(for each point its like on the other side or -1, how far it is from lying there)."""
    points = np.asarray(points, float)
    over = points * [-1, 1, 1]
    near, gap = _nearest(points, over)
    sure = (gap < max(0.004 * far, 3 * np.median(gap))) & (near[near] == np.arange(len(points)))
    like = np.where(sure, near, -1)
    about = _neighbours(faces, len(points))
    todo = set(np.flatnonzero(like < 0).tolist())
    while todo:  # from the sure ones inwards: who stands next to the likes of all my neighbours?
        found = []
        for u in sorted(todo):
            known = [like[w] for w in about[u] if like[w] >= 0]
            if len(known) < 2:
                continue
            may = [c for c in set.intersection(*(about[w] for w in known)) if like[c] < 0]
            if may:
                found.append((u, min(may, key=lambda c: ((points[c] - over[u]) ** 2).sum())))
        before = len(todo)
        for u, c in found:
            if like[u] < 0 and like[c] < 0:
                like[u], like[c] = c, u
                todo -= {u, c}
        if len(todo) == before:
            break
    there = like >= 0
    off = np.full(len(points), np.nan)
    off[there] = np.linalg.norm(points[like[there]] - over[there], axis=1)
    return like, off


def rough(points, faces, where):
    """How unevenly the surface bends round the points of `where`: a dent has a rim, a good cheek none."""
    edges = np.unique(
        np.sort([(a, b) for f in faces for a, b in zip(f, (*f[1:], f[0]), strict=True)], 1), axis=0
    )
    a, b = edges.T
    lean, many = np.zeros_like(points), np.zeros(len(points))
    np.add.at(lean, a, points[a] - points[b])
    np.add.at(lean, b, points[b] - points[a])
    np.add.at(many, edges, 1)
    lean /= np.maximum(many, 1)[:, None]
    here = where[a] & where[b]
    return float(((lean[a] - lean[b])[here] ** 2).sum(1).mean()) if here.any() else 0.0


def uneven(points, faces, far, least=0.012):
    """(likes, which points lie otherwise than their likes) of a head wired the same on both sides."""
    like, off = pairs(points, faces, far)
    if (like >= 0).mean() < 0.9:
        raise ValueError("左右布线对不上，没法照一边补另一边：先让左右布线一样（asset.wires 会量）")
    where = np.nan_to_num(off) > least * far
    if not where.any():
        raise ValueError("左右本来就一样：毛病不在一边。两边都有的凹凸照灰模改点，整段的用 asset.push")
    if where.mean() > 0.5:
        raise ValueError("左右差的地方超过半个头：多半是头没摆正，先摆正再补")
    return like, where


def mended(points, faces, like, where, bad):
    """The points with the side `bad` made from the other one, and the ring round the spot too."""
    points = np.asarray(points, float)
    wide = where.copy()
    for face in faces:
        if where[list(face)].any():
            wide[list(face)] = True
    there = points[:, 0] > 0 if bad == "左" else points[:, 0] < 0
    use = np.flatnonzero(wide & there & (like >= 0) & (like != np.arange(len(points))))
    out = points.copy()
    out[use] = points[like[use]] * [-1, 1, 1]
    return out


def worse(points, faces, far, like, where, off=None):
    """Which side is the hurt one: "左", "右", or None where it cannot be told. `off` gives for points how far their
    outline is from the drawing; without it only the evenness of the surface speaks."""
    tried = {bad: mended(points, faces, like, where, bad) for bad in SIDES}
    if off is not None:
        gap = {bad: off(p) for bad, p in tried.items()}
        best, other = sorted(SIDES, key=gap.get)
        if gap[other] - gap[best] > 0.0015:
            return best
    wide = where.copy()
    wide[like[where & (like >= 0)]] = True
    bent = {bad: rough(p, faces, wide) for bad, p in tried.items()}
    best, other = sorted(SIDES, key=bent.get)
    return best if bent[best] < 0.9 * bent[other] else None
