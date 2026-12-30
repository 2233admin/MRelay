# SPDX-License-Identifier: GPL-3.0-only
"""One flat piece as a triangle mesh: even triangles, a vertex row on every edge and inner sewing line."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from mathutils.geometry import delaunay_2d_cdt


def spaced(curve, cells):
    """Points along a curve: so many cells alike, or at the given shares of its length."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    at = d[-1] * (np.linspace(0, 1, cells + 1) if np.isscalar(cells) else np.asarray(cells))
    return np.c_[np.interp(at, d, curve[:, 0]), np.interp(at, d, curve[:, 1])]


def _cells(curve, h):
    return max(2, round(float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()) / h))


def _inside(points, ring):
    a, b = ring, np.roll(ring, -1, axis=0)
    x, y = points[:, :1], points[:, 1:]
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return (crosses & (x < at)).sum(1) % 2 == 1


def _off(points, a, b):
    """The distance of each point from the nearest of the segments a - b."""
    e = b - a
    t = np.clip(((points[:, None] - a) * e).sum(2) / (e * e).sum(1), 0, 1)
    return np.linalg.norm(points[:, None] - a - t[..., None] * e, axis=2).min(1)


def _areas(uv, tri):
    a, b, c = (uv[tri[:, k]] for k in range(3))
    return ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2


def drawn_in(uv, tri, curves, reach, open_=0.35):
    """The points of a piece drawn back from the edges given, those within `reach` of one: the edge itself by
    `open_` of that, the others less, so nothing passes anything. A corner between two gives way less."""
    flat, uv = uv, uv.copy()
    for curve in curves:  # counter-clockwise outlines: inside is on the left
        a, b = curve[:-1], curve[1:]
        e = b - a
        t = np.clip(((uv[:, None] - a) * e).sum(2) / (e * e).sum(1), 0, 1)
        off = np.linalg.norm(uv[:, None] - a - t[..., None] * e, axis=2)
        k = off.argmin(1)
        inward = np.c_[-e[k, 1], e[k, 0]] / np.linalg.norm(e[k], axis=1)[:, None]
        off = off.min(1)
        deep = min(
            reach, 0.45 * float(off.max())
        )  # a narrow strip gives way less, but its ends as much as any
        by = np.clip(1 - off / deep, 0, 1) * open_ * deep
        uv += by[:, None] * inward
    way, whole = uv - flat, _areas(flat, tri)
    for _ in range(12):
        tight = _areas(flat + way, tri) < 0.4 * whole
        if not tight.any():
            return flat + way
        way[np.unique(tri[tight])] *= 0.6
    return flat


def _no_slivers(uv, tri, h):
    """Three points of one straight edge can come out as a triangle of no area. Its long side is given to the
    triangle behind it instead: abc + cad -> abd + bcd."""
    area = np.abs(_areas(uv, tri))
    gone = np.zeros(len(tri), bool)
    for k in np.flatnonzero(area < 0.01 * h * h):
        t = tri[k]
        side = max(range(3), key=lambda i: np.linalg.norm(uv[t[i]] - uv[t[i - 1]]))
        a, c, b = t[side], t[side - 1], t[(side + 1) % 3]  # the flat side runs c -> a, b lies on it
        behind = np.flatnonzero((tri == a).any(1) & (tri == c).any(1) & ~gone)
        behind = behind[behind != k]
        if not len(behind):
            gone[k] = True
            continue
        d = next(v for v in tri[behind[0]] if v not in (a, c))
        tri[k], tri[behind[0]] = (a, b, d), (b, c, d)
    return tri[~gone]


def mesh(edges, lines, h, at=None):
    """Points (n, 2), triangles counter-clockwise, for every edge and line its vertices in order. "at" gives
    the places of the points on an edge, from Pattern.places, where they are not simply `h` apart."""
    runs, ring = {}, []
    for name, curve in edges:
        start = len(ring)
        ring += list(spaced(curve, (at or {}).get(name, _cells(curve, h)))[:-1])
        runs[name] = list(range(start, len(ring) + 1))
    n = len(ring)
    for run in runs.values():
        run[-1] %= n
    fixed, tied = list(ring), [(i, (i + 1) % n) for i in range(n)]
    for name, curve in lines:
        run = []
        for p in spaced(curve, _cells(curve, h)):
            off = np.linalg.norm(np.array(fixed) - p, axis=1)
            near = int(off.argmin())
            if off[near] < 0.25 * h:
                run.append(near)
            else:
                run.append(len(fixed))
                fixed.append(p)
        if len(set(run)) != len(run):
            raise ValueError(f"缝线 {name} 比网格还短，把这块的 mesh 调小")
        runs[name] = run
        tied += list(pairwise(run))
    fixed, ends, ring = np.array(fixed), np.array(tied), np.array(ring)
    low, high = ring.min(0), ring.max(0)
    rise = h * math.sqrt(3) / 2
    i, j = np.meshgrid(
        np.arange(math.ceil((high[0] - low[0]) / h) + 2), np.arange((high[1] - low[1]) // rise + 1)
    )
    fill = np.c_[(low[0] + (i - 0.5 * (j % 2)) * h).ravel(), (low[1] + j * rise).ravel()]
    fill = fill[_inside(fill, ring)]
    if len(fill):
        fill = fill[_off(fill, fixed[ends[:, 0]], fixed[ends[:, 1]]) > 0.55 * h]
    points = np.vstack([fixed, fill])
    for turn in range(6):  # triangulate, then move every free point to the middle of its neighbours
        got = delaunay_2d_cdt([tuple(p) for p in points], tied, [], 1, 1e-7)
        uv, tri = np.array([tuple(p) for p in got[0]]), np.array(got[2])
        if len(uv) != len(points):
            raise ValueError("外轮廓自己相交，或有两条线穿过同一处")
        if turn == 5:
            break
        pairs = np.unique(
            np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0
        )
        pairs = np.vstack([pairs, pairs[:, ::-1]])
        total = np.zeros_like(uv)
        np.add.at(total, pairs[:, 0], uv[pairs[:, 1]])
        points = uv.copy()
        count = np.maximum(np.bincount(pairs[:, 0], minlength=len(uv)), 1)
        points[len(fixed) :] = (total / count[:, None])[len(fixed) :]
    a, b = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
    back = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
    tri[back] = tri[back][:, ::-1]
    return uv, _no_slivers(uv, tri, h), runs
