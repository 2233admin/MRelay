# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Counts the fingers of a body. Going from the trunk outwards every finger is a peak; where two peaks meet is
where the fingers part. So a thumb that is a stump, or fingers that are one web, show as a number. numpy only."""

from __future__ import annotations

import heapq

import numpy as np

REACH = 0.18  # of the height: what lies this near to the tip, along the skin, is hand
NEAR = 0.06  # of the height: the tip is looked for this near to the outermost point
SPECK = 0.006  # of the height: lower peaks are corners of the mesh
SHORT = 0.25  # of the longest of the others: shorter peaks are no fingers


def _joined(points, triangles):
    """(points without doubles, edges): a seam in the mesh is not a gap in the hand."""
    _, first, at = np.unique(np.round(points, 6), axis=0, return_index=True, return_inverse=True)
    t = at.ravel()[np.asarray(triangles, int)]
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    return points[first], e[e[:, 0] != e[:, 1]]


def _neighbours(edges, size):
    a = np.concatenate([edges, edges[:, ::-1]])
    a = a[np.argsort(a[:, 0], kind="stable")]
    return np.split(a[:, 1], np.searchsorted(a[:, 0], np.arange(1, size)))


def _walked(points, near, start, most=np.inf):
    """How far every point is from `start`, along the edges."""
    far = np.full(len(points), np.inf)
    far[start] = 0
    heap = [(0.0, int(start))]
    while heap:
        d, i = heapq.heappop(heap)
        if d > far[i] or d > most:
            continue
        n = near[i]
        step = d + np.linalg.norm(points[n] - points[i], axis=1)
        for j, s in zip(n[step < far[n]], step[step < far[n]], strict=True):
            far[j] = s
            heapq.heappush(heap, (float(s), int(j)))
    return far


def _peaks(height, near, among):
    """[(how high above where it meets a higher one)] over the points `among`; the highest comes first and is
    measured from where the last of the others that count leaves it."""
    up, top, out = {}, {}, []

    def root(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i

    for i in among[np.argsort(-height[among])].tolist():
        up[i], top[i] = i, height[i]
        for j in near[i].tolist():
            if j not in up:
                continue
            a, b = root(i), root(j)
            if a == b:
                continue
            if top[a] < top[b]:
                a, b = b, a
            out.append((top[b] - height[i], height[i]))
            up[b] = a
    return max(top.values()), out


def fingers(points, triangles, side):
    """The lengths of the fingers of one hand, longest first, as parts of the height of the body. `side` is 1 for
    the hand at +x, -1 for the other. Arms have to stand off from the body a little."""
    p, edges = _joined(np.asarray(points, float), triangles)
    near = _neighbours(edges, len(p))
    low, tall = p[:, 2].min(), np.ptp(p[:, 2])
    across = (p[:, 0].min() + p[:, 0].max()) / 2  # a body need not stand at the origin
    middle = np.array([across, np.median(p[:, 1]), low + 0.55 * tall])
    far = _walked(p, near, np.argmin(np.linalg.norm(p - middle, axis=1)))
    body = np.isfinite(far)
    out = np.where(body & (p[:, 2] > low + 0.25 * tall), (p[:, 0] - across) * side, -np.inf)
    tip = out.argmax()
    close = (out > 0) & (np.linalg.norm(p - p[tip], axis=1) < NEAR * tall)
    tip = np.where(close, far, -1).argmax()
    hand = np.flatnonzero(_walked(p, near, tip, REACH * tall) <= REACH * tall)
    top, peaks = _peaks(np.where(body, far, 0), near, hand)
    peaks = [q for q in peaks if q[0] > SPECK * tall]
    longest = max((q[0] for q in peaks), default=0)
    peaks = [q for q in peaks if q[0] > SHORT * longest]
    last = max((q[1] for q in peaks), default=top)
    return sorted([float(q[0] / tall) for q in peaks] + [float((top - last) / tall)], reverse=True)
