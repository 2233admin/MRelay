# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Whether a lock of hair grows thin all the way down, or stays as wide as it is and ends like a finger. No bpy.

A drawn lock begins to narrow long before it ends. `read` walks back from every tip and says how many of the lock's own
widths it takes until the lock is nearly as wide as it gets: a finger needs one or two, drawn hair four and more."""

from __future__ import annotations

import heapq

import numpy as np

SLOW = 3.0  # widths of the lock a tip should take to come to its point
FULL = 0.8  # this much of its width counts as all of it
NEAR = 0.014  # two ends closer than this are one tip


def _roads(points, faces):
    roads = [{} for _ in points]
    for f in faces:
        for a, b in zip(f, np.roll(f, -1), strict=True):
            far = float(np.linalg.norm(points[a] - points[b]))
            roads[a][b] = roads[b][a] = far
    return roads


def _walk(roads, starts, far=np.inf):
    """How far every point is from the nearest start, along the net."""
    out, heap = np.full(len(roads), np.inf), [(0.0, int(s)) for s in starts]
    for _, s in heap:
        out[s] = 0
    while heap:
        d, a = heapq.heappop(heap)
        if d > out[a] or d > far:
            continue
        for b, step in roads[a].items():
            if d + step < out[b]:
                out[b] = d + step
                heapq.heappush(heap, (d + step, int(b)))
    return out


def _pieces(roads):
    seen, out = np.zeros(len(roads), bool), []
    for start in range(len(roads)):
        if seen[start] or not roads[start]:
            continue
        seen[start], heap = True, [start]
        for a in heap:
            for b in roads[a]:
                if not seen[b]:
                    seen[b] = True
                    heap.append(b)
        out.append(np.array(heap))
    return out


def _ends(points, roads, piece, near):
    """The points of a piece that are further from its root than all within `near` of them."""
    high = points[piece, 2]
    down = _walk(roads, piece[high >= high.max() - 0.06 * np.ptp(high)])
    left, out = set(piece[down[piece] > 2 * near].tolist()), []
    for a in sorted(left, key=lambda p: -down[p]):
        if a not in left:
            continue
        around = np.nonzero(_walk(roads, [a], near) <= near)[0]
        left.difference_update(around.tolist())
        if down[a] >= down[around].max():
            out.append(a)
    return out


def _wide(points, roads, tip, step, far):
    """The width of the lock at every step back from its tip."""
    down = _walk(roads, [tip], far)
    out = []
    for d in np.arange(step, far, step):
        band = points[(down > d - step) & (down <= d + step)]
        if len(band) < 3:
            out.append(out[-1] if out else 0.0)
            continue
        before = points[(down > d - 3 * step) & (down <= d - step)]
        ahead = band.mean(0) - (before.mean(0) if len(before) else points[tip])
        ahead /= max(np.linalg.norm(ahead), 1e-9)
        flat = band - band.mean(0)
        flat = flat - np.outer(flat @ ahead, ahead)
        over = np.ptp(flat @ np.linalg.svd(flat, full_matrices=False)[2][0])
        out.append(float(over))
    return np.array(out)


def read(points, faces, least=0.006):
    """One entry for every tip: where it is, how wide and long its lock is, and in how many widths it narrows.
    Locks thinner than `least` are single hairs and are left out."""
    points, faces = np.asarray(points, float), np.asarray(faces)
    roads = _roads(points, faces)
    sides = np.linalg.norm(points[faces] - points[np.roll(faces, -1, 1)], axis=2)
    step = max(float(np.median(sides)), 1e-4)
    out = []
    for piece in _pieces(roads):
        tall = float(np.ptp(points[piece], axis=0).max())
        ends = _ends(points, roads, piece, max(2.5 * step, NEAR))
        for tip in ends:
            others = [e for e in ends if e != tip]
            beside = _walk(roads, [tip])[others].min() if others else np.inf
            # two locks part half way from tip to tip: further back they are one
            over = _wide(points, roads, tip, step, min(beside / 2, 0.9 * tall))
            if (
                len(over) < 3 or over.max() < least or len(over) * step < over.max()
            ):  # no lock, a bump in a sheet
                continue
            first = int(np.argmax(over >= FULL * over.max())) + 1
            out.append(
                {
                    "at": points[tip],
                    "width": float(over.max()),
                    "length": len(over) * step,
                    "slow": first * step / over.max(),
                }
            )
    return out


def blunt(tips, slow=SLOW):
    return [t for t in tips if t["slow"] < slow]
