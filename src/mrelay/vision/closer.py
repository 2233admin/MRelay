# SPDX-License-Identifier: GPL-3.0-only
"""A drawing looked at from close by, to be understood before anything is built from it.

Things of one colour, like the locks of a head of hair, are told apart by the strokes drawn between them.
`cells` finds the areas the strokes shut in and gives every one a number that is the same however far one
goes in; `crowded` says in which squares of a window too much is going on to be read at this size, so that
one looks again from closer by."""

from __future__ import annotations

import numpy as np

from . import pixels, see


def blurred(a, r):
    """Mean over a square of 2 r + 1, twice; the edge is repeated."""
    for _ in range(2):
        for axis in (0, 1):
            n = a.shape[axis]
            pad = [(0, 0)] * a.ndim
            pad[axis] = (r + 1, r)
            c = np.cumsum(np.pad(a, pad, mode="edge"), axis, dtype=float)
            hi, lo = np.arange(2 * r + 1, n + 2 * r + 1), np.arange(n)
            a = (np.take(c, hi, axis) - np.take(c, lo, axis)) / (2 * r + 1)
    return a


def strokes(rgb, thick=3):
    """0 to 1: how much of a drawn line, or of an edge between two materials, every pixel is."""
    lab = see.oklab(np.asarray(rgb, float)[..., :3])
    light = lab[..., 0]
    ink = np.zeros(light.shape)
    for r in (thick, 2 * thick):  # darker than what lies on both sides of it
        both = np.full(light.shape, -np.inf)
        for dy, dx in ((0, r), (r, 0), (r, r), (r, -r)):
            wide = np.pad(light, r, mode="edge")
            mid = slice(r, -r)
            a = np.roll(wide, (dy, dx), (0, 1))[mid, mid]
            b = np.roll(wide, (-dy, -dx), (0, 1))[mid, mid]
            both = np.maximum(both, np.minimum(a, b) - light)
        ink = np.maximum(ink, both)
    step = np.zeros(light.shape)
    for axis in (0, 1):  # a glint is lighter but of the same hue: it does not cut what it lies on
        d = np.gradient(lab, axis=axis)
        step += (d[..., 1:] ** 2).sum(-1) + np.maximum(np.abs(d[..., 0]) - 0.06, 0) ** 2
    return np.clip(np.maximum(ink / 0.10, np.sqrt(step) / 0.03), 0, 1)


def _flooded(wall, seeds):
    """Every pixel goes to the seed whose water reaches it first when it rises over the walls."""
    number = seeds.copy()
    for level in np.linspace(0.1, 1, 10):
        may = wall <= level + 1e-9
        while True:
            free = (number == 0) & may
            if not free.any():
                break
            p = np.pad(number, 1)
            near = np.maximum.reduce([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
            new = free & (near > 0)
            if not new.any():
                break
            number[new] = near[new]
    return number


def _borders(number, wall):
    """(pairs of neighbours, how high the wall between them is on the whole, how long it is)."""
    a = np.concatenate([number[:, :-1].ravel(), number[:-1].ravel()])
    b = np.concatenate([number[:, 1:].ravel(), number[1:].ravel()])
    high = np.concatenate(
        [np.maximum(wall[:, :-1], wall[:, 1:]).ravel(), np.maximum(wall[:-1], wall[1:]).ravel()]
    )
    ok = (a != b) & (a > 0) & (b > 0)
    a, b, high = a[ok], b[ok], high[ok]
    many = int(number.max()) + 1
    key, which = np.unique(np.minimum(a, b).astype(np.int64) * many + np.maximum(a, b), return_inverse=True)
    long = np.bincount(which.ravel(), minlength=len(key))
    return np.stack([key // many, key % many], 1), np.bincount(which.ravel(), high, len(key)) / long, long


def cells(rgb, shut=0.45, least=60, thick=3):
    """A number for every pixel: the areas shut in by strokes, the largest first. Two of them are one where
    the line between them is fainter than `shut`; what has fewer than `least` pixels goes to the
    neighbour it is least cut from."""
    wall = strokes(rgb, thick)
    seeds, many = pixels.labels(wall < 0.12)
    size = np.bincount(seeds.ravel(), minlength=many + 1)
    keep = size >= 6
    keep[0] = False
    seeds = np.where(keep, np.cumsum(keep), 0)[seeds]
    number = _flooded(wall, seeds)
    for _ in range(40):
        pairs, high, long = _borders(number, wall)
        size = np.bincount(number.ravel(), minlength=int(number.max()) + 1)
        small = np.minimum(size[pairs[:, 0]], size[pairs[:, 1]]) < least
        join = (high < shut) & (long > 3) | small
        if not join.any():
            break
        # every area joins at most the one it is least cut from
        cost = np.where(join, high - small, np.inf)
        into = np.arange(len(size))
        taken = np.zeros(len(size), bool)
        for k in np.argsort(cost):
            if not join[k]:
                break
            a, b = pairs[k]
            if not (taken[a] or taken[b]):
                into[max(a, b)] = min(a, b)
                taken[[a, b]] = True
        number = into[number]
    names, which, size = np.unique(number, return_inverse=True, return_counts=True)
    rank = np.empty(len(names), int)
    rank[np.argsort(-size, kind="stable")] = np.arange(1, len(names) + 1)
    return rank[which.ravel()].reshape(number.shape)


def crowded(number, wall, grid, most=5):
    """The squares [row, column] of a window with more areas in them than one can read at that size."""
    tall, wide = number.shape
    out = []
    for r in range(grid):
        for c in range(grid):
            at = np.s_[tall * r // grid : tall * (r + 1) // grid, wide * c // grid : wide * (c + 1) // grid]
            _, many = np.unique(number[at], return_counts=True)
            share = (many > 0.004 * many.sum()).sum()
            if share > most:
                out.append((r, c, int(share)))
    return sorted(out, key=lambda q: -q[2])


def enlarged(a, k):
    return np.repeat(np.repeat(a, k, 0), k, 1)


def drawn(rgb, number, box, long=1000, every=None):
    """Two pictures side by side: the window enlarged with a ruler in pixels of the whole drawing, and the
    areas in it with their numbers. Gives (picture, the numbers shown with a place inside each)."""
    from . import photo

    left, top, right, low = box
    k = max(int(long / max(right - left, low - top)), 1)
    near = enlarged(rgb[top:low, left:right], k)
    if k > 1:
        near = blurred(near, k // 2)
    part = number[top:low, left:right]
    flat = np.zeros((*part.shape, 3))
    names = np.unique(part)
    for n in names:
        m = part == n
        flat[m] = rgb[top:low, left:right][m].mean(0)
    hue = np.stack([np.sin(names * 2.4 + q) for q in (0, 2.1, 4.2)], -1) * 0.16
    tint = np.zeros((int(names.max()) + 1, 3))
    tint[names] = hue
    flat = enlarged(np.clip(flat * 0.75 + 0.2 + tint[part], 0, 1), k)
    big = enlarged(part, k)
    line = np.zeros(big.shape, bool)
    line[1:] |= big[1:] != big[:-1]
    line[:, 1:] |= big[:, 1:] != big[:, :-1]
    flat[line] = 0.05
    said = {}
    for n in names:
        inside = np.pad(part == n, 1)
        far = pixels.distance(inside, most=12)
        y, x = np.unravel_index(int(far.argmax()), far.shape)
        said[int(n)] = [int(x - 1 + left), int(y - 1 + top)]
        if inside.sum() * k * k > 500:
            photo.write(flat, (x - 1) * k - 5, (y - 1) * k - 6, int(n), size=2, ground=0.8)
    every = every or next(s for s in (5, 10, 20, 25, 50, 100, 200, 500) if s * k >= 60 or s == 500)
    for v in range(-(-left // every) * every, right, every):
        near[:, (v - left) * k] = near[:, (v - left) * k] * 0.5 + np.array([1, 0.4, 0]) * 0.5
        photo.write(near, (v - left) * k + 2, 2, v, size=2, ground=0.8)
    for v in range(-(-top // every) * every, low, every):
        near[(v - top) * k] = near[(v - top) * k] * 0.5 + np.array([1, 0.4, 0]) * 0.5
        photo.write(near, 2, (v - top) * k + 2, v, size=2, ground=0.8)
    return np.concatenate([near, flat], 1), said
