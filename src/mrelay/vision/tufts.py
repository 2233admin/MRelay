# SPDX-License-Identifier: GPL-3.0-only
"""Which lock of hair every pixel of a drawing belongs to, and which lock lies over which, from three
witnesses: a flat colour map of the locks, a depth map, and the drawing's own lines. The two maps may
come from a picture model: they know which hair hangs together but stand a few pixels beside the lines
and are wrong in places. So a border counts when two of the three witnesses agree, and it lies where the
drawing has it. No bpy."""

from __future__ import annotations

import heapq

import numpy as np

from . import pixels, see, strokes

LINE = 0.2  # of the strongest lines: from here on something is a drawn line
STEP = 0.01  # of the whole depth of the picture: from here on one thing lies over another
BESIDE = 4  # pixels the borders of the maps may lie beside the lines of the drawing
AGREE = 0.5  # the share of a border along which a witness has to see it


def _slope(m):
    gy, gx = np.gradient(m)
    return np.hypot(gx, gy)


def lines(rgb):
    """How much every pixel lies on a drawn line, 0 to 1."""
    v = strokes.ridges(255 * rgb @ [0.35, 0.5, 0.15], (1.0, 1.6, 2.4))[0]
    return np.clip(v / max(np.percentile(v, 99), 1e-9), 0, 1)


def steps(depth):
    """How far the depth jumps at every pixel, as a share of all the depth there is. A slope is no jump."""
    low, high = np.percentile(depth, [1, 99])
    d = np.clip((depth - low) / max(high - low, 1e-9), 0, 1)
    return np.clip(2 * _slope(strokes.blur(d, 0.8)) - 3 * _slope(strokes.blur(d, 3.0)), 0, None)


def _flood(seeds, cost, there):
    """Every pixel of `there` goes to the seed it is reached from over the lowest ridge."""
    out, (tall, wide) = np.where(there, seeds, 0), there.shape
    edge = (out > 0) & (pixels.grown((out == 0) & there, 1))
    heap = [(0.0, k, y, x) for k, (y, x) in enumerate(np.argwhere(edge).tolist())]
    heapq.heapify(heap)
    count, own, hill, inside = len(heap), out.tolist(), cost.tolist(), there.tolist()
    while heap:
        height, _, y, x = heapq.heappop(heap)
        mine = own[y][x]
        for v, u in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= v < tall and 0 <= u < wide and inside[v][u] and not own[v][u]:
                own[v][u] = mine
                count += 1
                heapq.heappush(heap, (max(height, hill[v][u]), count, v, u))
    return np.array(own)


def _seeds(kind, step, there, least):
    """The hearts of the pieces: one colour, no jump in depth inside. A heart keeps as far from its borders as
    the maps may stand beside the drawing, or, in a thin lock, as far as it can."""
    out, count = np.zeros(there.shape, int), 0
    calm = there & ~pixels.grown(step > STEP, 1)
    for k in np.unique(kind[there]):
        whole = pixels.shrunk(kind == k, 1) & calm
        hearts = [pixels.shrunk(whole, r) for r in (BESIDE, BESIDE // 2)] + [whole]
        for y, x in pixels.parts(whole, least, False):
            count += 1
            heart = next(h for h in hearts if h[y, x].any())
            own = heart[y, x]
            out[y[own], x[own]] = count
    return out


def _borders(own):
    """{(a, b): the pixels of a, the pixels of b they touch}, a < b, each as (rows, columns)."""
    flat, wide = own.ravel(), own.shape[1]
    at = np.arange(own.size).reshape(own.shape)
    one = np.concatenate([at[:, :-1].ravel(), at[:-1].ravel()])
    two = np.concatenate([at[:, 1:].ravel(), at[1:].ravel()])
    keep = (flat[one] != flat[two]) & (flat[one] > 0) & (flat[two] > 0)
    one, two = one[keep], two[keep]
    turn = flat[one] > flat[two]
    one, two = np.where(turn, two, one), np.where(turn, one, two)
    key = flat[one] * (flat.max() + 1) + flat[two]
    order = np.argsort(key, kind="stable")
    cuts = np.flatnonzero(np.diff(key[order])) + 1
    return {
        (int(flat[one[q[0]]]), int(flat[two[q[0]]])): (divmod(one[q], wide), divmod(two[q], wide))
        for q in np.split(order, cuts)
        if len(q)
    }


def _heard(own, kind, line, step):
    """What the three witnesses say to every border: (colour, depth, line), as shares of its length."""
    main = {k: int(np.bincount(kind[own == k]).argmax()) for k in np.unique(own[own > 0])}
    line, step = pixels.grown(line > LINE, 1), pixels.grown(step > STEP, 2)
    return {
        (a, b): (float(main[a] != main[b]), float(step[p].mean()), float(line[p].mean()), len(p[0]))
        for (a, b), (p, _) in _borders(own).items()
    }


def _over(own, depth, reach=4):
    """{(a, b): share of the border along which a is the nearer one}."""
    said = {}
    d = strokes.blur(depth, 0.8)
    for (a, b), (p, q) in _borders(own).items():
        gain = []
        for side, first in ((p, a), (q, b)):
            best = np.full(len(p[0]), np.nan)
            for dy in range(-reach, reach + 1):  # the pixel farthest from the border that is still its own
                for dx in range(-reach, reach + 1):
                    if max(abs(dy), abs(dx)) != reach:
                        continue
                    v, u = (
                        np.clip(side[0] + dy, 0, own.shape[0] - 1),
                        np.clip(side[1] + dx, 0, own.shape[1] - 1),
                    )
                    best = np.where(own[v, u] == first, np.fmax(best, d[v, u]), best)
            gain.append(best)
        ok = np.isfinite(gain[0]) & np.isfinite(gain[1])
        if ok.any():
            said[a, b] = float((gain[0][ok] > gain[1][ok]).mean())
    return said


def fused(rgb, colours, depth, there, least=0.0008):
    """(a number for every pixel, 0 outside `there`; what is known of every border). All pictures have
    one size: the drawing, its colour map, its depth (nearer is lighter). `there`: where the hair is,
    best from a layer of its own, or brows and ears count as hair."""
    line, step = lines(rgb), steps(depth)
    kind = see.pieces(colours, there, 0.06, least, 80)
    least = max(least * there.sum(), 12)
    own = _seeds(kind, step, there, least)
    own = _flood(own, line + 0.2 * np.clip(step / 0.1, 0, 1), there)
    while True:
        heard = _heard(own, kind, line, step)
        weak = {
            k: (sum(q >= AGREE for q in v[:3]), sum(v[:3]))
            for k, v in heard.items()
            if sum(q >= AGREE for q in v[:3]) < 2
        }
        if not weak:
            break
        a, b = min(weak, key=lambda k: (weak[k], -heard[k][3]))
        own[own == b] = a
    names = np.unique(own[own > 0])
    names = names[np.argsort([-(own == k).sum() for k in names])]
    own = _numbered(own, names)
    over = _over(own, depth)
    return own, [
        {
            "locks": [a, b],
            "long": n,
            "colour": c > 0,
            "depth": round(d, 2),
            "line": round(i, 2),
            "over": None if (a, b) not in over else a if over[a, b] >= 0.5 else b,
            "sure": round(abs(2 * over.get((a, b), 0.5) - 1), 2),
        }
        for (a, b), (c, d, i, n) in sorted(_heard(own, kind, line, step).items())
        if n >= 2 * BESIDE  # less is two locks that touch in a corner
    ]


def _numbered(own, names):
    new = np.zeros(own.max() + 1, int)
    new[names] = np.arange(1, len(names) + 1)
    return new[own]
