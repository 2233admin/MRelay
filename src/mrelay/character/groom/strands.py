# SPDX-License-Identifier: GPL-3.0-only
"""Locks of hair written down by whoever reads the drawing, and drawn closer to it by the computer.

One lock is a list of control points from root to tip, all in pixels of the sheet:
(across in the front view, across in the side view, row, half width, half thickness, way it faces, pitch).
Reading which lock lies where is a matter of judgement and stays with the reader. What a computer does better is the last few
pixels: `fitted` slides the locks until their visible edges lie on the drawn lines, in both views at once, and says
which locks found no line at all: those were read wrongly.

That a lock is a separate closed ribbon with width, thickness and roll at every control point, and never melted with its
neighbours, follows the hair engine of qinglong-CPP3Dmodeling-skills (sdbds); nothing of its code is used here."""

from __future__ import annotations

import numpy as np

from ...fitting import robust_lm

FRONT, SIDE = 0, 1
VIEWS = {
    FRONT: (0, -1, 1.0),
    SIDE: (1, 0, 1.0),
}  # across: which column; what is nearer: column 1 low, column 0 high


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def dense(points, steps=6):
    """The control points and what lies between them: a smooth line that does not overshoot where points crowd."""
    p = np.asarray(points, float)
    if len(p) < 3:
        t = np.linspace(0, 1, steps + 1)[:, None]
        return p[0] * (1 - t) + p[-1] * t
    knots = np.r_[0, np.cumsum(np.sqrt(np.maximum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1), 1e-3)))]
    h = np.diff(knots)[:, None]
    d = np.diff(p, axis=0) / h
    m = np.vstack([d[:1], (d[1:] * h[:-1] + d[:-1] * h[1:]) / (h[1:] + h[:-1]), d[-1:]])
    j = np.repeat(np.arange(len(h)), steps)
    u = np.tile(np.arange(steps) / steps, len(h))[:, None]
    j, u = np.r_[j, len(h) - 1], np.vstack([u, [[1.0]]])
    k = h[j]
    return (1 - u) ** 2 * ((1 + 2 * u) * p[j] + u * k * m[j]) + u**2 * (
        (3 - 2 * u) * p[j + 1] - (1 - u) * k * m[j + 1]
    )


def rings(points, across=False, steps=6, around=16, ridge=0.0):
    """(rings, around, 3): x to her left, y backwards, z down the sheet, all in pixels. `across`: the way told is that
    of the width, not of the flat side; right for hair that runs over the crown."""
    p = dense(points, steps)
    c, wide, thick = p[:, :3], np.maximum(p[:, 3], 0.05), np.maximum(p[:, 4], 0.05)
    a = np.radians(p[:, 5]) if p.shape[1] > 5 else np.zeros(len(c))
    pitch = np.radians(p[:, 6]) if p.shape[1] > 6 else np.zeros(len(c))
    t = unit(np.gradient(c, axis=0))
    if across:
        guide = np.stack([np.cos(a) * np.cos(pitch), np.sin(a) * np.cos(pitch), np.sin(pitch)], 1)
        n = unit(np.cross(guide, t))
        u = np.cross(t, n)
    else:
        guide = np.stack([np.sin(a) * np.cos(pitch), -np.cos(a) * np.cos(pitch), np.sin(pitch)], 1)
        u = unit(np.cross(t, guide))
        n = np.cross(u, t)
    e = np.linspace(0, 2 * np.pi, around, endpoint=False)
    s = np.sin(e) * (1 - ridge * np.exp(-(((np.cos(e) - 0.33) / 0.15) ** 2)))
    return (
        c[:, None]
        + (u * wide[:, None])[:, None] * np.cos(e)[None, :, None]
        + (n * thick[:, None])[:, None] * s[None, :, None]
    )


def tube(r):
    """Faces of a closed lock and its map: u round it, v from root to tip."""
    n, m = r.shape[:2]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    k = (j + 1) % m
    faces = np.stack([i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j], -1).reshape(-1, 4).tolist()
    faces += [list(range(m))[::-1], [(n - 1) * m + q for q in range(m)]]
    uv = np.stack(np.meshgrid(np.linspace(0, 1, n), np.arange(m) / m, indexing="ij")[::-1], -1).reshape(-1, 2)
    return r.reshape(-1, 3), faces, uv


def flat(q, view):
    """Where places are seen in a picture, and how near they are to whoever looks at it."""
    return np.stack([q[..., VIEWS[view][0]], q[..., 2]], -1), -q[..., 1] if view == FRONT else q[..., 0]


def rims(r, view):
    """Left and right edge of a lock in a picture: (2, rings) places, the ways out of it, and which corner they are."""
    p, _ = flat(r, view)
    t = unit(np.gradient(p.mean(1), axis=0))
    out = np.stack([-t[:, 1], t[:, 0]], -1)
    far = np.einsum("nmk,nk->nm", p, out)
    k = np.stack([far.argmax(1), far.argmin(1)])
    rows = np.arange(len(p))
    return np.stack([p[rows, k[0]], p[rows, k[1]]]), np.stack([out, -out]), k


class Nearest:
    """Which lock is in front, everywhere in a picture."""

    def __init__(self, all_rings, view, scale=2.0):
        spots, near = [], []
        for r in all_rings:
            fine = r
            for _ in range(2):  # fill between the rings and round them
                fine = np.insert(fine, np.arange(1, len(fine)), (fine[1:] + fine[:-1]) / 2, axis=0)
            fine = np.concatenate([fine, (fine + np.roll(fine, -1, 1)) / 2], 1)
            half = fine.shape[1] // 2
            mid = fine[:, :half]
            for s in np.linspace(0, 1, 7)[1:-1]:  # through the lock, so that wide ones have no holes
                p, d = flat(mid * (1 - s) + mid[:, ::-1] * s, view)
                spots.append(p.reshape(-1, 2))
                near.append(d.ravel())
            p, d = flat(fine, view)
            spots.append(p.reshape(-1, 2))
            near.append(d.ravel())
        spots, near = np.concatenate(spots), np.concatenate(near)
        self.scale, self.low = scale, spots.min(0) - 4 * scale
        size = np.ceil((spots.max(0) - self.low) / scale).astype(int) + 5
        self.map = np.full(size, -np.inf)
        i = ((spots - self.low) / scale).astype(int)
        np.maximum.at(self.map, (i[:, 0], i[:, 1]), near)

    def __call__(self, p):
        i = np.clip(((p - self.low) / self.scale).astype(int), 0, np.array(self.map.shape) - 1)
        return self.map[i[..., 0], i[..., 1]]


class Lines:
    """The drawn lines of a picture. `middle`: the column that is 0 there; `row`: how much lower the same height is drawn
    than in the front view; `ink`: 0 to 1, how much of a line a pixel is."""

    def __init__(self, ink, middle, full=0.5, row=0.0):
        self.ink, self.middle, self.full, self.row = ink, middle, full, row
        gy, gx = np.gradient(_soft(ink))
        xx, yy, xy = _soft(gx * gx), _soft(gy * gy), _soft(gx * gy)
        turn = 0.5 * np.arctan2(2 * xy, xx - yy)
        self.way = np.stack([np.cos(turn), np.sin(turn)], -1)  # straight across the line

    def look(self, p, out, reach, hidden=None, jump=0.35):
        """(edges, rings, 2) places: how far along `out` the line lies that belongs to the edge, and whether there is one.
        One edge follows one line: going from ring to ring to another line next to it costs `jump` per pixel, so an edge
        keeps to a line that runs along it for a while, not to whatever happens to be nearest at every place."""
        far = np.arange(-reach, reach + 0.5, 0.5)
        q = p[..., None, :] + out[..., None, :] * far[:, None] + [self.middle, self.row]
        x = np.clip(np.rint(q[..., 0]).astype(int), 0, self.ink.shape[1] - 1)
        y = np.clip(np.rint(q[..., 1]).astype(int), 0, self.ink.shape[0] - 1)
        along = np.abs((self.way[y, x] * out[..., None, :]).sum(-1))
        good = self.ink[y, x] * np.clip((along - 0.7) / 0.2, 0, 1)
        gain = good - 0.5 * np.abs(far) / reach
        if hidden is not None:
            gain = np.where(hidden[..., None], 0.0, gain)
        cost = jump * np.abs(far[:, None] - far)
        k = np.empty(p.shape[:-1], int)
        for e in range(len(p)):
            best, came = gain[e, 0], []
            for g in gain[e, 1:]:
                ways = best - cost
                came.append(ways.argmax(1))
                best = ways.max(1) + g
            k[e, -1] = best.argmax()
            for r in range(len(came) - 1, -1, -1):
                k[e, r] = came[r][k[e, r + 1]]
        return far[k], np.take_along_axis(good, k[..., None], -1)[..., 0] >= self.full


def _soft(a):
    for axis in (0, 1):
        a = (np.roll(a, 1, axis) + 2 * a + np.roll(a, -1, axis)) / 4
        a = (np.roll(a, 2, axis) + 2 * a + np.roll(a, -2, axis)) / 4
    return a


def seen(r, view, nearest, slack=6.0):
    """Which edge places nothing lies in front of."""
    p, out, k = rims(r, view)
    rows = np.arange(len(r))
    near = np.stack([flat(r, view)[1][rows, q] for q in k])
    return p, out, k, nearest(p - out * 1.0) <= near + slack + np.ptp(flat(r, view)[1], axis=1)


def gauge(locks, lines, reach=24):
    """For every lock: (part of its visible edge that has a drawn line within reach, mean distance to it in pixels)."""
    every = [_laid(k, k["points"]) for k in locks]
    near = {v: Nearest(every, v) for v in lines}
    out = []
    for r in every:
        n, hit, far = 0, 0, 0.0
        for v, line in lines.items():
            p, way, _, open_ = seen(r, v, near[v])
            d, there = line.look(p, way, reach, ~open_)
            n, hit, far = n + open_.sum(), hit + (open_ & there).sum(), far + np.abs(d[open_ & there]).sum()
        out.append((hit / max(n, 1), far / max(hit, 1), int(n)))
    return out


def _laid(lock, points):
    r = rings(points, lock.get("across", False), ridge=lock.get("ridge", 0.0))
    return r * [lock.get("side", 1), 1, 1]


def _low(points):
    """What a whole lock may do: shift, lean, bend once. Hair is a slow curve; what is faster is a wrong line."""
    p = np.asarray(points, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]
    t = 2 * t / max(t[-1], 1e-9) - 1
    return np.stack([np.ones_like(t), t, 1.5 * t**2 - 0.5], 1)


def fitted(locks, lines, rounds=4, reach=(24, 16, 10, 6), stay=0.25, enough=0.3):
    """The locks slid onto the drawn lines, each as a whole: shifted, leant, bent once and made wider or narrower evenly.
    `stay`: how strongly it keeps to where it was read. A lock moves only if at least `enough` of its visible edge runs
    along lines. Edges that something hides pull at nothing."""
    now = [np.asarray(k["points"], float).copy() for k in locks]
    low = [_low(p) for p in now]
    size = [np.zeros((4, 3)) for _ in now]  # across, back, down, wider; each: all of it, leant, bent
    start = [p.copy() for p in now]

    def moved(i, x):
        x = x.reshape(4, 3)
        out = start[i].copy()
        out[:, :3] += low[i] @ x[:3].T * 10
        out[:, 3] *= np.exp(np.clip(low[i][:, :2] @ x[3, :2], -0.5, 0.5))
        return out

    for turn in range(rounds):
        every = [_laid(k, p) for k, p in zip(locks, now, strict=True)]
        near = {v: Nearest(every, v) for v in lines}
        far = reach[min(turn, len(reach) - 1)]
        for i, lock in enumerate(locks):
            pulls, all_open, all_there = [], 0, 0
            for v, line in lines.items():
                p, way, k, open_ = seen(every[i], v, near[v])
                d, there = line.look(p, way, far, ~open_)
                use = open_ & there
                all_open, all_there = all_open + open_.sum(), all_there + use.sum()
                rows = np.broadcast_to(np.arange(p.shape[1]), use.shape)
                pulls.append((v, rows[use], k[use], way[use], (p + way * d[..., None])[use]))
            if all_there < max(enough * all_open, 6):
                continue
            many = int(all_there)

            def miss(x, i=i, lock=lock, pulls=pulls, many=many):
                r = _laid(lock, moved(i, x))
                off = [((flat(r[rows, k], v)[0] - goal) * way).sum(-1) for v, rows, k, way, goal in pulls]
                return np.concatenate([*off, x * 10 * stay * np.sqrt(many / 12)])

            x, _ = robust_lm.levenberg_marquardt(
                miss,
                size[i].ravel(),
                rounds=5,
                robust_delta=2.0,
                robust_slice=slice(0, many),
                eps=1e-3,
                central_diff=False,
            )
            size[i] = x.reshape(4, 3)
            now[i] = moved(i, x)
    return now


def drawn_edges(locks, lines):
    """For every picture the visible edges of the locks, as pixels."""
    every = [_laid(k, k["points"]) for k in locks]
    out = {}
    for v, line in lines.items():
        near, on = Nearest(every, v), np.zeros(line.ink.shape, bool)
        for r in every:
            p, _, _, open_ = seen(r, v, near)
            for e in range(2):
                a, b, use = p[e, :-1], p[e, 1:], open_[e, :-1] & open_[e, 1:]
                for s in np.linspace(0, 1, 13):
                    q = np.rint((a * (1 - s) + b * s)[use] + [line.middle, line.row]).astype(int)
                    good = (q >= 0).all(1) & (q[:, 0] < on.shape[1]) & (q[:, 1] < on.shape[0])
                    on[q[good, 1], q[good, 0]] = True
        out[v] = on
    return out


def unread(locks, lines, where, near=7, least=45):
    """Drawn lines no lock has an edge on: a lock is missing there, or one lock was made of several.
    `where`: for every picture the pixels that are hair. Longest first: (picture, length, points along it)."""
    from . import picked

    out = []
    for v, on in drawn_edges(locks, lines).items():
        line = lines[v]
        left = (line.ink > 0.6) & where[v] & ~picked.grown(on, near)
        i = np.argwhere(left)
        if not len(i):
            continue
        for piece in _pieces(left):
            span = np.ptp(piece, axis=0)
            long = float(np.hypot(*span))
            if long < least:
                continue
            axis = int(span[0] < span[1])  # told along the way it runs
            order = piece[np.argsort(piece[:, axis])]
            stops = np.linspace(order[0, axis], order[-1, axis], 5)
            told = [
                order[np.abs(order[:, axis] - s) <= 2].mean(0)[::-1]
                for s in stops
                if (np.abs(order[:, axis] - s) <= 2).any()
            ]
            out.append((v, long, np.rint(told).astype(int).tolist()))
    return sorted(out, key=lambda q: -q[1])


def _pieces(mask):
    """Connected pixels, corners included."""
    number = np.full(mask.shape, -1)
    spots = [tuple(q) for q in np.argwhere(mask)]
    out = []
    for spot in spots:
        if number[spot] >= 0:
            continue
        number[spot], pile, piece = len(out), [spot], []
        while pile:
            y, x = pile.pop()
            piece.append((y, x))
            for b in range(max(y - 1, 0), min(y + 2, mask.shape[0])):
                for a in range(max(x - 1, 0), min(x + 2, mask.shape[1])):
                    if mask[b, a] and number[b, a] < 0:
                        number[b, a] = len(out)
                        pile.append((b, a))
        out.append(np.array(piece))
    return out
