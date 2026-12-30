# SPDX-License-Identifier: GPL-3.0-only
"""The sums behind cloth that follows a moving body. No bpy and no newton here: both sides use it.

The body is watched from its own trunk. Turning on the spot carries a wrist past at metres a second, and
cloth and skin that fast apart need tiny steps; seen from the trunk they hardly move, and the turn comes back
as the forces a passenger feels.
"""

from __future__ import annotations

import numpy as np

ONE = 2e-4  # closer than this two points of a seam were welded by the solve
TACK = 0.012  # round a tack, as tailor.dress sews it


class Cloth:
    """All pieces as one mesh. "points" and "uv" by piece, "seams" as (piece, run, piece, run), "tacks" as
    (piece, (x, y) on it or None for where they touch, piece under it)."""

    def __init__(self, points, uv, faces, seams, tacks=()):
        self.names = list(points)
        self.first, count = {}, 0
        for n in self.names:
            self.first[n] = count
            count += len(points[n])
        every = np.vstack([points[n] for n in self.names]).astype(float)
        root = np.arange(count)

        def top(k):
            while root[k] != k:
                k = root[k]
            return k

        ties = []
        for a, ra, b, rb in seams:
            one, two = np.array(ra) + self.first[a], np.array(rb) + self.first[b]
            if len(one) < len(two):
                one, two = two, one
            gap = np.linalg.norm(every[one][:, None] - every[two][None], axis=2)
            for p, q, d in zip(one, two[gap.argmin(1)], gap.min(1), strict=True):
                if d < ONE:
                    root[top(p)] = top(q)
                else:
                    ties.append((p, q))
        self.root = np.array([top(k) for k in range(count)])
        kept, self.to = np.unique(self.root, return_inverse=True)  # piece point -> point of the one mesh
        self.points = every[kept]
        tri = np.vstack([np.asarray(faces[n]).reshape(-1, 3) + self.first[n] for n in self.names])
        flat = np.vstack([uv[n] for n in self.names])
        self.of = np.repeat(
            np.arange(len(self.names)), [len(np.reshape(faces[n], (-1, 3))) for n in self.names]
        )
        self.poses, self.areas = rest(flat, tri)
        self.tri = self.to[tri]
        whole = (np.diff(np.sort(self.tri, 1), axis=1) > 0).all(1) & (self.areas > 1e-10)
        self.tri, self.poses, self.areas, self.of = (
            x[whole] for x in (self.tri, self.poses, self.areas, self.of)
        )
        pairs = {tuple(sorted((int(self.to[p]), int(self.to[q])))) for p, q in ties}
        self.ties = _pairs(pairs)
        held = set()
        for upper, spot, under in tacks:
            if spot is None:  # sewn through where the two lie together
                near = np.linalg.norm(points[upper][:, None] - points[under][None], axis=2).min(1)
                some = np.argsort(near)[:12]
            else:
                far = np.linalg.norm(uv[upper] - np.asarray(spot, float)[:2], axis=1)
                some = np.argsort(far)[: max(3, int((far < TACK).sum()))]
            for p in some:
                off = np.linalg.norm(points[under] - points[upper][p], axis=1)
                for q in np.argsort(off)[:3]:  # to three points, or it would swing round one
                    ends = self.to[p + self.first[upper]], self.to[q + self.first[under]]
                    held.add(tuple(sorted(map(int, ends))))
        self.tacks = _pairs(held - pairs)


def split(points, to, first):
    """The points of every piece, out of those of the one mesh: `to` and the first number of each piece."""
    every = points[..., to, :]
    ends = [*first[1:], every.shape[-2]]
    return [every[..., a:b, :] for a, b in zip(first, ends, strict=True)]


def _pairs(some):
    return np.array(sorted(p for p in some if p[0] != p[1]), int).reshape(-1, 2)


def rest(flat, tri):
    """A triangle on the flat piece, whichever way round it lies: its inverse 2x2 and its area."""
    e, f = flat[tri[:, 1]] - flat[tri[:, 0]], flat[tri[:, 2]] - flat[tri[:, 0]]
    long = np.maximum(np.linalg.norm(e, axis=1), 1e-9)
    along = (e * f).sum(1) / long
    up = np.maximum(np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) / long, 1e-9)
    inverse = np.zeros((len(tri), 2, 2))
    inverse[:, 0, 0], inverse[:, 0, 1], inverse[:, 1, 1] = 1 / long, -along / (long * up), 1 / up
    return inverse, long * up / 2


def hinges(tri):
    """(opposite point, opposite point, edge start, edge end, triangle, triangle) of every inner edge."""
    sides = np.vstack([tri[:, [1, 2, 0]], tri[:, [2, 0, 1]], tri]).astype(int)  # start, end, opposite
    face = np.tile(np.arange(len(tri)), 3)
    key = np.sort(sides[:, :2], axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    same = (key[order][1:] == key[order][:-1]).all(1)
    first = same & ~np.r_[False, same[:-1]]  # where three cloths meet in a seam only two of them hinge
    p, q = order[:-1][first], order[1:][first]
    return np.c_[sides[p, 2], sides[q, 2], sides[p, 0], sides[p, 1], face[p], face[q]]


def trunk(frames, rounds=12, still=0.004):
    """How the body as a whole moves: a turn (n, 3, 3) and a place (n, 3) for every frame, the first being
    none. `frames` is (n, points, 3). Most of the body moves as one; what does not, a leg that steps, counts
    for less in every round, or the whole view would sway with it."""
    base, turns, places = frames[0], [], []
    share = np.ones(len(base))
    for f in frames:
        for _ in range(rounds):  # starting from the shares of the frame before
            w = share / share.sum()
            here, there = w @ base, w @ f
            u, _, vt = np.linalg.svd((base - here).T @ ((f - there) * w[:, None]))
            turn = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
            place = there - turn @ here
            off = np.linalg.norm(base @ turn.T + place - f, axis=1)
            share = 1 / (off**2 + still**2)
        turns.append(turn)
        places.append(place)
    return np.array(turns), np.array(places)


def seen(frames, turns, places):
    """World points as the trunk sees them."""
    return np.einsum("nji,npj->npi", turns, frames - places[:, None])


def back(frames, turns, places):
    return np.einsum("nij,npj->npi", turns, frames) + places[:, None]


def smooth(x, t):
    """A smooth curve through the samples `x` at 0, 1, 2 ...; still at both ends."""
    n = len(x)
    if n < 2:
        return np.repeat(x[:1], len(t), 0)
    flat = x.reshape(n, -1)
    a = np.diag(np.full(n, 4.0)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    right = np.zeros_like(flat, dtype=float)
    right[1:-1] = 3 * (flat[2:] - flat[:-2])
    a[0, :2], a[-1, -2:] = (1, 0), (0, 1)
    slope = np.linalg.solve(a, right)
    k = np.clip(np.floor(t).astype(int), 0, n - 2)
    s = np.clip(t - k, 0, 1)[:, None]
    h = (2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, 3 * s**2 - 2 * s**3, s**3 - s**2)
    return (h[0] * flat[k] + h[1] * slope[k] + h[2] * flat[k + 1] + h[3] * slope[k + 1]).reshape(
        -1, *x.shape[1:]
    )


def felt(turns, places, t, step, gravity=9.81):
    """What a passenger of the trunk feels at the moments `t` (in frames), `step` seconds apart:
    pull (gravity and jolts), spin, how the spin grows, and the wind of moving. All seen from the trunk."""
    place = smooth(places, t)
    turn = smooth(turns, t)
    u, _, vt = np.linalg.svd(turn)
    turn = u @ vt
    speed = np.gradient(place, step, axis=0)
    jolt = np.gradient(speed, step, axis=0)
    change = np.einsum("nji,njk->nik", turn, np.gradient(turn, step, axis=0))
    spin = np.c_[change[:, 2, 1], change[:, 0, 2], change[:, 1, 0]]
    pull = np.einsum("nji,nj->ni", turn, np.array([0, 0, -gravity]) - jolt)
    return pull, spin, np.gradient(spin, step, axis=0), np.einsum("nji,nj->ni", turn, speed)
