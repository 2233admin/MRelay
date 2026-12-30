# SPDX-License-Identifier: GPL-3.0-only
"""A small cloth that is worked out on a coarse net and carried over to the fine one.

Any garment, any body: some points are led by the hand, the rest follow. Position based dynamics (Mueller and
others, 2007) with small steps (Macklin and others, 2019). That a coarse stand-in is enough, with the body as
what holds the cloth, is how cloth in games is done; the documentation of Magica Cloth 2 describes it well.
Nothing here is taken from its code.
"""

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


def nearest(tree, spots):
    found = [tree.find_nearest(s) for s in spots.tolist()]
    return np.array([f[0] for f in found]), np.array([f[2] for f in found])


class Drape:
    """points and faces (triangles or quads) as the cloth lies on the body; lengths in mm of the scene."""

    def __init__(self, points, faces, mm, snug=0.85, thick=2.5, grip=0.35):
        self.x, self.v, self.mm = points.copy(), np.zeros_like(points), mm
        self.n, self.thick, self.grip = len(points), thick * mm, grip
        k = faces.shape[1]
        sides = [faces[:, [i, (i + 1) % k]] for i in range(k)]
        if k == 4:
            sides += [faces[:, [0, 2]], faces[:, [1, 3]]]
        self.a, self.b = np.unique(np.sort(np.concatenate(sides), axis=1), axis=0).T
        self.long = snug * np.linalg.norm(points[self.a] - points[self.b], axis=1)
        self.many = np.maximum(self._count(self.a) + self._count(self.b), 1)[:, None]
        # Over two edges, straight on: keeps folds from being sharper than cloth allows.
        near = [set() for _ in range(self.n)]
        for a, b in zip(*np.unique(np.sort(np.concatenate(sides[:k]), axis=1), axis=0).T, strict=True):
            near[a].add(int(b))
            near[b].add(int(a))
        over = set()
        for j, ring in enumerate(near):
            ring = sorted(ring)
            if len(ring) < 3:
                continue
            way = points[ring] - points[j]
            way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
            turn = way @ way.T
            for p, q in enumerate(turn.argmin(axis=1)):
                if turn[p, q] < -0.8:
                    over.add((min(ring[p], ring[q]), max(ring[p], ring[q])))
        self.c, self.d = np.array(sorted(over)).T
        self.wide = np.linalg.norm(points[self.c] - points[self.d], axis=1)
        self.many2 = np.maximum(self._count(self.c) + self._count(self.d), 1)[:, None]
        self.close = [near[j] | set().union(*(near[i] for i in near[j])) for j in range(self.n)]

    def _count(self, rows):
        return np.bincount(rows, minlength=self.n)

    def _sum(self, rows, value):
        return np.stack([np.bincount(rows, value[:, k], self.n) for k in range(3)], axis=1)

    def _apart(self, x):
        """Pairs of points that are too close without being neighbours in the cloth."""
        tree = KDTree(self.n)
        for k, p in enumerate(x.tolist()):
            tree.insert(p, k)
        tree.balance()
        pairs = [
            (k, j)
            for k, p in enumerate(x.tolist())
            for _, j, _ in tree.find_range(p, self.thick)
            if j > k and j not in self.close[k]
        ]
        return np.array(pairs, int).reshape(-1, 2).T

    def frame(self, led, to, body=None, tris=None, fps=24.0, ground=None, parts=8, rounds=8):
        """One frame on. led: which points the hand has; to: where they are at its end."""
        dt, mm = 1 / fps / parts, self.mm
        start = self.x[led].copy()
        tree = None if body is None else BVHTree.FromPolygons(body.tolist(), tris.tolist())
        if tree:
            t = body[tris]
            up = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
        fixed = np.zeros(self.n, bool)
        fixed[led] = True
        for part in range(parts):
            self.v[:, 2] -= 9810 * mm * dt
            x = self.x + self.v * (1 - 4 * dt) * dt
            x[led] = start + (to - start) * (part + 1) / parts
            if tree:
                place, tri = nearest(tree, x)
                out = up[tri]
            pairs = self._apart(x)
            for _ in range(rounds):
                way = x[self.b] - x[self.a]
                now = np.maximum(np.linalg.norm(way, axis=1), 1e-12)
                off = (now - self.long) / now
                off = (np.where(off > 0, 0.5 * off, 0.1 * np.maximum(off, -1)))[:, None] * way
                move = (self._sum(self.a, off) - self._sum(self.b, off)) / self.many * 1.6
                way = x[self.d] - x[self.c]
                now = np.maximum(np.linalg.norm(way, axis=1), 1e-12)
                off = (np.minimum(now - 0.72 * self.wide, 0) / now * 0.25)[:, None] * way
                move += (self._sum(self.c, off) - self._sum(self.d, off)) / self.many2
                move[fixed] = 0
                x += move
                if pairs.shape[1]:
                    way = x[pairs[1]] - x[pairs[0]]
                    now = np.maximum(np.linalg.norm(way, axis=1), 1e-12)
                    off = (np.minimum(now - self.thick, 0) / now * 0.4)[:, None] * way
                    hit = np.maximum(self._count(pairs[0]) + self._count(pairs[1]), 1)[:, None]
                    move = (self._sum(pairs[0], off) - self._sum(pairs[1], off)) / hit * 1.5
                    move[fixed] = 0
                    x += move
                if tree:
                    deep = np.minimum(np.einsum("ij,ij->i", x - place, out) - 0.8 * mm, 0)
                    deep[np.linalg.norm(x - place, axis=1) > 25 * mm] = 0
                    deep[fixed] = 0
                    x -= out * deep[:, None]
                if ground is not None:
                    x[:, 2] = np.maximum(x[:, 2], ground + 0.8 * mm)
            slow = np.zeros(self.n)
            if tree:
                slow[np.einsum("ij,ij->i", x - place, out) < 1.6 * mm] = self.grip
            if ground is not None:
                slow[x[:, 2] < ground + 1.6 * mm] = 0.7
            slow[fixed] = 0
            x -= (x - self.x) * slow[:, None]
            self.v = (x - self.x) / dt
            fast = np.linalg.norm(self.v, axis=1, keepdims=True)
            self.v *= np.minimum(1, 4000 * mm / np.maximum(fast, 1e-12))
            self.x = x
        return self.x.copy()
