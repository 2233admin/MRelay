# SPDX-License-Identifier: GPL-3.0-only
"""A heap of soap bubbles that lives: they lean on each other, creep down, are pushed aside, burst, drift off.

Each bubble is a ball with next to no weight. Those that touch hold on to each other a little flattened, those
on the thing stick to it and creep; whatever thick stuff runs into them shoves them away. When one bursts the
rest move into the gap. In metres and seconds, like drops.py; all code is our own.
"""

import math

import numpy as np

SMALL = 0.0010  # below this they are too fine to be seen one by one: white froth
WALLS = 8  # how many flat walls one bubble may share with others
SQUEEZE = 0.80  # how near two that touch come, in parts of their radii


class Suds:
    def __init__(self, surface, spot, wide, count, floor, seed, big=1.0, leave=1.6):
        self.big, self.leave = big, leave
        self.surface, self.floor, self.dice = surface, floor, np.random.default_rng(seed + 4711)
        dice = self.dice
        place, out, _ = surface.on(np.asarray(spot, float))
        self.r = big * np.clip(dice.lognormal(math.log(0.0016), 0.55, count), 0.0007, 0.0070)
        # No more than the heap has room for, or they would burst out of it.
        room = 0.6 * wide**3 / 2
        fits = max(1, int(np.searchsorted(np.cumsum((SQUEEZE * self.r) ** 3), room)))
        self.r = self.r[:fits]
        count = len(self.r)
        # Strewn through a dome over the spot, then left to find their places before anything is shown.
        way = dice.normal(0, 1, (count, 3))
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        up = way @ out
        way += np.where(up < 0, -2 * up, 0)[:, None] * out
        self.x = place + way * (wide * dice.random(count) ** (1 / 3))[:, None] + out * 0.001
        self.v, self.free = np.zeros((count, 3)), np.zeros(count, bool)
        self.left, self.now = np.full(count, np.inf), 0.0
        self.sway = dice.uniform(0, 6.28, (count, 3))
        self.burst = 0
        self._look()
        for _ in range(160):
            self._move(1 / 80, None, calm=True)
        self.v[:] = 0
        self.now = 0.0

    def _look(self):
        """The nearest place on the thing for every bubble."""
        find, s = self.surface.tree.find_nearest, self.surface
        hits = [find(p) for p in self.x.tolist()]
        self.place = np.array([h[0] for h in hits]).reshape(-1, 3)
        self.tri = s.tris[np.array([h[2] for h in hits], int)]
        a, b, c = (s.outer[self.tri[:, k]] for k in range(3))
        whole = np.cross(b - a, c - a)
        size = np.maximum((whole * whole).sum(1), 1e-30)
        u = (np.cross(c - b, self.place - b) * whole).sum(1) / size
        v = (np.cross(a - c, self.place - c) * whole).sum(1) / size
        self.share = np.stack([u, v, 1 - u - v], 1)
        out = np.einsum("ij,ijk->ik", self.share, s.normals[self.tri])
        self.out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

    def _keep(self, stay):
        for name in ("x", "v", "r", "free", "left", "sway", "place", "tri", "share", "out"):
            setattr(self, name, getattr(self, name)[stay])

    def _move(self, dt, goo, calm=False):
        x, r = self.x, self.r
        if not len(r):
            return
        before = x.copy()
        breath = np.sin(self.now * np.array([2.1, 2.9, 3.7]) + self.sway)
        self.v += (np.array([0, 0, -0.35]) + 0.35 * breath) * dt
        if self.free.any():  # hardly heavier than air: carried off by the least draught
            f = self.free
            to = np.array([0.012, -0.010, 0.055]) + 0.035 * breath[f]
            self.v[f] += (to - self.v[f]) * min(1, 5 * dt)
        x = x + self.v * dt
        near = x[:, None] - x[None]
        apart = np.sqrt((near * near).sum(-1))
        both = r[:, None] + r[None]
        i, j = np.nonzero(np.triu(apart < 1.25 * both, 1))
        held = ~(self.free[i] | self.free[j])
        weight = r**2
        for _ in range(4):
            off = x[i] - x[j]
            far = np.maximum(np.sqrt((off * off).sum(1)), 1e-9)
            touch = both[i, j]
            lack = SQUEEZE * touch - far  # above nought they are too near, below they have drawn apart
            pull = np.where(lack > 0, 0.45 * lack, np.where(held & (far < 1.1 * touch), 0.12 * lack, 0))
            step = off / far[:, None] * pull[:, None]
            total = weight[i] + weight[j]
            many = np.maximum(np.bincount(np.r_[i, j], minlength=len(r)), 1)
            move = np.zeros_like(x)
            for k in range(3):
                move[:, k] = np.bincount(i, step[:, k] * weight[j] / total * 2, len(r))
                move[:, k] -= np.bincount(j, step[:, k] * weight[i] / total * 2, len(r))
            x = x + move / np.minimum(many, 3)[:, None]
        if goo is not None and len(goo[0]):
            at, size, fast = goo
            off = x[:, None] - at[None]
            far = np.maximum(np.sqrt((off * off).sum(-1)), 1e-9)
            deep = 0.85 * r[:, None] + 1.15 * size[None] - far
            who = deep.argmax(1)
            row = np.arange(len(r))
            hit = deep[row, who] > 0
            x[hit] += (off[row, who] / far[row, who][:, None] * deep[row, who][:, None])[hit]
            # What falls in from above bursts some of those it meets.
            hard = hit & (fast[who] > 0.4) & (self.dice.random(len(r)) < 0.35)
            self.left[hard] = 0.0
        self.x = x
        self._look()
        high = ((x - self.place) * self.out).sum(1)
        want = 0.75 * r
        sticks = ~self.free & (high < 1.25 * r)
        lift = np.where(high < want, want - high, np.where(sticks, 0.3 * (want - high), 0))
        x = x + self.out * lift[:, None]
        # On the thing it creeps: only a little of what it would slide.
        slid = x - before
        along = slid - (slid * self.out).sum(1)[:, None] * self.out
        x = x - along * np.where(sticks, 0.5 if calm else 0.94, 0)[:, None]
        low = self.floor + 0.75 * r
        down = x[:, 2] < low
        x[down, :2] = before[down, :2] + 0.2 * (x[down, :2] - before[down, :2])
        x[:, 2] = np.maximum(x[:, 2], low)
        self.v = (x - before) / dt * math.exp(-(14 if calm else 5) * dt)
        speed = np.linalg.norm(self.v, axis=1, keepdims=True)
        self.v *= np.minimum(1, 0.6 / np.maximum(speed, 1e-9))
        self.x = x
        self.now += dt

    def step(self, dt, goo=None):
        self._move(dt, goo)
        dice, r = self.dice, self.r
        if not len(r):
            return
        # The large ones have the thinnest skin.
        self.left -= dt
        gone = (self.left <= 0) | (dice.random(len(r)) < dt * 0.035 * (r / self.big / 0.003) ** 1.5)
        if dice.random() < dt * self.leave:
            high = ((self.x - self.place) * self.out).sum(1)
            ready = ~self.free & ~gone & (r > 0.0022 * self.big)
            if ready.any():  # one of the highest of those that can go; those in the air do not count
                k = dice.choice(np.flatnonzero(ready & (high >= np.quantile(high[ready], 0.8))))
                self.free[k], self.left[k] = True, dice.uniform(1.2, 3.5)
                self.v[k] += self.out[k] * 0.12 + (0, 0, 0.08)
        self.burst += int(gone.sum())
        if gone.any():
            self._keep(~gone)

    def walls(self):
        """From the middle of each bubble to the flat walls it shares with others: (n, WALLS, 3)."""
        x, r = self.x, self.r
        given = np.zeros((len(r), WALLS, 3))
        if len(r) < 2:
            return given
        off = x[None] - x[:, None]
        far = np.sqrt((off * off).sum(-1))
        np.fill_diagonal(far, np.inf)
        far = np.maximum(far, 1e-9)
        deep = r[:, None] + r[None] - far
        froth = r < SMALL
        deep[froth] = deep[:, froth] = -1.0  # froth runs together into one body and has none
        # Where two balls meet lies the wall, a little on this side so that the two do not lie in one another.
        away = (far**2 + r[:, None] ** 2 - r[None] ** 2) / (2 * far)
        # A small one on a large one is left about half a ball; one quite inside another keeps its shape.
        deep[away < -0.5 * r[:, None]] = -1.0
        away = np.maximum(away, 0.08 * r[:, None])
        who = np.argsort(-deep, 1)[:, :WALLS]
        row = np.arange(len(r))[:, None]
        some = given[:, : who.shape[1]]
        some[:] = off[row, who] / far[row, who][..., None] * (0.985 * away[row, who])[..., None]
        some[deep[row, who] <= 0] = 0.0
        return given

    def rows(self):
        """For Flow.draw: bubbles are thread -1, froth is thread -2."""
        high = ((self.x - self.place) * self.out).sum(1)
        kind = np.where(self.r < SMALL, -2, -1)
        size = np.where(kind == -2, self.r * 1.25, self.r)
        walls = self.walls()
        for k in range(len(self.r)):
            on = (*self.tri[k].tolist(), *self.share[k].tolist())
            hold = 0.0 if self.free[k] else 1.0
            yield (*self.x[k].tolist(), float(size[k]), hold, float(high[k]), int(kind[k]), on, walls[k])
