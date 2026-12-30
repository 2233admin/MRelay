# SPDX-License-Identifier: GPL-3.0-only
"""Thick stuff, drop by drop: squirted or dripped, it lands, sticks, slides, hangs, draws a thread and snaps.

A drop that lies on the thing is kept as a place ON it, so it cannot go through. In the air the stream is a
chain of small pieces that holds together until it is drawn too thin. Nothing comes on a beat: how long a
squeeze lasts, how hard it is and where it points all wander, and the cloth holds here more, there less.

Everything here is in metres and seconds, upright along z. After the look of Sakura Rabbit's liquids; all code
is our own.
"""

import math

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

DT, DOWN = 1 / 240, np.array([0.0, 0.0, -1.0])
G = 9.81 * DOWN
SKIN = 0.045  # what holds a thread together, N/m
NOWHERE = (0, 0, 0, 0.0, 0.0, 0.0)


def unit(x):
    return x / max(math.sqrt(float(x @ x)), 1e-12)


class Surface:
    """The thing the stuff lands on, as it stands now, a little thicker where something is worn on it."""

    def __init__(self, points, normals, tris, lift=0.0):
        self.points, self.normals, self.tris, self.lift = points, normals, tris, lift
        self.outer = points + normals * lift
        self.tree = BVHTree.FromPolygons(self.outer.tolist(), tris.tolist())

    def _read(self, place, tri):
        ids = self.tris[tri]
        a, b, c = self.outer[ids]
        p = np.array(place)
        whole = np.cross(b - a, c - a)
        size = max(float(whole @ whole), 1e-30)
        u = float(np.cross(c - b, p - b) @ whole) / size
        v = float(np.cross(a - c, p - c) @ whole) / size
        share = (u, v, 1 - u - v)
        out = unit(
            share[0] * self.normals[ids[0]]
            + share[1] * self.normals[ids[1]]
            + share[2] * self.normals[ids[2]]
        )
        return p, out, (*(int(k) for k in ids), *share)

    def on(self, p):
        """(the nearest place, the way out, its triangle and the shares of its corners)"""
        place, _, tri, _ = self.tree.find_nearest(p)
        return self._read(place, tri)

    def hit(self, a, b):
        """Where the way from a to b meets it first."""
        way = b - a
        far = math.sqrt(float(way @ way))
        if far < 1e-9:
            return None
        place, _, tri, _ = self.tree.ray_cast(Vector(a), Vector(way / far), far)
        return None if place is None else self._read(place, tri)

    def below(self, p):
        """Whether the thing itself lies straight under this place."""
        return self.tree.ray_cast(Vector(p + 0.004 * DOWN), Vector(DOWN))[0] is not None


class Drop:
    def __init__(self, dice, size, mode="fall"):
        self.V, self.mode, self.age, self.gone, self.u = size, mode, 0.0, 0.0, 0.0
        self.p, self.v, self.n, self.way = np.zeros(3), np.zeros(3), np.array([0, 0, 1.0]), DOWN
        self.squash, self.squash_v, self.hard, self.small, self.chain = 0.0, 0.0, 0.0, False, 0
        self.start, self.last = 0.0, None
        self.slip = dice.lognormal(0, 0.35)
        self.lobes = dice.normal(0, 1, 5) * (0.10, 0.13, 0.10, 0.07, 0.05), dice.uniform(0, 6.28, 5)

    @property
    def r(self):
        return (3 * self.V / 4 / math.pi) ** (1 / 3)


# Places in a flat round pat, as (how far out, at what angle), from the tiniest to a broad one.
def _rays(rings):
    return np.array(
        [(0.0, 0.0)]
        + [
            (i / rings, 2 * np.pi * (j + 0.5 * (i % 2)) / (5 * i))
            for i in range(1, rings + 1)
            for j in range(5 * i)
        ]
    )


RAYS = {k: _rays(k) for k in (1, 2, 5, 9)}


def _rings(radius):
    return 1 if radius < 0.0010 else 2 if radius < 0.0016 else 5 if radius < 0.0032 else 9


class Flow:
    """Runs the stuff and says, frame by frame, what there is to draw."""

    def __init__(
        self, surface, nozzle, aim, floor, *, jet, seconds, seed, speed, mu, size, power, count, spread
    ):
        self.surface, self.nozzle, self.floor = surface, np.array(nozzle, float), floor
        self.aim, self.jet, self.speed, self.mu = np.array(aim, float), jet, speed, mu
        self.size, self.power, self.spread = size, power, spread
        self.dice, self.salt = np.random.default_rng(seed), seed * 977
        self.now, self.pieces, self.fresh = 0.0, 0, []
        self.pools, self.threads, self.cuts = [], [], 0
        self.film, self.many = np.zeros((1024, 12)), 0  # place, way out, radius, when, then its triangle
        self.film_on = []
        self.drops, self.squeezes = [], []
        self.suds, self.steps = None, 0
        if jet:
            self._plan_squeezes(seconds)
        elif count:
            self._plan_drops(count, seconds)

    # -- when and how it comes ------------------------------------------------------------------------------

    def _plan_squeezes(self, seconds):
        """Some long, some only a spit, some close together, some after a wait."""
        dice, t = self.dice, 0.12
        last = max(0.2, seconds - min(1.6, 0.35 * seconds))
        while t < last:
            long = dice.uniform(0.03, 0.07) if dice.random() < 0.4 else dice.uniform(0.12, 0.34)
            self.squeezes.append((t, long, dice.uniform(0.7, 1.15), dice.normal(0, 1, 3)))
            t += long + (dice.uniform(0.06, 0.2) if dice.random() < 0.4 else dice.uniform(0.45, 1.0))

    def _plan_drops(self, count, seconds):
        dice = self.dice
        gaps = dice.exponential(1, count) * np.where(dice.random(count) < 0.35, 0.15, 1.5)
        when = np.cumsum(gaps) - gaps[0]
        when = 0.05 + when * 0.6 * seconds / max(when[-1], 1e-6)
        for t in when:
            d = Drop(dice, 0.17e-6 * self.size**3 * float(np.clip(dice.lognormal(0, 0.85), 0.15, 5)), "wait")
            d.start = t
            d.p = self.nozzle + dice.normal(0, 1, 3) * (self.spread, self.spread, 0)
            d.v = np.array([*dice.normal(0, 0.02, 2), -0.05])
            self.drops.append(d)

    def _noise(self, x, y, z, size, salt):
        """Smooth, 0..1, and always the same at the same place."""
        x, y, z = x / size, y / size, z / size
        i, j, k = math.floor(x), math.floor(y), math.floor(z)
        x, y, z = x - i, y - j, z - k
        x, y, z = x * x * (3 - 2 * x), y * y * (3 - 2 * y), z * z * (3 - 2 * z)
        out, seed = 0.0, (salt + self.salt) * 2654435761
        for a, wx in ((i, 1 - x), (i + 1, x)):
            for b, wy in ((j, 1 - y), (j + 1, y)):
                for c, wz in ((k, 1 - z), (k + 1, z)):
                    h = (a * 73856093 ^ b * 19349663 ^ c * 83492791 ^ seed) & 0xFFFFFFFF
                    h = (h ^ h >> 15) * 2246822519 & 0xFFFFFFFF
                    h = (h ^ h >> 13) * 3266489917 & 0xFFFFFFFF
                    out += (h ^ h >> 16) / 4294967295 * wx * wy * wz
        return out

    def _squirt(self):
        """The stream leaves the nozzle in small pieces, each with its own speed and way."""
        for k, (start, long, hard, off) in enumerate(self.squeezes):
            if not start <= self.now < start + long:
                continue
            a = (self.now - start) / long
            push = hard * min(1, a / 0.10 + 0.80) * (1 - 0.75 * max(0, a - 0.6) / 0.4)
            for i in range(4):
                t = self.now + DT * i / 4

                def sway(size, salt, t=t, k=k):
                    return 2 * self._noise(t, k * 7.3, 0.0, size, salt) - 1

                self.pieces += 1
                if sway(0.021, 11) > 0.68:  # a gulp of air
                    self.pieces += 5
                    continue
                v = self.power * push * (1 + 0.10 * sway(0.05, 12) + 0.05 * sway(0.008, 13))
                to = self.aim + self.spread * off * (0.6, 0.6, 0.55)
                to = to + self.spread * np.array([sway(0.16, 14), sway(0.2, 15), sway(0.13, 16)])
                # Thrown as high as it takes to come down on the mark at full power.
                time = math.sqrt(float((to - self.nozzle) @ (to - self.nozzle))) / self.power
                way = (to - self.nozzle) / time - 0.5 * G * time
                size = max(0.15, 1 + 0.8 * sway(0.019, 17) + 0.35 * sway(0.07, 18)) * (0.55 + 0.45 * push)
                d = Drop(self.dice, 1.3e-8 * self.size**3 * size)
                d.v = way * (v / self.power) + self.dice.normal(0, 0.004, 3)
                # The first of them is the furthest on its way.
                d.p, d.chain = self.nozzle + d.v * DT * (3 - i) / 4, self.pieces
                self.fresh.append(d)

    # -- what becomes of it ---------------------------------------------------------------------------------

    def _settle(self, x, size):
        for q in self.pools:
            if math.hypot(q["p"][0] - x[0], q["p"][1] - x[1]) < q["R"] * 1.5:
                q["p"] = (q["p"] * q["V"] + x[:2] * size) / (q["V"] + size)
                q["V"] += size
                return
        self.pools.append({"p": np.array(x[:2]), "V": size, "R": (3 * size / 4 / math.pi) ** (1 / 3) * 0.9})

    def _wet(self, d, radius):
        if self.many == len(self.film):
            self.film = np.concatenate([self.film, np.zeros_like(self.film)])
        self.film[self.many, :8] = (*d.p, *d.n, radius, self.now)
        self.film_on.append(d.on)
        self.many += 1

    def _land(self, d, x, n, on):
        """What flies off when it lands: the harder and bigger, the more."""
        dice, speed = self.dice, math.sqrt(float(d.v @ d.v))
        hit = -float(d.v @ n) + 0.35 * speed
        d.hard = min(1.6, max(0.0, hit) * (d.V / 0.2e-6) ** 0.33)
        for _ in range(0 if d.small else dice.poisson((0.10 if d.chain else 0.55) * d.hard**2)):
            e = Drop(dice, min(d.V * 0.05, 1e-9 * dice.lognormal(math.log(1.6), 0.9)))
            t = dice.normal(0, 1, 3)
            t = unit(t - (t @ n) * n)
            e.small, e.p = True, x + n * d.r * 1.3 + t * d.r * 0.8
            e.v = (t * dice.uniform(0.06, 0.28) + n * dice.uniform(0.15, 0.5)) * hit + 0.25 * (
                d.v - (d.v @ n) * n
            )
            self.fresh.append(e)
        d.mode, d.p, d.n, d.on, d.age, d.u = "slide", x, n, on, 0.0, 0.0
        d.squash_v = -min(speed, 1.5) * 9

    def _fall(self, d):
        d.age += DT
        d.v = d.v + G * DT
        before, d.p = d.p, d.p + d.v * DT
        if d.mode == "fall":
            met = self.surface.hit(before, d.p + unit(d.v) * d.r * 0.8)
            if met and d.v @ met[1] < 0:
                self._land(d, *met)
                return
        if d.p[2] < self.floor + d.r * 0.6:
            self._settle(d.p, d.V)
            d.mode = "done"

    def _slide(self, d):
        d.squash_v += (-900 * d.squash - 26 * d.squash_v) * DT  # a soft, damped spring
        d.squash = min(0.35, max(-0.45, d.squash + d.squash_v * DT))
        d.age += DT
        along = DOWN + d.n[2] * d.n
        steep = math.sqrt(float(along @ along))
        down = unit(along)
        side = np.cross(d.n, down)
        x, y, z = d.p.tolist()
        grip = 0.35 + 1.9 * self._noise(x, y, z, 0.011, 0) ** 1.6 + 0.8 * self._noise(x, y, z, 0.0035, 1) ** 2
        a, b = (d.p - side * 0.004).tolist(), (d.p + side * 0.004).tolist()
        turn, wet = 2.6 * (self._noise(*a, 0.009, 2) - self._noise(*b, 0.009, 2)), 1.0
        # It leans to where something ran before, and runs easier there.
        film = self.film[: self.many]
        off = film[:, :3] - d.p
        near = ((off * off).sum(1) < 4.9e-5) & (self.now - film[:, 7] > 0.35) & (off @ down > 0)
        if near.any():
            wet = 2.0
            turn += 0.3 * float(np.clip(off[near] @ side / 0.004, -1, 1).sum())
        turn = min(1.5, max(-1.5, turn))
        need = 0.050e-6 * grip * (1.0 if d.u < 0.004 else 0.45) / wet  # harder to set off than to keep going
        want = 0.0
        if d.V * steep > need and d.age > 0.12:
            want = self.speed * d.slip * (d.V / 0.25e-6) ** 0.67 * steep * wet / grip * 1.1
        d.u += (want - d.u) * DT / (0.18 if want > d.u else 0.06)
        d.way = unit(d.way + (down + side * turn - d.way) * min(1, DT / 0.08))
        if d.u > 1e-6:
            place, d.n, d.on = self.surface.on(d.p + d.way * d.u * DT)
            d.gone += math.sqrt(float((place - d.p) @ (place - d.p)))
            d.p = place
        if d.last is None or (d.last - d.p) @ (d.last - d.p) > 4.9e-7:
            x, y, z = d.p.tolist()
            if d.last is not None:
                d.V -= min(d.V * 0.06, 3.7e-7 * d.r * self._noise(x, y, z, 0.006, 3))
            d.last = d.p
            # A thin run all the way, thicker in places, and here and there it breaks off.
            left = (
                0.95 * self._noise(x, y, z, 0.0055, 4) - 0.05 + 0.35 * (self._noise(x, y, z, 0.0021, 5) - 0.5)
            )
            left = max(left, 0.33) if self._noise(x, y, z, 0.009, 6) > 0.3 else 0.0
            self._wet(d, d.r * min(0.9, left))
        if d.n[2] < -0.40 and not self.surface.below(d.p):
            d.mode, d.long, d.long_v, d.neck = "hang", d.r * 0.9, 0.0, d.r * 0.75

    def _hang(self, d):
        heavy = 1040 * d.V
        around = 2 * math.pi * d.neck * SKIN
        pull = heavy * 9.81 - 3 * self.mu * math.pi * d.neck**2 * d.long_v / d.long - around
        d.long_v = max(0, d.long_v + pull / heavy * DT) if pull > 0 or d.long_v > 0 else 0
        # Short and thick it is stiff: there it goes at the speed its own toughness lets it.
        slow = max(0, (heavy * 9.81 - around) * d.long / (3 * self.mu * math.pi * d.neck**2))
        if slow < 1:
            d.long_v = min(d.long_v, slow)
        d.neck *= max(0, 1 - 0.5 * d.long_v / d.long * DT)
        d.long += d.long_v * DT
        tip = d.p[2] - d.long
        thread = {"a": d.p, "on": d.on, "lift": d.n, "t": self.now}
        if tip < self.floor + d.r * 0.5:
            foot = np.array([d.p[0], d.p[1], self.floor])
            self._settle(foot, d.V * 0.9)
            foot[2] += 0.0008
            self.threads.append(thread | {"b": foot, "r": max(d.neck, 0.00035), "cut": None})
            self._wet(d, d.r * 0.7)
            d.mode = "done"
        elif d.neck < 0.00012:
            end = np.array([d.p[0], d.p[1], tip])
            self.threads.append(thread | {"b": end - DOWN * d.r, "r": 0.00016, "cut": self.now})
            self._wet(d, d.r * 0.6)
            d.mode, d.p, d.v = "loose", end, np.array([0, 0, -d.long_v])

    def _join(self):
        """Drops that touch run together; big ones only once they have lain there a while."""
        lie = [d for d in self.drops if d.mode in ("slide", "hang")]
        if len(lie) < 2:
            return
        at, r = np.array([d.p for d in lie]), np.array([d.r for d in lie])
        off = at[:, None] - at[None]
        close = (off * off).sum(-1) < (0.8 * (r[:, None] + r[None])) ** 2
        for i, j in np.argwhere(np.triu(close, 1)).tolist():
            d, e = lie[i], lie[j]
            if "done" in (d.mode, e.mode) or (d.small and e.small):
                continue
            if d.mode == e.mode == "slide":
                reach = 0.75 if 0.3e-6 * self.size**3 > d.V + e.V or min(d.age, e.age) > 0.5 else 0.35
                if (d.p - e.p) @ (d.p - e.p) > (reach * (d.r + e.r)) ** 2:
                    continue
                big, little = (d, e) if d.V >= e.V else (e, d)
                big.p, big.n, big.on = self.surface.on(
                    (big.p * big.V + little.p * little.V) / (big.V + little.V)
                )
                big.squash_v += 4
            else:
                big, little = (d, e) if d.mode == "hang" else (e, d)
                if little.mode == "hang" and little.long > 0.006:
                    continue
            big.V += little.V
            little.mode = "done"

    def step(self):
        if self.jet:
            self._squirt()
        self.drops = [d for d in self.drops if d.mode != "done"] + self.fresh
        self.fresh = []
        for d in self.drops:
            if d.mode == "wait":
                if self.now >= d.start:
                    d.mode = "fall"
            elif d.mode in ("fall", "loose"):
                self._fall(d)
            elif d.mode == "slide":
                self._slide(d)
            elif d.mode == "hang":
                self._hang(d)
        self._join()
        for h in self.threads:
            if h["cut"] is None:
                h["r"] *= math.exp(-DT / 0.32)
                h["cut"] = self.now if h["r"] < 0.00009 else None
        for q in self.pools:
            q["R"] += (1.55 * (3 * q["V"] / 4 / math.pi) ** (1 / 3) - q["R"]) * DT / 0.12
        self.now += DT
        self.steps += 1
        if self.suds and self.steps % 3 == 0:
            some = [d for d in self.drops if d.mode in ("fall", "slide", "hang")]
            at = np.array([d.p for d in some]).reshape(-1, 3)
            fast = np.array([math.sqrt(float(d.v @ d.v)) if d.mode == "fall" else 0.0 for d in some])
            self.suds.step(3 * DT, (at, np.array([d.r for d in some]), fast))

    # -- what there is to draw ------------------------------------------------------------------------------

    def _pat(self, d, out):
        """Stuff lying on the thing: round and thick in front, drawn out behind."""
        q = 1 + d.squash
        a, high = d.r * 1.32 / math.sqrt(max(q, 0.3)), d.r * 0.95 * q
        rings = _rings(a)
        rays = RAYS[rings]
        far, angle = rays[:, 0], rays[:, 1]
        fresh = (0.35 + 2.4 * d.hard * (0.35 + 0.65 * math.exp(-d.age / 0.5))) * math.exp(-d.gone / 0.02)
        size, shift = d.lobes
        edge = np.clip(sum(size[i] * np.cos((i + 2) * angle + shift[i]) for i in range(5)) * fresh, -0.5, 1.1)
        tail = min(2.2, d.gone / 0.012) * min(1, 0.3 + d.u / 0.03)
        ahead = d.way - (d.way @ d.n) * d.n
        if ahead @ ahead < 1e-12:  # it came straight down on the flat: any way along the surface will do
            ahead = np.cross(d.n, (1.0, 0, 0) if abs(d.n[0]) < 0.9 else (0, 1.0, 0))
        ahead = unit(ahead)
        side = np.cross(d.n, ahead)
        long, wide = far * np.cos(angle), far * np.sin(angle)
        back = np.maximum(-long, 0)
        a = a * (1 + edge * far**2)
        spots = d.p + np.outer(a * (long - back * tail), ahead)
        spots = spots + np.outer(a * wide * (1 - 0.55 * back * min(tail, 1)), side)
        k = high * np.sqrt(np.maximum(1 - far**2, 0.03)) * (1 + 0.5 * edge) * (1 - 0.45 * back * min(tail, 1))
        # Fewer places than a broad pat needs would leave dimples: they are as large as the gaps between.
        gap = d.r * 1.32 / rings
        for spot, h in zip(spots, k.tolist(), strict=True):
            x, n, on = self.surface.on(spot)
            lift = h * 0.35
            out.append(
                (*(x + n * lift), max(h * 0.75, min(0.00055, high * 0.5), 0.5 * gap), 1.0, lift, 0, on)
            )

    def _tube(self, a, b, radii, hold, group, on, out):
        """A thread as places along a line; it goes with the thing where it hangs, below less and less."""
        many = len(radii)
        for i, r in enumerate(radii):
            s = i / (many - 1)
            out.append((*(a + (b - a) * s), r, hold[0] + (hold[1] - hold[0]) * s, 0.0, group, on))

    def _bead(self, d, number, w):
        """How thick the stream is at one of its pieces: beads here and there, long smooth runs between."""
        some = min(1, max(0, 2.6 * self._noise(number, 0, 0, 13.7, 22) - 0.75))
        much = (
            some
            * 2.2
            * self._noise(number, 0, 0, 2.3, 21) ** 4
            * (0.6 + 1.1 * self._noise(number, 0, 0, 5.3, 23))
        )
        return w * (0.85 + 0.3 * self._noise(number, 0, 0, 6.1, 24)) + max(0, 1.1 * d.r - w) * min(1.2, much)

    def draw(self):
        """Rows of (x, y, z, radius, how far it goes with the thing, height over it, thread, triangle)."""
        out, group = [], 0
        air = {d.chain: d for d in self.drops if d.mode == "fall" and d.chain}
        held = set()
        for c, d in air.items():
            e = air.get(c + 1)
            if e is None or (d.p - e.p) @ (d.v + e.v) <= 0:  # overtaken: no longer one string
                continue
            gap = math.sqrt(float((e.p - d.p) @ (e.p - d.p)))
            w = math.sqrt((d.V + e.V) / 2 / math.pi / max(gap, 1e-4))
            if w < 0.0003 * self.size:  # drawn too thin: it has snapped
                continue
            many = max(2, int(gap / 0.0005))
            ra, rb = (self._bead(q, n, w) for q, n in ((d, c), (e, c + 1)))
            for i in range(many):
                t = i / many
                r = min(ra + (rb - ra) * t, w * 1.35)
                r += (ra - min(ra, w * 1.35)) * math.exp(-((t * gap / 0.0009) ** 2))
                out.append((*(d.p + (e.p - d.p) * t), r, 0.0, 0.0, 0, NOWHERE))
            held.add(c)
        for d in self.drops:
            if d.mode in ("fall", "loose") and d.chain not in held:
                # Just let go it still has a tail; falling, it draws itself round.
                back = unit(d.v) * d.r * (0.35 + 1.5 * math.exp(-d.age / 0.05))
                for i in range(8):
                    t = i / 7
                    size = d.r * (1 - t) ** 1.15 * 0.97 + 0.0002
                    out.append((*(d.p - back * t), size, 0.0, 0.0, 0, NOWHERE))
            elif d.mode == "slide":
                self._pat(d, out)
            elif d.mode == "hang":
                top, end = d.p - DOWN * 0.001, d.p + DOWN * d.long
                s = np.linspace(0, 1, 40)
                z = top[2] + (end[2] - top[2]) * s
                h = (z - end[2]) / d.r
                round_ = d.r * np.sqrt(np.maximum(1 - np.clip(h, -1, 1) ** 2, 0))
                radii = np.where(h < 0.5, round_, d.r * 0.866 * np.exp(-(h - 0.5) * 1.15))
                radii = np.maximum(radii, d.r * 0.9 * np.exp(-(top[2] - z) / (d.r * 0.55)))
                radii = np.maximum(radii, d.neck)
                group += 1
                self._tube(top, end, radii.tolist(), (1, 1), group, d.on, out)
                for at, r in zip(z.tolist(), radii.tolist(), strict=True):
                    if r > 0.0007:
                        out.append((d.p[0], d.p[1], at, r, 1.0, 0.0, 0, d.on))
        for row, on in zip(self.film[: self.many].tolist(), self.film_on, strict=True):
            r = row[6] * (0.27 + 0.33 * math.exp(-(self.now - row[7]) / 0.7))
            if row[6] >= 0.0005:
                lift = -0.3 * r
                out.append((*(row[k] + row[k + 3] * lift for k in range(3)), r, 1.0, lift, 0, on))
        for q in self.pools:
            rays = RAYS[_rings(q["R"])]
            high = 1.24 * q["V"] / (math.pi * q["R"] ** 2)
            for far, angle in rays.tolist():
                h = high * math.sqrt(max(1 - far * far, 0.05))
                x, y = q["p"][0] + far * q["R"] * math.cos(angle), q["p"][1] + far * q["R"] * math.sin(angle)
                out.append((x, y, self.floor + h * 0.2, max(h * 0.8, 0.0004), 0.0, 0.0, 0, NOWHERE))
        for h in self.threads:
            a, b = h["a"], h["b"]
            long, s = math.sqrt(float((b - a) @ (b - a))), np.linspace(0, 1, 32)

            def end(x, long=long):
                return 0.0022 * np.exp(-x * long / 0.004)

            if h["cut"] is None:
                group += 1
                radii = h["r"] + end(s) + end(1 - s)
                self._tube(a, b, radii.tolist(), (1, 0), group, h["on"], out)
                continue
            k = (self.now - h["cut"]) / 0.10
            if k < 1:  # it draws back to both its ends
                m = 0.5 * (1 - k) ** 2
                bead = 0.0007 * k * np.exp(-(((1 - s) * m * long / 0.0012) ** 2))
                group += 2
                self._tube(
                    a, a + (b - a) * m, (0.0001 + end(s) + bead).tolist(), (1, 1), group - 1, h["on"], out
                )
                self._tube(b, b + (a - b) * m, (0.0001 + end(s)).tolist(), (0, 0), group, NOWHERE, out)
        if self.suds:
            out.extend(self.suds.rows())
        return out
