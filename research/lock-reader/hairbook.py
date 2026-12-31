"""Endless drawings of hair whose answer is known: which lock every pixel belongs to, which lines are
borders of locks and which are only strokes inside one, what lies in front, which way the hair runs.

No model of anybody is in it. The hair is grown from rules (a whorl, a fringe that shares the forehead,
side locks that hook to the cheek, a long fall that divides into tips, strands that cross) and painted
the way anime is: flat tones, a band of light with a ragged edge, outlines that swell, fade and break
off. Units: the radius of the head is 1, x to the right of the picture seen from the front, y away from
the eye, z up."""

from __future__ import annotations

import itertools
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROWS, SIDE = 30, 5  # rings along a lock, points across one of its two faces


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


class Hair:
    def __init__(self, seed):
        self.r = r = np.random.default_rng(seed)
        self.head = np.array([r.uniform(0.76, 0.92), r.uniform(0.86, 1.02), 1.0])
        self.puff = r.uniform(0.08, 0.26)
        self.whorl = np.array(
            [r.uniform(-0.25, 0.25), r.uniform(-0.45, 0.15)]
        )  # where the hair comes from: x, y
        self.locks = []
        self.fringe()
        self.sides()
        self.back()
        self.loose()

    # -------------------------------------------------- where hair runs
    def path(
        self, turn, end, off=0.0, bow=0.0, wave=0.0, many=1.0, curl=0.0, flare=0.0, phase=0.0, start=0.05
    ):
        """From the whorl over the head in direction `turn` (0 front, + right in the picture) down to height
        `end`; below the widest place it hangs. Points and the way out of the head at each of them."""
        t = np.linspace(0, 1, 160)
        a = np.radians(turn + bow * (smooth(t * 1.1) - 0.4))
        shell = self.head + self.puff + off
        way = np.stack([np.sin(a), -np.cos(a)], 1)
        begin = self.whorl * shell[:2]
        # over the skull: from the whorl out to the rim, then down
        p = np.zeros((160, 3))
        rim = way * shell[:2]
        s = np.sin(np.clip(t * 2.2, 0, 1) * np.pi / 2)[:, None]
        p[:, :2] = begin * (1 - s) + rim * s
        inside = np.clip(1 - ((p[:, :2] / shell[:2]) ** 2).sum(1), 0, None)
        p[:, 2] = np.sqrt(inside) * shell[2]
        low = t > 1 / 2.2
        down = (t[low] - 1 / 2.2) / (1 - 1 / 2.2)
        p[low, 2] = -down * (0.0 - end) if end < 0 else p[low, 2]
        if end >= 0:  # it stops on the head
            stop = np.argmax((p[:, 2] < end) & (t > 0.2)) or 159
            p = p[: stop + 1]
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        u = np.linspace(start, 1, ROWS)
        p = np.stack([np.interp(u * far[-1], far, p[:, k]) for k in range(3)], 1)
        below = np.clip(-p[:, 2], 0, None)
        face = np.clip(-p[:, 1] / shell[1], 0, 1)
        p[:, :2] *= (1 + flare * smooth(below / 2) - 0.10 * smooth(below / 0.8) * face)[:, None]
        out = unit(np.c_[p[:, :2] / shell[:2] ** 2, np.clip(p[:, 2], 0, None) / shell[2] ** 2] + 1e-9)
        along = unit(np.gradient(p, axis=0))
        side = unit(np.cross(along, out))
        swing = wave * smooth(below / 1.2) * np.sin(2 * np.pi * many * u + phase)
        depth = 0.5 * wave * smooth(below / 1.2) * np.cos(2 * np.pi * many * u + phase)
        hook = curl * smooth((u - 0.55) / 0.45) ** 1.5
        return p + side * (swing + hook)[:, None] + out * depth[:, None], out

    def add(self, line, out, wide, root=0.5, belly=0.45, tip=1.0, thick=0.25, kind=0):
        u = np.linspace(0, 1, ROWS)
        size = wide * np.where(
            u < belly, root + (1 - root) * smooth(u / belly), 1 - smooth((u - belly) / (1.001 - belly)) ** tip
        )
        size = np.maximum(size, 0.016)
        along = unit(np.gradient(line, axis=0))
        side = unit(np.cross(along, out))
        up = unit(np.cross(side, along))
        v = np.linspace(-1, 1, SIDE)
        high = thick * size[:, None] * (1 - np.abs(v) ** 2.2)
        front = (
            line[:, None] + side[:, None] * (size[:, None] * v / 2)[..., None] + up[:, None] * high[..., None]
        )
        back = (
            line[:, None]
            + side[:, None] * (size[:, None] * v / 2)[..., None]
            - up[:, None] * 0.4 * high[..., None]
        )
        self.locks.append((front, back, kind))

    # -------------------------------------------------- what grows
    def fringe(self):
        r = self.r
        if r.random() < 0.06:
            return
        many = r.integers(3, 12)
        wide = r.uniform(45, 85)
        cut = (
            np.sort(r.uniform(-1, 1, many - 1) * 0.35 + np.linspace(-1, 1, many + 1)[1:-1] * 1.0)
            if many > 1
            else []
        )
        cut = np.clip(np.r_[-1, cut, 1], -1, 1) * wide
        end, sweep, part = r.uniform(-0.45, 0.15), r.uniform(-22, 22), r.uniform(-0.6, 0.6) * wide
        parted = r.random() < 0.3
        for a, b in itertools.pairwise(cut):
            mid, share = (a + b) / 2, np.radians(max(b - a, 5))
            low = min(end + r.normal(0, 0.09) - 0.25 * abs(mid / wide) ** 2, -0.02)
            bow = sweep + r.normal(0, 7) + (np.sign(mid - part) * 14 if parted else 0)
            line, out = self.path(mid - bow * 0.3, low, r.uniform(0, 0.05), bow, curl=r.normal(0, 0.07))
            self.add(
                line,
                out,
                share * r.uniform(0.95, 1.35),
                r.uniform(0.2, 0.5),
                r.uniform(0.45, 0.75),
                r.uniform(0.9, 2.2),
                r.uniform(0.1, 0.3),
                1,
            )
            for _ in range(r.integers(0, 3)):  # its point is divided, or a strand has left it
                line, out = self.path(
                    mid + r.uniform(-0.5, 0.5) * (b - a),
                    low + r.uniform(-0.12, 0.12),
                    r.uniform(-0.01, 0.07),
                    bow + r.normal(0, 10),
                    curl=r.normal(0, 0.1),
                )
                self.add(
                    line,
                    out,
                    share * r.uniform(0.2, 0.6),
                    r.uniform(0.1, 0.5),
                    r.uniform(0.3, 0.7),
                    r.uniform(0.8, 2),
                    0.25,
                    1,
                )
        for _ in range(r.integers(0, 5)):  # strands that cross the others
            turn = r.uniform(-0.7, 0.7) * wide
            line, out = self.path(
                turn,
                end + r.uniform(-0.2, 0.1),
                r.uniform(0.05, 0.12),
                r.choice([-1, 1]) * r.uniform(15, 45),
                curl=r.normal(0, 0.1),
            )
            self.add(line, out, r.uniform(0.02, 0.12), 0.5, 0.5, 1, 0.3, 1)

    def sides(self):
        r = self.r
        both = r.random() < 0.7
        plan = [self.side_plan() for _ in range(r.integers(1, 6))]
        for sign in (-1, 1):
            for one in plan if both else [self.side_plan() for _ in range(r.integers(1, 6))]:
                turn, low, off, bow, curl, wide, root, belly, tip, wave, many = one
                turn = turn + r.normal(0, 2)
                line, out = self.path(
                    sign * turn, low, off, sign * bow, sign * wave, many, sign * curl, phase=r.uniform(0, 1)
                )
                self.add(line, out, wide, root, belly, tip, 0.22, 2)

    def side_plan(self):
        r = self.r
        long = r.random() < 0.4
        low = -r.uniform(1.2, 3.6) if long else -r.uniform(0.3, 1.15)
        return (
            r.uniform(48, 105),
            low,
            r.uniform(0.0, 0.1),
            r.normal(0, 8),
            r.normal(-0.08, 0.13),
            r.uniform(0.06, 0.5),
            r.uniform(0.2, 0.8),
            r.uniform(0.2, 0.7),
            r.uniform(0.8, 2),
            r.uniform(0, 0.3) * long,
            r.uniform(0.5, 2.5),
        )

    def back(self):
        r = self.r
        kind = r.random()
        low = -r.uniform(0.7, 1.4) if kind < 0.35 else -r.uniform(1.4, 5.0)
        wave, many, flare = (
            r.uniform(0, 0.42) ** 1.2 * (kind > 0.3),
            r.uniform(0.6, 2.6),
            r.uniform(-0.25, 0.45),
        )
        groups = r.integers(7, 18)
        edge = np.linspace(68, 292, groups + 1)
        edge[1:-1] += r.normal(0, 0.25, groups - 1) * 224 / groups
        for a, b in itertools.pairwise(edge):  # the cap behind everything, so that no scalp shows
            mid, share = (a + b) / 2, np.radians(b - a)
            line, out = self.path(mid, low * r.uniform(0.75, 0.95), -0.05, 0, wave * 0.5, many, 0, flare)
            self.add(line, out, share * 1.5, 0.6, 0.5, 2.5, 0.1, 4)
        phase = r.uniform(0, 6)
        for a, b in itertools.pairwise(edge):
            mid, share = (a + b) / 2, np.radians(b - a)
            line, out = self.path(
                mid,
                low * r.uniform(0.85, 1.05),
                r.uniform(0, 0.04),
                r.normal(0, 5),
                wave,
                many,
                r.normal(0, 0.2),
                flare,
                phase + r.normal(0, 0.9),
            )
            self.add(
                line,
                out,
                share * r.uniform(1.05, 1.45),
                r.uniform(0.3, 0.6),
                r.uniform(0.35, 0.65),
                r.uniform(0.9, 2.4),
                r.uniform(0.08, 0.25),
                3,
            )
            for _ in range(r.integers(0, 4)):
                line, out = self.path(
                    mid + r.uniform(-0.6, 0.6) * (b - a),
                    low * r.uniform(0.7, 1.15),
                    r.uniform(0.01, 0.09),
                    r.normal(0, 9),
                    wave * r.uniform(0.7, 1.6),
                    many * r.uniform(0.8, 1.3),
                    r.normal(0, 0.4),
                    flare,
                    phase + r.normal(0, 1.5),
                )
                self.add(
                    line,
                    out,
                    share * r.uniform(0.15, 0.6),
                    r.uniform(0.2, 0.6),
                    r.uniform(0.3, 0.7),
                    r.uniform(0.8, 2),
                    0.22,
                    3,
                )

    def loose(self):
        r = self.r
        for _ in range(r.integers(0, 7)):
            line, out = self.path(
                r.uniform(-180, 180),
                -r.uniform(0.3, 2.5),
                r.uniform(0.08, 0.2),
                r.normal(0, 18),
                r.uniform(0, 0.2),
                r.uniform(0.5, 2),
                r.normal(0, 0.35),
                r.uniform(0, 0.4),
            )
            self.add(line, out, r.uniform(0.012, 0.05), 0.8, 0.4, 1, 0.3, 5)
        if r.random() < 0.45:  # the one that stands up
            t = np.linspace(0, 1, ROWS)
            a = np.radians(r.uniform(120, 330)) * t ** r.uniform(0.8, 1.3)
            size, lean = r.uniform(0.25, 0.6), r.uniform(-0.5, 0.5)
            q = (
                np.c_[-np.sin(a), lean * np.sin(a / 2), 1 - np.cos(a)]
                * size
                * r.choice([-1, 1], 1)
                * [1, 1, 0]
                + np.c_[0 * a, 0 * a, (1 - np.cos(a)) * size]
            )
            top = np.r_[self.whorl * (self.head + self.puff)[:2], (self.head[2] + self.puff) * 0.93]
            self.add(
                top + q + np.c_[0 * a, 0 * a, 0.25 * smooth(t * 2)],
                np.tile([0.0, -1, 0], (ROWS, 1)),
                r.uniform(0.04, 0.12),
                0.5,
                0.4,
                1,
                0.3,
                5,
            )

    # -------------------------------------------------- triangles
    def mesh(self):
        points, tris, own, at = [], [], [], []
        n = 0
        q = np.arange(ROWS * SIDE).reshape(ROWS, SIDE)
        a, b, c, d = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
        t = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
        u, v = np.meshgrid(np.linspace(0, 1, ROWS), np.linspace(-1, 1, SIDE), indexing="ij")
        uv = np.stack([u.ravel(), v.ravel()], 1)
        for i, (front, back, _) in enumerate(self.locks):
            for part in (front, back):
                points.append(part.reshape(-1, 3))
                at.append(uv)
                tris.append(t + n)
                own.append(np.full(len(t), i))
                n += ROWS * SIDE
        return np.concatenate(points), np.concatenate(tris), np.concatenate(own), np.concatenate(at)


def ball(size, middle, many=28):
    a, b = np.meshgrid(np.linspace(0, np.pi, many), np.linspace(0, 2 * np.pi, 2 * many), indexing="ij")
    p = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3) * size + middle
    q = np.arange(many * 2 * many).reshape(many, 2 * many)
    a, b, c, d = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
    return p, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def eye(turn, nod, lean):
    a, b, c = np.radians([turn, nod, lean])
    flat, level, high = (
        np.array([np.cos(a), np.sin(a), 0]),
        np.array([np.sin(a), -np.cos(a), 0]),
        np.array([0, 0, 1.0]),
    )
    see = np.cos(b) * level + np.sin(b) * high
    rise = np.cos(b) * high - np.sin(b) * level
    return np.cos(c) * flat + np.sin(c) * rise, np.cos(c) * rise - np.sin(c) * flat, see


def blur(m, wide):
    """`m`: (height, width) or (height, width, channels)."""
    r = int(2.5 * wide) + 1
    k = torch.exp(-((torch.arange(-r, r + 1, device=m.device) / wide) ** 2) / 2)
    k = k / k.sum()
    q = (m[..., None] if m.ndim == 2 else m).permute(2, 0, 1)[:, None]
    q = F.conv2d(F.pad(q, (r, r, r, r), "replicate"), k[None, None, None])
    q = F.conv2d(q, k[None, None, :, None])[:, 0].permute(1, 2, 0)
    return q[..., 0] if m.ndim == 2 else q


def noise(r, n, cell, dev):
    """Soft random numbers -1..1."""
    many = n // cell + 3
    g = torch.tensor(r.uniform(-1, 1, (1, 1, many, many)), dtype=torch.float32, device=dev)
    return F.interpolate(g, size=(many * cell,) * 2, mode="bicubic")[0, 0, :n, :n].clamp(-1, 1)


def colour(h, s, v):
    k = (np.array([5, 3, 1]) + h * 6) % 6
    return v - v * s * np.clip(np.minimum(k, 4 - k), 0, 1)


def soft(x):
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def frontmost(xy, tri, n, chunk=12_000_000):
    """(number of the nearest triangle or -1, its corners' shares) at every pixel."""
    p = xy[tri]
    low = p[..., :2].amin(1).ceil().clamp(min=0).long()
    high = p[..., :2].amax(1).floor().clamp(max=n - 1).long()
    size = (high - low + 1).clamp(min=0)
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    den = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    many = size[:, 0] * size[:, 1] * (den.abs() > 1e-9)
    use = torch.nonzero(many)[:, 0]
    best = torch.full((n * n,), float("inf"), device=xy.device)
    who = torch.full((n * n,), -1, dtype=torch.long, device=xy.device)
    part = torch.cumsum(many[use], 0) // chunk
    for k in range(int(part[-1]) + 1 if len(use) else 0):
        t = use[part == k]
        count = many[t]
        which = torch.repeat_interleave(torch.arange(len(t), device=xy.device), count)
        nth = torch.arange(len(which), device=xy.device) - (torch.cumsum(count, 0) - count)[which]
        t = t[which]
        x, y = low[t, 0] + nth % size[t, 0], low[t, 1] + nth // size[t, 0]
        f = ((x - a[t, 0]) * (c[t, 1] - a[t, 1]) - (y - a[t, 1]) * (c[t, 0] - a[t, 0])) / den[t]
        g = ((b[t, 0] - a[t, 0]) * (y - a[t, 1]) - (b[t, 1] - a[t, 1]) * (x - a[t, 0])) / den[t]
        on = (f >= -1e-5) & (g >= -1e-5) & (f + g <= 1 + 1e-5)
        t, x, y, f, g = t[on], x[on], y[on], f[on], g[on]
        z = a[t, 2] * (1 - f - g) + b[t, 2] * f + c[t, 2] * g
        at = y * n + x
        best.scatter_reduce_(0, at, z, "amin")
        won = z <= best[at]
        who[at[won]] = t[won]
    who = who.view(n, n)
    y, x = torch.meshgrid(torch.arange(n, device=xy.device), torch.arange(n, device=xy.device), indexing="ij")
    a, b, c, den = a[who], b[who], c[who], den[who]
    f = ((x - a[..., 0]) * (c[..., 1] - a[..., 1]) - (y - a[..., 1]) * (c[..., 0] - a[..., 0])) / den
    g = ((b[..., 0] - a[..., 0]) * (y - a[..., 1]) - (b[..., 1] - a[..., 1]) * (x - a[..., 0])) / den
    f, g = torch.nan_to_num(f).clamp(0, 1), torch.nan_to_num(g).clamp(0, 1)
    return who, torch.stack([1 - f - g, f, g], -1), best.view(n, n)


def grow(seed):
    """All that is done with numbers in numpy: points, triangles and how the page is looked at."""
    hair = Hair(seed)
    r = np.random.default_rng([seed, 1])
    turn = r.choice([0, 0, 90, -90, 180, 45, -45, r.uniform(-180, 180)]) + r.normal(0, 6)
    right, up, see = eye(turn, r.normal(0, 7), r.normal(0, 7))
    p, t, own, at = hair.mesh()
    parts = [
        (*ball(hair.head * [0.97, 0.97, 1], np.zeros(3)), -2),
        (
            *ball(
                np.array([0.72, 0.62, 0.72]) * r.uniform(0.95, 1.1),
                np.array([0, -hair.head[1] + 0.66, -0.55]),
            ),
            -2,
        ),
        (*ball(np.array([0.28, 0.3, 0.9]), np.array([0, 0.15, -1.3])), -2),
        (*ball(np.array([1.15, 0.5, 1.7]), np.array([0, 0.25, -3.35])), -3),
    ]
    first = len(p)
    p = np.concatenate([p, *(q for q, *_ in parts)])
    for q, tri, who in parts:
        t, own = np.concatenate([t, tri + first]), np.r_[own, np.full(len(tri), who)]
        at = np.concatenate([at, np.zeros((len(q), 2))])
        first += len(q)
    kind = np.array([k for *_, k in hair.locks])
    return {"r": r, "p": p, "t": t, "own": own, "at": at, "kind": kind, "look": (right, up, see)}


def draw(grown, size=384, dev="cuda"):
    """One drawing and its answer: {"rgb", "lock" (-1 none), "near" (to the eye), "flow" (x, y to the tip)}."""
    r, kind = grown["r"], grown["kind"]
    right, up, see = grown["look"]
    n = 2 * size  # twice as fine, for soft lines
    wide = r.choice([r.uniform(2.4, 3.4), r.uniform(3.4, 7)])  # the width of the picture in radii of the head
    scale = n / wide
    middle = np.array([r.uniform(-0.2, 0.2), 0, r.uniform(0.1, 0.5) - max(wide - 2.6, 0) * 0.42])
    to = lambda m: torch.as_tensor(np.asarray(m), device=dev).float()  # noqa: E731
    p, at, t = to(grown["p"]), to(grown["at"]), torch.as_tensor(grown["t"], device=dev)
    q, right_, up_, see_ = p - to(middle), to(right), to(up), to(see)
    xy = torch.stack([n / 2 + q @ right_ * scale, n / 2 - q @ up_ * scale, -(q @ see_) * scale], 1)
    face, share, far = frontmost(xy, t, n)
    on = face >= 0
    who = torch.where(on, torch.as_tensor(grown["own"], device=dev)[face], -9)
    hit = t[face]
    mix = lambda m: (m[hit] * share[..., None]).sum(2)  # noqa: E731
    way = torch.linalg.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    normal = torch.zeros_like(p)
    for k in range(3):
        normal.index_add_(0, t[:, k], way)
    normal = F.normalize(mix(F.normalize(normal, dim=1)), dim=-1)
    normal = normal * torch.where((normal @ see_)[..., None] < 0, -1.0, 1.0)
    u, v = mix(at).unbind(-1)
    many = 2 * len(kind)
    run = torch.zeros((len(p), 2), device=dev)
    ring = xy[: many * ROWS * SIDE, :2].view(many, ROWS, SIDE, 2)
    run[: many * ROWS * SIDE] = torch.gradient(ring, dim=1)[0].reshape(-1, 2)
    flow = F.normalize(mix(run), dim=-1)
    rgb = paint(r, kind, who, u, v, normal, far, (right, up, see_), scale, n, to)
    lock = who >= 0
    return {
        "rgb": rgb.view(size, 2, size, 2, 3).mean((1, 3)),
        "lock": torch.where(lock, who, -1)[::2, ::2],
        "near": torch.where(on, -far / scale, 0.0)[::2, ::2],
        "flow": torch.where(lock[..., None], flow, 0.0)[::2, ::2],
    }


def page(seed, size=384, dev="cuda"):
    return draw(grow(seed), size, dev)


def paint(r, kind, who, u, v, normal, far, look, scale, n, to):
    right, up, see = look
    dev = who.device
    lock = who >= 0
    hue, full, light = r.random(), r.choice([r.uniform(0, 0.25), r.uniform(0.3, 0.85)]), r.uniform(0.3, 0.97)
    base, tip = (
        colour(hue, full, light),
        colour(
            hue + r.normal(0, 0.08),
            full * r.uniform(0.4, 1.3) % 1,
            np.clip(light * r.uniform(0.8, 1.4), 0, 1),
        ),
    )
    fade = r.uniform(0, 1) if r.random() < 0.5 else 0
    many = len(kind)
    each = 1 + r.normal(0, r.uniform(0, 0.06), many)[:, None]
    each[kind == 4] *= r.uniform(0.5, 0.85)
    who_ = who.clamp(min=0)
    pick = lambda m: to(m)[who_]  # noqa: E731
    base, tip, each = to(base), to(tip), to(each)
    rgb = base + (tip - base) * (fade * soft(u * 1.3 - 0.2))[..., None]
    rgb = rgb * each[who_]
    lamp = F.normalize(see + r.uniform(-0.7, 0.7) * to(right) + r.uniform(0.1, 0.9) * to(up), dim=0)
    lit = normal @ lamp + 0.12 * noise(r, n, max(int(scale / 6), 4), dev)
    dark = to(r.uniform(0.62, 0.9) * np.array([r.uniform(0.9, 1), r.uniform(0.92, 1), 1.0]))
    edge = r.choice([0.02, 0.05, 0.3])
    for level in r.uniform(0.1, 0.75, r.integers(1, 3)):
        shade = 1 - soft((lit - level) / edge + 0.5)
        rgb = rgb * (1 - shade[..., None] * (1 - dark))
    if r.random() < 0.75:  # the band of light, ragged where it follows the strands
        where = r.uniform(0.2, 0.42)
        rag = 0.03 * noise(r, n, 16, dev) + 0.03 * torch.sin(v * r.uniform(4, 14) + who_ * 2.1)
        band = torch.abs(u - where + rag) < r.uniform(0.015, 0.06)
        band &= normal @ see > r.uniform(0.2, 0.75)
        rgb = torch.where((band & lock)[..., None], rgb + (1 - rgb) * r.uniform(0.15, 0.6), rgb)
    ink = to(
        np.clip(colour(hue + r.normal(0, 0.05), min(full + 0.2, 1), light * r.uniform(0.12, 0.55)), 0, 1)
    )
    pen = r.uniform(0.7, 2.4) * n / 768
    # strokes inside locks: they are drawn like borders and are none
    inner = torch.zeros((n, n), device=dev)
    dy, dx = torch.gradient(v)
    px = torch.sqrt(dx**2 + dy**2) + 1e-6
    for _k in range(r.integers(0, 6)):
        at_ = pick(r.uniform(-0.85, 0.85, many))
        bend = pick(r.uniform(-0.5, 0.5, many))
        a, b = pick(r.uniform(0, 0.6, many)), pick(r.uniform(0.3, 1.1, many))
        has = pick(r.random(many) < r.uniform(0.2, 0.9)) > 0
        d = torch.abs(v - at_ - bend * (u - 0.5)) / px
        within = (u > a) & (u < b) & has & lock
        swell = torch.sin(np.pi * ((u - a) / (b - a).clamp(min=1e-6)).clamp(0, 1))
        inner = torch.maximum(
            inner, (pen * r.uniform(0.4, 1) * swell - d + 0.5).clamp(0, 1) * within * r.uniform(0.3, 1)
        )
    rgb = torch.where(lock[..., None], rgb, 1)
    rgb = rgb + (ink - rgb) * inner[..., None]
    # skin, clothes, paper
    skin = to([1.0, r.uniform(0.86, 0.95), r.uniform(0.8, 0.92)])
    cloth = to(colour(r.random(), r.uniform(0, 0.7), r.uniform(0.15, 1)))
    tone = 1 - 0.12 * (1 - soft(lit * 3))[..., None]
    rgb = torch.where((who == -2)[..., None], skin * tone, rgb)
    rgb = torch.where((who == -3)[..., None], cloth * tone, rgb)
    paper = (
        np.ones(3) * r.uniform(0.9, 1)
        if r.random() < 0.8
        else colour(r.random(), r.uniform(0, 0.8), r.uniform(0.2, 1))
    )
    rgb = torch.where((who == -9)[..., None], to(paper), rgb)
    rgb = features(r, rgb, who, right, up, scale, n, ink, to)
    # shadow that a lock throws on what lies behind it
    f = torch.where(torch.isfinite(far), far, 9 * scale)
    if r.random() < 0.8:
        dx, dy = round(r.uniform(-6, 6)), round(r.uniform(2, 14))
        over = f - torch.roll(f, (dy, dx), (0, 1))
        cast = soft((over / scale - 0.02) / 0.03) * (who != -9)
        rgb = rgb * (1 - r.uniform(0.08, 0.4) * cast[..., None])
    # the borders: they swell, thin out, and here and there the pen was lifted
    line = torch.zeros((n, n), device=dev)
    for ax in (0, 1):
        for s in (1, -1):
            other = torch.roll(who, s, ax)
            behind = torch.roll(f, s, ax) >= f
            line = torch.maximum(line, ((other != who) & behind & (who != -9)).float())
    strong = (0.75 + 0.6 * noise(r, n, 40, dev) + r.uniform(-0.25, 0.35)).clamp(0, 1)
    thick = blur(line * strong, max(pen * 0.62, 0.45))
    line = (thick * (pen * 1.7) * r.uniform(0.8, 1.5)).clamp(0, 1)
    if r.random() < 0.25:  # borders in the hair fainter than its outline
        same = blur(lock.float(), 2) > 0.98
        line = torch.where(same, line * r.uniform(0.25, 0.8), line)
    rgb = rgb + (ink - rgb) * line[..., None]
    rgb = ornaments(r, rgb, who, n, scale, to)
    if r.random() < 0.6:
        rgb = blur(rgb, r.uniform(0.6, 2.6))
    rgb = rgb + torch.randn_like(rgb) * r.uniform(0, 0.012)
    return rgb.clamp(0, 1)


def features(r, rgb, who, right, up, scale, n, ink, to):
    """Eyes, brows and a mouth, roughly: what a reader of hair has to leave alone."""
    y, x = torch.meshgrid(*[torch.arange(n, device=who.device)] * 2, indexing="ij")
    front = who == -2
    through = r.uniform(0, 0.8) if r.random() < 0.4 else 0  # brows drawn over the fringe
    if not front.any() or right[0] < 0.1:
        return rgb
    face = np.array([0, -0.9, -0.35])
    for s in (-1, 1):
        for spot, size, tint in (
            ([s * 0.36, 0, 0], (0.17, 0.2), to(colour(r.random(), 0.6, 0.6))),
            ([s * 0.38, 0, 0.17], (0.26, 0.035), ink * 0.4),
            ([s * 0.36, 0, 0.4], (0.2, 0.018), ink),
        ):
            q = face + spot
            cx, cy = n / 2 + (q @ right) * scale, n / 2 - ((q - [0, 0, 0.3]) @ up) * scale
            inside = ((x - cx) / (size[0] * scale * abs(right[0]) + 1)) ** 2 + (
                (y - cy) / (size[1] * scale)
            ) ** 2 < 1
            share = inside * torch.where(front, 1.0, through * (who >= 0) * (size[1] < 0.03))
            rgb = rgb + (tint - rgb) * share[..., None]
    return rgb


def ornaments(r, rgb, who, n, scale, to):
    """Things on top of the hair. They hide it; the label under them stays hair, as it goes on below."""
    ys, xs = torch.nonzero(who >= 0, as_tuple=True)
    y, x = torch.meshgrid(*[torch.arange(n, device=who.device)] * 2, indexing="ij")
    for _ in range(r.integers(0, 4) if r.random() < 0.5 and len(ys) else 0):
        k = int(r.integers(len(ys)))
        a = r.uniform(0, np.pi)
        dx, dy = x - xs[k], y - ys[k]
        p, q = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        size = r.uniform(0.05, 0.22) * scale
        petal = 1 + 0.35 * torch.cos(torch.atan2(q, p) * int(r.integers(2, 7)))
        d = torch.hypot(p, q * r.uniform(1, 2.5)) / petal
        rgb = torch.where(
            (d < size)[..., None], to(colour(r.random(), r.uniform(0, 0.9), r.uniform(0.4, 1))), rgb
        )
        rgb = torch.where((torch.abs(d - size) < 1.4)[..., None], 0.15, rgb)
    return rgb


if __name__ == "__main__":
    import time

    from PIL import Image

    page(0)
    begin, many, out = time.time(), int(sys.argv[1]), []
    tint = torch.tensor(np.random.default_rng(5).uniform(0.2, 1, (500, 3)), device="cuda").float()
    for s in range(many):
        one = page(s + 100)
        ids = torch.where((one["lock"] >= 0)[..., None], tint[one["lock"] % 500], 1.0)
        out.append(torch.cat([one["rgb"], ids], 0).cpu().numpy())
    print(f"{(time.time() - begin) / many:.3f} s each")
    rows = [np.concatenate(out[i : i + 6], 1) for i in range(0, many, 6)]
    Image.fromarray((np.concatenate(rows, 0) * 255).astype(np.uint8)).save(sys.argv[2])
