# SPDX-License-Identifier: GPL-3.0-only
"""Buttons, stones, knots and small bows as points and faces, lying on z = 0 with z away from the cloth.

Every size is a width in metres. No bpy here.
"""

from __future__ import annotations

import math

import numpy as np


def _grid(points, closed):
    """Quads over a (rows, columns, 3) grid; `closed` joins the last column to the first."""
    rows, columns = points.shape[:2]
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(columns if closed else columns - 1), indexing="ij")
    k = (j + 1) % columns
    quads = np.stack([i * columns + j, i * columns + k, (i + 1) * columns + k, (i + 1) * columns + j], -1)
    return points.reshape(-1, 3), quads.reshape(-1, 4).tolist()


def _turned(profile, sides=40, wide=1.0):
    """A profile of (radius, height) turned about z; `wide` stretches it along x."""
    a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    r, z = np.asarray(profile, float).T
    points = np.stack(
        [r[:, None] * np.cos(a) * wide, r[:, None] * np.sin(a), np.repeat(z[:, None], sides, 1)], -1
    )
    p, faces = _grid(points, True)
    return p, [*faces, list(range(sides))[::-1], list(range(len(p) - sides, len(p)))]


def _join(parts):
    points, faces, slots, n = [], [], [], 0
    for slot, (p, f) in parts:
        points.append(p)
        faces += [[k + n for k in face] for face in f]
        slots += [slot] * len(f)
        n += len(p)
    return np.vstack(points), faces, slots


def button(size, **_):
    """A domed metal button with a rim."""
    r = size / 2
    dome = [(0.70 * math.cos(t), 0.16 + 0.16 * math.sin(t)) for t in np.linspace(0, math.pi / 2 - 0.02, 8)]
    rim = [(0.86, 0.0), (0.97, 0.04), (1.0, 0.13), (0.96, 0.21), (0.87, 0.24), (0.78, 0.21), (0.72, 0.16)]
    return _join([(0, _turned(np.array([*rim, *dome]) * r))])


def flat_button(size, **_):
    """A sewn-through button with a sunk middle and four holes shown as dark pits."""
    r = size / 2
    body = [(0.9, 0.0), (1.0, 0.08), (1.0, 0.2), (0.92, 0.28), (0.78, 0.28), (0.68, 0.2), (0.02, 0.19)]
    parts = [(0, _turned(np.array(body) * r))]
    for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        p, f = _turned(np.array([(0.11, 0.17), (0.11, 0.21), (0.02, 0.21)]) * r, 12)
        parts.append((1, (p + np.array((0.21 * x, 0.21 * y, 0)) * r, f)))
    return _join(parts)


def gem(size, tall=1.25, **_):
    """An oval stone in a metal setting."""
    r = size / 2
    ring = [(0.7, 0.0), (1.0, 0.05), (1.02, 0.18), (0.93, 0.3), (0.8, 0.28), (0.78, 0.2)]
    stone = [(0.8 * math.cos(t), 0.2 + 0.36 * math.sin(t)) for t in np.linspace(0, math.pi / 2 - 0.02, 10)]
    p, f = _turned(np.array(ring) * r, 48)
    q, g = _turned(np.array(stone) * r, 48)
    return _join([(0, (p * (1, tall, 1), f)), (1, (q * (1, tall, 1), g))])


def _pillow(wide, high, deep, power=0.55, across=28, round_=16):
    """A soft box: a squared-off ellipsoid resting on z = 0."""
    a = np.linspace(0, 2 * math.pi, across, endpoint=False)
    b = np.linspace(-math.pi / 2 + 0.03, math.pi / 2 - 0.03, round_)

    def soft(v):
        return np.sign(v) * np.abs(v) ** power

    c = np.cos(b)[:, None] ** power
    z = np.repeat(np.sin(b)[:, None], across, 1)
    p = np.stack([c * soft(np.cos(a)) * wide / 2, c * soft(np.sin(a)) * high / 2, (z + 1) * deep / 2], -1)
    q, faces = _grid(p, True)
    return q, [*faces, list(range(across))[::-1], list(range(len(q) - across, len(q)))]


def knot(size, tall=1.2, deep=0.45, **_):
    """The knot of a bow: soft, with creases running down it."""
    p, faces = _pillow(size, size * tall, size * deep)
    x, y = p[:, 0] / size, p[:, 1] / (size * tall)
    front = np.clip(p[:, 2] / (size * deep), 0, 1)
    p[:, 2] -= size * deep * 0.09 * front * (1 + np.cos(2 * math.pi * 3 * x + 2 * y))
    p[:, 0] *= 1 - 0.18 * (1 - (2 * y) ** 2)
    return _join([(0, (p, faces))])


def bow(size, tails=1.0, **_):
    """A small ribbon bow: two loops, a knot and two tails."""
    parts = []
    u = np.linspace(0, 1, 18)[:, None]
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)[None]
    for s in (1, -1):
        swell = np.sin(math.pi * np.clip(u * 0.72 + 0.1, 0, 1)) ** 0.8
        end = np.sqrt(np.clip(1 - np.clip((u - 0.86) / 0.14, 0, 1) ** 2, 0.02, 1))
        high = (0.09 + 0.21 * u) * np.cos(a) * np.ones_like(u)
        deep = (0.03 + 0.10 * swell) * np.sin(a) * end
        crease = 0.012 * np.cos(9 * a) * (1 - u)
        x = s * (0.03 + 0.47 * u - 0.03 * np.cos(a) ** 2 * u) * np.ones_like(a)
        p, f = _grid(np.stack([x, high * (0.9 + 0.1 * end), 0.11 + deep + crease], -1), True)
        n = a.shape[1]
        parts.append((0, (p * size, [*f, list(range(len(p) - n, len(p)))])))
        if tails:
            v, w = np.meshgrid(np.linspace(0, 1, 14), np.linspace(-1, 1, 7), indexing="ij")
            wide, long = 0.05 + 0.07 * v, 0.55 * tails
            x = s * (0.05 + 0.26 * v) + w * wide
            y = -long * v - 0.05 * v * w * s
            z = 0.05 + 0.025 * np.sin(5 * v + 2 * w)
            top, f = _grid(np.stack([x, y, z + 0.008], -1), False)
            low, g = _grid(np.stack([x, y, z - 0.008], -1), False)
            parts += [(0, (top * size, f)), (0, (low * size, [q[::-1] for q in g]))]
    p, f = _pillow(0.17, 0.2, 0.17)
    parts.append((0, (np.add(p, (0, 0, 0.04)) * size, f)))
    return _join(parts)


def star(size, points=4, slim=0.2, **_):
    """A flat metal star with a ridge along every ray."""
    n = 2 * int(points)
    a = np.arange(n) * 2 * math.pi / n + math.pi / 2
    r = np.where(np.arange(n) % 2 == 0, 1.0, slim) * size / 2
    rim = np.c_[r * np.cos(a), r * np.sin(a), np.zeros(n)]
    p = np.vstack([rim, np.add(rim, (0, 0, 0.04 * size)), [(0, 0, 0.11 * size)]])
    side = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    top = [[n + i, n + (i + 1) % n, 2 * n] for i in range(n)]
    return p, [*side, *top, list(range(n))[::-1]], [0] * (2 * n + 1)


MADE = {"button": button, "flat button": flat_button, "gem": gem, "knot": knot, "bow": bow, "star": star}
