# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Bone chains for what hangs: the middle line of a lock, the lines round a skirt, and who follows how much. No bpy."""

from __future__ import annotations

import itertools

import numpy as np


def pieces(many, edges):
    """The points of every separate piece of a net."""
    over = np.arange(many)

    def root(a):
        while over[a] != a:
            over[a] = over[over[a]]
            a = over[a]
        return a

    for a, b in edges:
        over[root(a)] = root(b)
    top = np.array([root(a) for a in range(many)])
    return [np.nonzero(top == t)[0] for t in np.unique(top)]


def middle(points, down=True, many=5, bands=24):
    """The line through the middle of a lock from its root to its tip, `many` points evenly along it. None for a
    piece too small to have one."""
    if len(points) < 12:
        return None
    way = np.linalg.svd(points - points.mean(0), full_matrices=False)[2][0]
    if (way[2] > 0) == down:
        way = -way
    far = points @ way
    edges = np.linspace(far.min(), far.max(), bands + 1)
    line = []
    for a, b in itertools.pairwise(edges):
        ring = points[(far >= a) & (far <= b)]
        if len(ring):
            line.append((ring.min(0) + ring.max(0)) / 2)
    return evenly(np.array(line), many)


def evenly(line, many):
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    want = np.linspace(0, far[-1], many)
    return np.stack([np.interp(want, far, line[:, i]) for i in range(3)], 1)


def place(points, line):
    """How far along a line every point is, counted in its joints: 1.5 is in the middle of the second bone."""
    a, b = line[:-1], line[1:]
    way = b - a
    at = ((points[:, None] - a) * way).sum(2) / np.maximum((way**2).sum(1), 1e-12)
    near = np.linalg.norm(points[:, None] - (a + at.clip(0, 1)[..., None] * way), axis=2)
    k = near.argmin(1)
    return k + at[np.arange(len(points)), k].clip(0, 1)


def blend(at, many):
    """Weights of what holds the chain and of its `many` bones for points `at` along it: every joint bends softly,
    half a bone to either side. The first bone begins to move where the lock leaves its root."""
    knots = np.r_[0.0, np.arange(many) + 0.5]
    out = np.zeros((len(at), many + 1))
    for i in range(many + 1):
        out[:, i] = np.interp(at, knots, np.eye(many + 1)[i])
    return out


def shares(points, line):
    """Weights of a lock: first what it grows on, then its bones."""
    return blend(place(points, line), len(line) - 1)


def around(points, chains, bones):
    """Lines down a skirt, evenly round it: from its waist to its hem, at the middle of the cloth."""
    top, low = points[:, 2].max(), points[:, 2].min()
    waist = points[points[:, 2] > top - 0.08 * (top - low)]
    axis = (waist.min(0) + waist.max(0))[:2] / 2
    turn = np.arctan2(points[:, 1] - axis[1], points[:, 0] - axis[0])
    out = []
    for a in np.arange(chains) * 2 * np.pi / chains:
        off = np.abs((turn - a + np.pi) % (2 * np.pi) - np.pi)
        line = []
        for z in np.linspace(top, low, bones + 1):
            far = np.linalg.norm(
                [off * np.linalg.norm(points[:, :2] - axis, axis=1), 2 * (points[:, 2] - z)], axis=0
            )
            near = np.argsort(far)[:12]
            reach = np.linalg.norm(points[near, :2] - axis, axis=1).mean()
            line.append((axis[0] + reach * np.cos(a), axis[1] + reach * np.sin(a), z))
        out.append(np.array(line))
    return out


def ring(points, lines):
    """Weights round a skirt: [point, chain, held or bone]. What is held is counted under the first chain."""
    lines = np.asarray(lines)
    axis = lines[:, 0, :2].mean(0)
    turn = np.arctan2(points[:, 1] - axis[1], points[:, 0] - axis[0]) % (2 * np.pi)
    each = 2 * np.pi / len(lines)
    left = np.floor(turn / each).astype(int) % len(lines)
    between = turn / each - np.floor(turn / each)
    between = between * between * (3 - 2 * between)
    height = lines[0, :, 2]
    down = blend(np.interp(-points[:, 2], -height, np.arange(len(height))), len(height) - 1)
    out = np.zeros((len(points), len(lines), len(height)))
    row = np.arange(len(points))
    out[row, left] += down * (1 - between)[:, None]
    out[row, (left + 1) % len(lines)] += down * between[:, None]
    held = out[:, :, 0].sum(1)
    out[:, :, 0] = 0
    out[:, 0, 0] = held
    return out
