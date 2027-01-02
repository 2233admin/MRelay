# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Twist bones: a palm turned over carries the forearm round with it little by little, not all at the wrist.

Two to each part of a limb, named as Unreal names them: 01 is the one by the wrist, the ankle, the shoulder
and the hip. They take their weights from their own part only, so while nothing turns them the skin moves
exactly as it did without them."""

from itertools import pairwise

import numpy as np

# the part: (whose turning is shared out, {bone: (how much of it, how far along the part)})
SHARES = {
    "lowerarm": ("hand", {"02": (1 / 3, 1 / 3), "01": (2 / 3, 2 / 3)}),
    "calf": ("foot", {"02": (1 / 3, 1 / 3), "01": (2 / 3, 2 / 3)}),
    "upperarm": ("upperarm", {"01": (-2 / 3, 1 / 3), "02": (-1 / 3, 2 / 3)}),  # the shoulder end stays behind
    "thigh": ("thigh", {"01": (-2 / 3, 1 / 3), "02": (-1 / 3, 2 / 3)}),
}


def table(names):
    """{twist bone: (the part it lies in, whose turning it takes, how much of it, how far along)}"""
    return {
        f"{part}_twist_{number}_{side}": (f"{part}_{side}", f"{lead}_{side}", share, along)
        for part, (lead, two) in SHARES.items()
        for side in "lr"
        for number, (share, along) in two.items()
        if f"{part}_{side}" in names and f"{lead}_{side}" in names
    }


def bones(skeleton):
    """[(bone, parent, head, tail)] to add to a skeleton of the same kind."""
    ends = {n: (np.asarray(a, float), np.asarray(b, float)) for n, _, a, b in skeleton}
    out = []
    for name, (part, _, _, along) in table(ends).items():
        a, b = ends[part]
        out.append((name, part, a + along * (b - a), a + min(along + 1 / 3, 1) * (b - a)))
    return out


def split(weights, names, points, skeleton, most=4):
    """Weights with a column more for every twist bone, in the order of `bones`. Each point's rows still sum to
    what they did, and no more than `most` bones hold it."""
    ends = {n: (np.asarray(a, float), np.asarray(b, float)) for n, _, a, b in skeleton}
    every = table(ends)
    column = {n: i for i, n in enumerate([*names, *every])}
    w = np.pad(np.asarray(weights, float), ((0, 0), (0, len(every))))
    for part in dict.fromkeys(p for p, *_ in every.values()):
        a, b = ends[part]
        s = (np.asarray(points, float) - a) @ (b - a) / ((b - a) @ (b - a))
        own = w[:, column[part]].copy()
        # the part itself holds the end that turns with it: the elbow of a forearm, the elbow of an upper arm
        knots = sorted((along, n) for n, (p, _, _, along) in every.items() if p == part)
        ahead = every[knots[0][1]][1] == part
        knots = [*knots, (1.0, part)] if ahead else [(0.0, part), *knots]
        at = [k for k, _ in knots]
        for i, (_, name) in enumerate(knots):
            w[:, column[name]] = own * np.interp(s, at, np.eye(len(knots))[i])
    total = w.sum(1, keepdims=True)
    least = np.sort(w, axis=1)[:, -most][:, None]
    w = np.where(w >= np.maximum(least, 1e-12), w, 0)
    return w * total / np.maximum(w.sum(1, keepdims=True), 1e-12)


def about(turn):
    """How far a rotation (3x3, in the bone's own axes) goes round the bone itself, in radians."""
    m = np.asarray(turn, float)
    # the part of the quaternion along Y, over its real part
    return 2 * np.arctan2(m[0, 2] - m[2, 0], 1 + np.trace(m)) if 1 + np.trace(m) > 1e-9 else np.pi


def section(before, after, way):
    """How much of its cross-section a ring of skin keeps, 1 being all: `way` is along the limb."""
    way = np.asarray(way, float) / np.linalg.norm(way)
    u = np.cross(way, [0, 0, 1] if abs(way[2]) < 0.9 else [1, 0, 0])
    u /= np.linalg.norm(u)
    flat = (before - before.mean(0)) @ np.array([u, np.cross(way, u), way]).T
    told = np.linalg.lstsq(np.c_[flat, np.ones(len(flat))], after, rcond=None)[0]
    return float(np.linalg.norm(np.cross(told[0], told[1])))


def rings(points, weights, a, b, many=10, fewest=8):
    """Rings of skin round the part from a to b, as index lists: (how far along, which points)."""
    s = (points - a) @ (b - a) / ((b - a) @ (b - a))
    off = np.linalg.norm(points - a - np.outer(s, b - a), axis=1)
    mine = (weights > 0.3) & (off < 0.6 * np.linalg.norm(b - a))
    cut = np.linspace(-0.05, 1.05, many + 1)
    got = [(float(x + y) / 2, np.nonzero(mine & (s >= x) & (s < y))[0]) for x, y in pairwise(cut)]
    return [(at, r) for at, r in got if len(r) >= fewest]


def worn(points, a, b, sides=12, most=9):
    """Is this put on the limb from a to b, as a sleeve or a bangle is, or does it only lie near it?
    Worn, it is seen on most sides of the bone."""
    way = (b - a) / np.linalg.norm(b - a)
    s = (points - a) @ way / np.linalg.norm(b - a)
    flat = (points - a - np.outer((points - a) @ way, way))[(s > 0) & (s < 1)]
    u = np.cross(way, [0, 0, 1] if abs(way[2]) < 0.9 else [1, 0, 0])
    angle = np.arctan2(flat @ np.cross(way, u), flat @ u)
    return len(np.unique(np.floor((angle / (2 * np.pi) + 0.5) * sides).astype(int) % sides)) >= most
