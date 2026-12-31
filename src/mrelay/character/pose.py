# SPDX-License-Identifier: GPL-3.0-only
"""Arms of a standing body between A and T: a T is easy to bind and keeps the arms off the body, an A has the shoulder at
rest, as most sheets draw it. Points only; a body, its joints and the pixels of a drawing all go the same way."""

from __future__ import annotations

import numpy as np

REST = 45.0  # degrees between a hanging arm and the arm of an A


def _ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _turn(x, z, at, angle):
    """Points of the left half turned about `at` by `angle` radians, up is positive."""
    x, z = x - at[0], z - at[1]
    c, s = np.cos(angle), np.sin(angle)
    return at[0] + x * c - z * s, at[1] + x * s + z * c


def shares(p, faces, far, shoulder, pit, angle):
    """(share of the joint, share of the collar bone) in the turn of every point of a body, from how `far` each lies from
    the finger tips over the skin. On top the turn reaches from the arm towards the neck; under the armpit the ribs stay
    and the skin of the arm takes it all."""
    x, z = np.abs(p[:, 0]), p[:, 2]
    long = float(np.linalg.norm(shoulder - pit))
    at = lambda q: float(np.median(np.sort(far[np.argsort(np.hypot(x - q[0], z - q[1]))[:12]])))  # noqa: E731
    up = (
        np.sin(np.radians(angle)),
        np.cos(np.radians(angle)),
    )  # across the arm, which stands `angle` from straight down
    top = _ease(((x - pit[0]) * up[1] + (z - pit[1]) * up[0]) / (1.2 * long))
    near = at(pit) + 0.3 * long + top * (at(shoulder) + 0.7 * long - at(pit) - 0.3 * long)
    joint = _ease((near - far) / (1.5 * long))
    bone = _ease(1 - (far - at(shoulder)) / (1.2 * shoulder[0])) * _ease((z - pit[1]) / long)
    k = faces.shape[1]
    edges = np.unique(np.sort(np.vstack([faces[:, [i, (i + 1) % k]] for i in range(k)]), 1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    count = np.bincount(edges.ravel(), minlength=len(far))
    out = []
    for w in (joint, np.maximum(bone, joint)):
        for _ in range(6):  # the way over the edges is a little rough
            total = np.bincount(edges[:, 0], w[edges[:, 1]], len(far)) + np.bincount(
                edges[:, 1], w[edges[:, 0]], len(far)
            )
            w = np.where(count > 0, 0.5 * w + 0.5 * total / np.maximum(count, 1), w)
        out.append(w)
    return out


def flat_shares(q, shoulder, pit):
    """The same for points of a drawing with the arms level, where only the place can tell."""
    x, z = np.abs(q[:, 0]), q[:, -1]
    long = np.linalg.norm(shoulder - pit)
    low = _ease((z - (pit[1] - 1.2 * long)) / (1.2 * long))
    high = _ease((shoulder[1] + 2.2 * long - z) / long)
    return _ease(((x - shoulder[0]) / long + 0.45) / 0.9) * low * high, _ease(x / shoulder[0]) * low * high


def swing(q, shoulder, angle, share):
    """The points `q` [x, ..., z] with both arms lifted by `angle` degrees (down if negative) about the joint `shoulder`
    [x, z] of the left. A quarter of the way is done by the collar bone, as people do it, the rest by the joint; between
    trunk and arm the turn grows evenly, so nothing folds."""
    q = np.array(q, float)
    side, x, z = np.where(q[:, 0] < 0, -1.0, 1.0), np.abs(q[:, 0]), q[:, -1]
    shoulder, turn = np.asarray(shoulder, float), np.radians(angle)
    x, z = _turn(x, z, shoulder, 0.75 * turn * share[0])
    x, z = _turn(x, z, (0.12 * shoulder[0], shoulder[1]), 0.25 * turn * np.maximum(*share))
    q[:, 0], q[:, -1] = side * x, z
    return q


def carried(shoulder, angle):
    """Where the joint of the shoulder itself goes."""
    root = (0.12 * shoulder[0], shoulder[1])
    return np.array(_turn(*np.asarray(shoulder, float), root, np.radians(0.25 * angle)))


def filled(p, tri, n=6):
    """Points spread over the triangles of a surface, so that no slice of it is empty."""
    a, b = (v.ravel() for v in np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n)))
    a, b = a[a + b <= 1], b[a + b <= 1]
    return (np.stack([1 - a - b, a, b], 1) @ np.asarray(p, float)[tri]).reshape(-1, 3)


def slant(q):
    """Degrees between straight down and the arm, of points [x, ..., z] that cover a figure."""
    x, z = np.abs(q[:, 0]), q[:, -1]
    fore = (x > 0.62 * x.max()) & (x < 0.95 * x.max())
    way = np.polyfit(x[fore], z[fore], 1)[0]
    return 90.0 + float(np.degrees(np.arctan(way)))


def arm_line(q):
    """(shoulder [x, z], armpit [x, z]) of a figure in a T, from points that cover it: from the finger tips inwards an
    arm is even, at the armpit the figure is suddenly deeper."""
    x, z = np.abs(q[:, 0]), q[:, -1]
    tall, reach = np.ptp(z), x.max()
    marks = np.arange(0.92 * reach, 0.05 * tall, -0.006 * tall)
    cell = np.round((0.92 * reach - x) / (0.006 * tall)).astype(int)
    ok = (cell >= 0) & (cell < len(marks))
    low, high = np.full(len(marks), np.inf), np.full(len(marks), -np.inf)
    np.minimum.at(low, cell[ok], z[ok])
    np.maximum.at(high, cell[ok], z[ok])
    deep = high - low
    usual = np.median(deep[marks > 0.55 * reach])
    found = np.flatnonzero((deep > 2.5 * usual) & (marks < 0.6 * reach))
    if not len(found) or not found[0]:
        raise ValueError("看不出手臂从哪里离开身体")
    k = found[0] - 1
    pit, top = np.array([marks[k], low[k]]), high[k]
    return np.array([pit[0], pit[1] + 0.55 * (top - pit[1])]), pit
