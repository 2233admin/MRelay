# SPDX-License-Identifier: GPL-3.0-only
"""Takes the bumps out of hair: a surface that runs evenly, and normals the thin rim does not pull askew.

New points laid on a curve through the old ones keep every small kink the coarse net had, and a
subdivided picture turns each into a dent. Here all points may move a little, so that the bend changes
evenly along each line and across each row. Bends themselves stay.
"""

from __future__ import annotations

import numpy as np
from mathutils.bvhtree import BVHTree

_EDGE = 6.0  # the edges of a lock were drawn after the picture, its middle was not
_ROUNDS = 120
_HOLDS = 6


def _runs(lines):
    """Every four points in a row, down the lines and across the rows of each lock. Not over the seam of
    two locks: the fold there is a line of the drawing."""
    out = []
    for q in lines:
        for grid in (q, q.T):
            if grid.shape[1] >= 4:
                out.append(
                    np.stack([grid[:, k : grid.shape[1] - 3 + k] for k in range(4)], -1).reshape(-1, 4)
                )
    if not out:
        return np.empty((0, 4), int)
    runs = np.concatenate(out)
    return runs[(np.diff(np.sort(runs, 1), axis=1) > 0).all(1)]  # a tip drawn to one point has no run


def bumps(points, runs):
    """How much the bend jumps from one point to the next, in degrees: half of them, and the worst twentieth."""
    if not len(runs):
        return 0.0, 0.0
    step = np.diff(points[runs], axis=1)
    step = step / np.maximum(np.linalg.norm(step, axis=2, keepdims=True), 1e-9)
    turn = np.diff(step, axis=1)
    jump = np.degrees(np.linalg.norm(turn[:, 1] - turn[:, 0], axis=1))
    return round(float(np.median(jump)), 2), round(float(np.percentile(jump, 95)), 2)


def even(points, runs, strength, held=(), most=0.02, edges=()):
    """The points moved as little as takes the jumps of the bend out; none further than `most`."""
    if not len(runs) or strength <= 0:
        return points.copy()
    firm = np.ones(len(points))
    firm[np.asarray(edges, int)] = _EDGE
    free = np.ones(len(points), bool)
    free[np.asarray(held, int)] = False
    weights = np.array([-1.0, 3.0, -3.0, 1.0])

    x = points
    for _ in range(_HOLDS):
        x = _solved(points, runs, strength * weights, weights, firm, free)
        far = np.linalg.norm(x - points, axis=1)
        if far.max() <= most:
            break
        # Held harder where it went too far; cutting the move short there would make a kink of its own.
        firm = firm * np.maximum(1.0, far / most) ** 2
    move = x - points
    far = np.linalg.norm(move, axis=1, keepdims=True)
    return points + move * np.minimum(1.0, most / np.maximum(far, 1e-12))


def _solved(points, runs, back, weights, firm, free):
    """Conjugate gradients for the least move against the jumps of the bend."""

    def pull(x):
        jump = np.einsum("k,nkd->nd", weights, x[runs])
        out = firm[:, None] * x
        for k in range(4):
            for d in range(3):
                out[:, d] += back[k] * np.bincount(runs[:, k], jump[:, d], len(x))
        return out * free[:, None]

    goal = firm[:, None] * points
    x = points.copy()
    r = goal * free[:, None] - pull(x)
    p, size = r.copy(), float((r * r).sum())
    start = max(size, 1e-30)
    for _ in range(_ROUNDS):
        if size <= 1e-10 * start:
            break
        q = pull(p)
        a = size / float((p * q).sum())
        x += a * p
        r -= a * q
        now = float((r * r).sum())
        p, size = r + now / size * p, now
    return x


def deep(points, normal, lines, wanted, keep=0.25):
    """How far the inside may lie below each point: as wanted, but where a lock is narrow or bends sharply only so far
    that no edge of the inside turns round. Such an inside would come out through its own lock."""
    pairs = np.concatenate(
        [np.stack([g[:, :-1].ravel(), g[:, 1:].ravel()], -1) for q in lines for g in (q, q.T)]
        + [np.stack([q[:-1, :-1].ravel(), q[1:, 1:].ravel()], -1) for q in lines]
        + [np.stack([q[:-1, 1:].ravel(), q[1:, :-1].ravel()], -1) for q in lines]
    )
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    edge = points[pairs[:, 1]] - points[pairs[:, 0]]
    closing = np.einsum("ij,ij->i", normal[pairs[:, 1]] - normal[pairs[:, 0]], edge)
    most = (1 - keep) * np.einsum("ij,ij->i", edge, edge) / np.maximum(closing, 1e-12)
    most[closing <= 0] = np.inf
    out = np.array(wanted, float)
    for side in (0, 1):
        np.minimum.at(out, pairs[:, side], most)
    # No step from a thin place to a thick one: it may only grow as fast as one goes along the lock.
    long = np.linalg.norm(edge, axis=1)
    for _ in range(12):
        was = out.copy()
        np.minimum.at(out, pairs[:, 0], was[pairs[:, 1]] + 0.5 * long)
        np.minimum.at(out, pairs[:, 1], was[pairs[:, 0]] + 0.5 * long)
        if np.allclose(was, out):
            break
    return out


def crossing(points, faces):
    """Pairs of four-sided faces that go through each other without sharing a point."""
    tree = BVHTree.FromPolygons(points.tolist(), faces.tolist())
    pairs = np.array(tree.overlap(tree), int).reshape(-1, 2)
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    a, b = faces[pairs[:, 0]], faces[pairs[:, 1]]
    return pairs[~(a[:, :, None] == b[:, None]).any((1, 2))]


def fitting(points, inside, faces, deep, least=0.2, rounds=10):
    """The thickness made less wherever the inside or the rim goes through some hair of the same net."""
    faces, many = np.asarray(faces, int), len(points)
    floor, deep = least * deep, deep.copy()
    edges = np.concatenate([faces[:, [k, (k + 1) % 4]] for k in range(4)]) % many
    for _ in range(rounds):
        pairs = crossing(np.concatenate([points, inside(deep)]), faces)
        if not len(pairs):
            break
        hit = np.unique(faces[pairs.ravel()])
        hit = hit[hit >= many] - many
        hit = hit[deep[hit] > floor[hit] * 1.01]
        if not len(hit):
            break
        less = np.ones(many)
        less[hit] = 0.7
        beside = less.copy()  # its neighbours go half the way along, so no step is left
        np.minimum.at(beside, edges[:, 0], (1 + less[edges[:, 1]]) / 2)
        np.minimum.at(beside, edges[:, 1], (1 + less[edges[:, 0]]) / 2)
        deep = np.maximum(deep * beside, floor)
    return deep


def shade(mesh):
    """Normals weighed by the size of the faces, so the broad side of a lock decides and not its thin rim."""
    n = len(mesh.vertices)
    if not n or not len(mesh.polygons):
        return
    points = np.empty(3 * n)
    mesh.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3)
    corners = np.empty(len(mesh.loops), int)
    mesh.loops.foreach_get("vertex_index", corners)
    first, count = np.empty(len(mesh.polygons), int), np.empty(len(mesh.polygons), int)
    mesh.polygons.foreach_get("loop_start", first)
    mesh.polygons.foreach_get("loop_total", count)
    face = np.repeat(np.arange(len(first)), count)
    step = np.arange(len(corners)) - first[face]
    after = first[face] + (step + 1) % count[face]
    cross = np.cross(points[corners], points[corners[after]])  # their sum is twice the area, along the normal
    area = np.stack([np.bincount(face, cross[:, d], len(first)) for d in range(3)], -1)
    normal = np.stack([np.bincount(corners, area[face, d], n) for d in range(3)], -1)
    long = np.linalg.norm(normal, axis=1, keepdims=True)
    plain = np.empty(3 * n)
    mesh.vertices.foreach_get("normal", plain)
    normal = np.where(long > 1e-12, normal / np.maximum(long, 1e-12), plain.reshape(-1, 3))
    mesh.normals_split_custom_set_from_vertices(normal.tolist())
