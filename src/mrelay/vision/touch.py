# SPDX-License-Identifier: GPL-3.0-only
"""What goes through what, how deep, and how to get it out again: for any two meshes, given as points and
triangles in one space. Needs mathutils and nothing else of Blender."""

from __future__ import annotations

import numpy as np
from mathutils.bvhtree import BVHTree

TINY = 1e-12


def _unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + TINY)


class Solid:
    """A surface one can ask how far away it is and on which side one stands.

    The side is read off the nearest place: inside a face its normal says it, on an edge or a corner the faces
    round it together do (Baerentzen and Aanaes), so it is right there as well. A surface with a rim has no
    inside, only a back; what is nearest to the rim is neither."""

    def __init__(self, points, triangles):
        self.points = np.asarray(points, float).reshape(-1, 3)
        self.triangles = np.asarray(triangles, int).reshape(-1, 3)
        if not len(self.triangles):
            raise ValueError("没有面，没法判断里外")
        p, t = self.points, self.triangles
        self.low, self.high = p[t].min((0, 1)), p[t].max((0, 1))
        self.tree = BVHTree.FromPolygons(p.tolist(), t.tolist(), all_triangles=True)
        a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
        self.normal = _unit(np.cross(b - a, c - a))
        corner = np.zeros_like(p)
        for i in range(3):
            q, r, s = (p[t[:, (i + k) % 3]] for k in range(3))
            angle = np.arccos(np.clip((_unit(r - q) * _unit(s - q)).sum(1), -1, 1))
            for k in range(3):
                corner[:, k] += np.bincount(t[:, i], self.normal[:, k] * angle, len(p))
        self.corner = corner
        edge = np.sort(np.stack([t, np.roll(t, -1, 1)], 2).reshape(-1, 2), 1)  # 0-1, 1-2, 2-0 of every face
        _, which, many = np.unique(edge @ [len(p), 1], return_inverse=True, return_counts=True)
        which = which.ravel()
        both = np.stack([np.bincount(which, np.repeat(self.normal[:, k], 3)) for k in range(3)], 1)
        self.edge, self.rim = both[which].reshape(-1, 3, 3), (many[which] == 1).reshape(-1, 3)
        self.open = bool(self.rim.any())
        self.edges = edge[np.unique(which, return_index=True)[1]]

    def away(self, points, reach=None):
        """(how far off, less than 0 inside or behind; the nearest place; which way is out there). What is
        farther than `reach` from the box round it is not looked at and is infinitely far."""
        points = np.asarray(points, float).reshape(-1, 3)
        far, near = np.full(len(points), np.inf), points.copy()
        way = np.zeros_like(points)
        r = np.inf if reach is None else reach
        some = np.flatnonzero(((points >= self.low - r) & (points <= self.high + r)).all(1))
        if not len(some):
            return far, near, way
        found = [self.tree.find_nearest(q) for q in points[some].tolist()]
        at = np.array([f[0] for f in found])
        face = np.array([f[2] for f in found])
        t = self.triangles[face]
        a, b, c = (self.points[t[:, k]] for k in range(3))
        # where in its triangle the nearest place lies: the shares of the three corners
        whole = np.cross(b - a, c - a)
        size = (whole * whole).sum(1) + TINY
        u = (np.cross(c - b, at - b) * whole).sum(1) / size
        v = (np.cross(a - c, at - c) * whole).sum(1) / size
        share = np.stack([u, v, 1 - u - v], 1)
        on = share < 1e-4
        out = self.normal[face].copy()
        for k in range(3):  # beside corner k lies the edge between the other two
            rows = on[:, k]
            out[rows] = self.edge[face[rows], (k + 1) % 3]
        for k in range(3):
            rows = on[:, (k + 1) % 3] & on[:, (k + 2) % 3]
            out[rows] = self.corner[t[rows, k]]
        out = _unit(out)
        gap = points[some] - at
        long = np.linalg.norm(gap, axis=1)
        side = np.where((gap * out).sum(1) < 0, -1.0, 1.0)
        rim = np.zeros(len(some), bool)
        for k in range(3):
            rim |= on[:, k] & self.rim[face, (k + 1) % 3]
        side[rim] = 1.0  # beyond the rim there is no behind
        far[some], near[some] = side * long, at
        straight = long > 1e-9
        out[straight] = (side[:, None] * gap / np.maximum(long, TINY)[:, None])[straight]
        way[some] = out
        return far, near, way


def _through(a, b):
    """How far one of the two triangles of every pair sticks out through the other, at most, and how long the
    line is on which they cut each other: 0 where they only meet at a point, less where they do not meet."""
    normals = [_unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])) for q in (a, b)]
    line = _unit(np.cross(*normals))
    out, low, high = [], [], []
    for p, q, normal in ((a, b, normals[1]), (b, a, normals[0])):
        s = ((p - q[:, :1]) * normal[:, None]).sum(2)
        out.append(np.maximum(0, np.minimum(s.max(1), -s.min(1))))
        along, on = (p * line[:, None]).sum(2), np.roll(np.arange(3), -1)
        apart = s - s[:, on]
        cuts = (s * s[:, on] <= 0) & (np.abs(apart) > TINY)  # this side goes from one half to the other
        share = np.where(cuts, s / np.where(cuts, apart, 1), 0)
        where = along + (along[:, on] - along) * share
        low.append(np.where(cuts, where, np.inf).min(1))
        high.append(np.where(cuts, where, -np.inf).max(1))
    return np.minimum(*out), np.minimum(*high) - np.maximum(*low)


def _shares(fine):
    """Places spread evenly over a triangle, as shares of its corners."""
    i, j = np.mgrid[: fine + 1, : fine + 1]
    i, j = i[i + j <= fine], j[i + j <= fine]
    return np.stack([i, j, fine - i - j], 1) / fine


SPOTS = _shares(8)


def _crossing(a: Solid, b: Solid):
    return np.array(a.tree.overlap(b.tree), int).reshape(-1, 2)


def _some(rows, most):
    """No more than so many of them, taken evenly."""
    return rows[np.unique(np.linspace(0, len(rows) - 1, most).astype(int))] if len(rows) > most else rows


def _common(a: Solid, b: Solid, rows, slack):
    """(how deep, where) `a` and `b` lie in each other under a face they share, or (0, None). Where two faces
    lie in one plane and look the same way, what is right under them is in both, though nothing crosses."""
    if a.open or b.open or not len(rows):
        return 0.0, None
    shares = SPOTS[(SPOTS > 0).all(1)]  # on its edge a face only meets its neighbour
    spots = np.einsum("sk,fkx->fsx", shares, a.points[a.triangles[rows]]).reshape(-1, 3)
    way = np.repeat(a.normal[rows], len(shares), 0)
    on = np.flatnonzero(np.abs(b.away(spots, slack)[0]) <= slack)
    if not len(on):
        return 0.0, None
    face = np.array([b.tree.find_nearest(q)[2] for q in spots[on].tolist()])
    on = on[(b.normal[face] * way[on]).sum(1) > 0.999]
    if not len(on):
        return 0.0, None
    on = _some(on, 200)
    start, down = spots[on] - 2 * slack * way[on], -way[on]
    long = np.minimum(
        *(_through_along(solid, start, down, np.full(len(on), np.inf)) for solid in (a, b))
    )  # until one of them ends
    ends = np.isfinite(long)
    if not ends.any():
        return 0.0, None
    middle = start[ends] + down[ends] * long[ends, None] / 2
    deep = np.minimum(-a.away(middle)[0], -b.away(middle)[0])
    return float(deep.max()), middle[deep.argmax()]


def between(a: Solid, b: Solid, least=0.0):
    """What is wrong between two surfaces, or None: {"deep": how far at most, "at": where, "inside": how many
    points of either lie in the other, "faces": how many pairs of triangles cross, "whole": 0 or 1 or 2, which
    of them lies in the other altogether}. What is not deeper than `least` is a touch."""
    if (a.low > b.high).any() or (b.low > a.high).any():
        return None
    # the trees and Blender's points are in single precision
    noise = 1e-6 * max(np.abs([a.low, a.high, b.low, b.high]).max(), 1e-3)
    slack = max(least, noise)
    touching = _crossing(a, b)
    cut = np.zeros(0)
    pairs = touching
    if len(touching):
        cut, long = _through(a.points[a.triangles[touching[:, 0]]], b.points[b.triangles[touching[:, 1]]])
        real = (cut > slack) & (long > noise)
        pairs, cut = touching[real], cut[real]
    deep, at, inside, whole = 0.0, None, [0, 0], 0
    for k, (one, other) in enumerate(((a, b), (b, a))):
        spots = one.points[np.unique(one.triangles)]
        far = other.away(spots, 0.0)[0]
        under = far < -slack
        inside[k] = int(under.sum())
        if other.open:
            continue
        if not len(pairs) and under.all():
            whole = k + 1
        # between its points a face can go deeper than they do
        if len(pairs):
            rows = np.unique(pairs[np.argsort(-cut)[:2000], k])[:500]
        else:  # nothing crosses, but sides that lie in one plane do not either
            corners = one.points[one.triangles]
            near = np.flatnonzero(
                (corners.max(1) >= other.low).all(1) & (corners.min(1) <= other.high).all(1)
            )
            middle = corners[near].mean(1)
            off = other.away(middle, slack)[0]
            spots, far = np.concatenate([spots, middle]), np.concatenate([far, off])
            rows = _some(np.union1d(touching[:, k], near[np.abs(off) <= slack]), 500)
        if len(rows):
            more = np.einsum("sk,fkx->fsx", SPOTS, one.points[one.triangles[rows]]).reshape(-1, 3)
            spots, far = np.concatenate([spots, more]), np.concatenate([far, other.away(more, 0.0)[0]])
        if -far.min() > max(deep, slack):
            deep, at = float(-far.min()), spots[far.argmin()]
        if at is None and not len(pairs):
            deep, at = _common(one, other, rows, slack)
    if at is None and len(pairs):
        # so thin that no place of either lies in the other: how far it would have to be pulled out
        row = cut.argmax()
        deep, at = float(cut[row]), a.points[a.triangles[pairs[row, 0]]].mean(0)
    if at is None or deep <= slack:
        return None
    return {"deep": deep, "at": at.tolist(), "inside": inside, "faces": len(pairs), "whole": whole}


def _through_along(solid: Solid, points, way, most):
    """How far every point has to go this way until it is out, infinite where that is more than `most`."""
    out = np.full(len(points), np.inf)
    for k, (p, d, far) in enumerate(zip(points.tolist(), way.tolist(), most.tolist(), strict=True)):
        hit = solid.tree.ray_cast(p, d, far)
        if hit[0] is not None:
            out[k] = hit[3]
    return out


def pushed(points, triangles, others, gap=0.0, most=None, soft=6, rounds=40):
    """(new points, how far each went, how many places still are too near). For something soft that lies round
    or on something else. The surface moves out of `others` until it stands `gap` off, and what lies beside
    goes along a little so that no bump is left behind. Nothing goes further than `most`.

    It goes the way it faces itself, all of it to the same side: the nearest way out would send one point
    sideways and its neighbour up. Only where that is much further does the nearest way count. The middles of
    edges and faces are watched as well, and in the end the faces themselves: a coarse mesh can cut through a
    round one without any point inside."""
    start = np.asarray(points, float)
    shape = Solid(start, triangles)
    t, e, n = shape.triangles, shape.edges, len(start)
    beside = np.bincount(e.ravel(), minlength=n).astype(float)
    size = np.linalg.norm(start[e[:, 0]] - start[e[:, 1]], axis=1).mean()
    facing, side = _unit(shape.corner), {}

    def spread(a):
        out = np.zeros_like(a)
        for k in range(3):
            out[:, k] = np.bincount(e[:, 0], a[e[:, 1], k], n) + np.bincount(e[:, 1], a[e[:, 0], k], n)
        return out / np.maximum(beside, 1)[:, None]

    def steps(k, other, spots, ids, far, way):
        """What these places, which all are too near, have to do."""
        out = way * (gap - far)[:, None]
        inside = np.flatnonzero(far < -1e-6 * size)
        if not len(inside):
            return out
        own, deep = _unit(facing[ids[inside]].mean(1)), -far[inside]
        if k not in side:
            both = [_through_along(other, spots[inside], own * s, 6 * deep + size) for s in (1, -1)]
            side[k] = 1 if np.isfinite(both[0]).sum() >= np.isfinite(both[1]).sum() else -1
        own = own * side[k]
        long = _through_along(other, spots[inside], own, 3 * deep + size)
        good = np.isfinite(long)
        out[inside[good]] = own[good] * (long + gap)[good, None]
        return out

    def lacking(now):
        """What every point has to do by itself, and how many places are not right yet."""
        need, weight, wrong = np.zeros_like(now), np.zeros(n), 0

        def ask(ids, step):
            long = np.linalg.norm(step, axis=1)
            for k in range(ids.shape[1]):
                more = long > weight[ids[:, k]]  # the worst place it has a part in decides
                need[ids[more, k]] = step[more]
                weight[ids[more, k]] = long[more]

        for k, other in enumerate(others):
            for ids in (np.arange(n)[:, None], e, t):
                spots = now[ids].mean(1)
                far, _, way = other.away(spots, gap)
                bad = gap - far > 1e-3 * size
                wrong += int(bad.sum())
                ask(ids[bad], steps(k, other, spots[bad], ids[bad], far[bad], way[bad]))
        if wrong:
            return need, wrong
        # Nothing of what is watched is too near. A sharp edge may still cut through a face between them.
        moved = Solid(now, t)
        for other in others:
            faces = np.unique(_crossing(moved, other)[:, 0])
            if not len(faces):
                continue
            wrong += len(faces)
            spots = np.einsum("sk,fkx->fsx", SPOTS, now[t[faces]])
            far, _, way = (a.reshape(len(faces), len(SPOTS), -1) for a in other.away(spots))
            row, worst = np.arange(len(faces)), far[..., 0].argmin(1)
            short = np.maximum(gap - far[row, worst, 0], 0.02 * size)
            ask(t[faces], way[row, worst] * short[:, None])
        return need, wrong

    move = np.zeros_like(start)
    held = np.zeros(n, bool)  # these had to move themselves, the others only go along
    wrong = 0
    for step in range(rounds):
        need, wrong = lacking(start + move)
        if not wrong:
            break
        move = move + need
        held |= need.any(1)
        if step < rounds * 0.6:  # at the end only what still is wrong goes on, alone
            along = np.where(held[:, None], move, 0)
            for _ in range(soft):
                along = np.where(held[:, None], move, 0.9 * spread(along))
            move = along
        if most is not None:
            far = np.linalg.norm(move, axis=1, keepdims=True)
            move *= np.minimum(1, most / np.maximum(far, TINY))
    else:
        wrong = lacking(start + move)[1]
    return start + move, np.linalg.norm(move, axis=1), wrong
