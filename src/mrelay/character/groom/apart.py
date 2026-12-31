# SPDX-License-Identifier: GPL-3.0-only
"""Locks with a thickness out of each other: the upper one lies on the lower one, and the lower one goes on underneath.

So it is the lower one that gives way, inwards, and only where it is covered: what can be seen, and with it the outline
and the lines of the drawing, stays where it was. It may sink as far as the skin allows. Which is the upper one the
`groom.plan` says; where it is silent, it is the one that lies further out over most of the place they share. Where two locks still hang together there
is no upper one; the way in begins at their fork and grows row by row.
"""

from __future__ import annotations

import itertools

import numpy as np
from mathutils.bvhtree import BVHTree

from . import even
from .store import MIDDLE, unit

_RAMP = 3  # rows below a fork over which a lock may come up from the sheet


def _way(points):
    """Out of the head: level at the sides, turning up over the crown."""
    way = points - MIDDLE
    way[:, 2] = np.maximum(way[:, 2], 0) * 0.6
    return unit(way)


def _tree(points, faces):
    return BVHTree.FromPolygons(points.tolist(), [list(f) for f in faces])


def _over(tree, at, way, most):
    """How far the outermost surface of a piece lies above each point, 0 where there is none within `most`."""
    out = np.zeros(len(at))
    for k, (p, w) in enumerate(zip(at, way, strict=True)):
        gone = 0.0
        while gone < most:
            hit = tree.ray_cast((p + gone * w).tolist(), w.tolist(), most - gone)
            if hit[0] is None:
                break
            gone += hit[3] + 1e-4
            out[k] = gone
    return out


def _upper(mine, my_tree, theirs, their_tree, most):
    """Asked from both sides, so that both pieces get the same answer: more places where mine lies above."""
    score = 0
    for at, tree, sign in ((mine, their_tree, 1), (theirs, my_tree, -1)):
        for p, w in zip(at, _way(at), strict=True):
            for way in (w, -w):
                if tree.ray_cast(p.tolist(), way.tolist(), most)[0] is not None:
                    score += sign if way is not w else -sign
    return score >= 0


def _places(q):
    """The points of a lock, the middles of its edges and of its faces, each as the points it is the middle of."""
    yield q.reshape(-1, 1)
    yield np.stack([q[:, :-1], q[:, 1:]], -1).reshape(-1, 2)
    yield np.stack([q[:-1], q[1:]], -1).reshape(-1, 2)
    yield np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]], -1).reshape(-1, 4)


def _room(skin, points, way, deep, most):
    """How far a point can sink before the hair touches the skin."""
    out = np.full(len(points), most)
    for tree in skin:
        for k, (p, w) in enumerate(zip(points, way, strict=True)):
            hit = tree.ray_cast(p.tolist(), (-w).tolist(), most + deep)
            if hit[0] is not None:
                out[k] = min(out[k], max(hit[3] - deep, 0))
    return out


def _spread(need, lines, times=4):
    """The points round a pushed one go along, less and less."""
    out = need.copy()
    for _ in range(times):
        total, count = np.zeros(len(out)), np.zeros(len(out))
        for q in lines:
            for g in (q, q.T):
                a, b = g[:, :-1].ravel(), g[:, 1:].ravel()
                np.add.at(total, a, out[b])
                np.add.at(total, b, out[a])
                np.add.at(count, a, 1)
                np.add.at(count, b, 1)
        out = np.maximum(need, 0.9 * total / np.maximum(count, 1))
    return out


def apart(net, others=(), skin=(), gap=0.012, most=0.3, rounds=8, over=None):
    """Moves the points of the net. Gives the number of places where locks went through each other, before and after,
    and the furthest move. `others`: (points, faces, lock of each face) of hair beside it that stays where it is; `skin`: trees of the body."""
    free = np.ones(len(net.points))
    for i, q in enumerate(net.lines):
        for line, row in ((q[0], net.joined(i)[0]), (q[-1], net.joined(i)[1])):
            along = (
                np.clip((np.arange(len(line)) - max(row, 0)) / _RAMP, 0, 1) if row > 0 else np.ones(len(line))
            )
            free[line] = np.minimum(free[line], along)
        if min(net.joined(i)) > 0:
            free[q[:, : min(net.joined(i)) + 1]] = 0
    start, many, rule, best = net.points.copy(), len(net.points), {}, None
    fixed, called = [], []
    for (
        at,
        faces,
        owner,
        *names,
    ) in others:  # lock by lock: one piece may lie over some locks and under others
        at, faces, owner = np.asarray(at, float), np.asarray(faces, dtype=object), np.asarray(owner)
        for i in np.unique(owner):
            mine = faces[owner == i].tolist()
            fixed.append((at[np.unique(np.concatenate(mine).astype(int))], _tree(at, mine)))
            called.append(names[0][i] if names else None)
    planned = []
    if over is not None:  # what was decided beforehand holds even where the two do not touch yet
        for a, b in itertools.combinations(range(len(net.names)), 2):
            if (said := over(net.names[a], net.names[b])) is not None:
                rule[a, b] = said
                planned.append((a, b))
        for i, k in itertools.product(range(len(net.names)), range(len(fixed))):
            if called[k] is not None and (said := over(net.names[i], called[k])) is not None:
                rule[i, -1 - k] = said
    first = None
    for turn in range(rounds + 1):
        x = net.build()
        points, faces, owner = x[0], np.asarray(x[1]), np.asarray(x[5]["face"])
        pairs = even.crossing(points, faces)
        pairs = pairs[owner[pairs[:, 0]] != owner[pairs[:, 1]]] if len(pairs) else pairs
        whole = _tree(points, faces)
        through = [whole.overlap(t) for _, t in fixed]
        met = [np.unique(owner[[a for a, _ in hit]]) for hit in through]
        count = len(pairs) + sum(map(len, through))
        first = count if first is None else first
        if not planned:
            if best is None or count < best[1]:
                best = 0, count, net.points.copy()
            if not count or turn == rounds:
                break
        way = _way(net.points)
        trees = {}

        def tree(i, trees=trees, points=points, faces=faces, owner=owner):
            if i not in trees:
                trees[i] = _tree(points, faces[owner == i])
            return trees[i]

        need = np.zeros(many)
        room = _room(skin, net.points, way, net.thick + gap, most)

        def give(i, above, held, need=need, points=points, way=way):
            """How far the lower lock `i` lies above the innermost surface of the one that covers it."""
            for layer in (0, many) if net.thick > 0 else (0,):
                for corners in _places(net.lines[i]):
                    at, ways = points[corners + layer].mean(1), unit(way[corners].mean(1))
                    far = _over(above, at, -ways, most)
                    far = np.where(far > 0, far + gap, 0)
                    for c in corners.T:
                        np.maximum.at(need, c, far * free[c] if held else far)

        for a, b in {tuple(sorted(p)) for p in owner[pairs].tolist()} if len(pairs) else ():
            if (a, b) not in rule:
                at = [points[np.unique(net.lines[i])] for i in (a, b)]
                rule[a, b] = _upper(at[0], tree(a), at[1], tree(b), most)
            give(*((b, tree(a)) if rule[a, b] else (a, tree(b))), held=b in net.beside(a))
        if planned:
            for a, b in planned:
                give(*((b, tree(a)) if rule[a, b] else (a, tree(b))), held=b in net.beside(a))
            wrong = int((np.minimum(need, room) > 1e-4).sum())
            if best is None or (wrong, count) < best[:2]:
                best = wrong, count, net.points.copy()
            if turn == rounds:
                break
        for k, names in enumerate(met):
            for i in names.tolist():
                key = i, -1 - k
                if key not in rule:
                    rule[key] = _upper(points[np.unique(net.lines[i])], tree(i), *fixed[k], most)
                if not rule[key]:
                    give(i, fixed[k][1], held=False)
        if need.max() <= 0:
            break
        net.points = net.points + -way * np.minimum(_spread(need, net.lines), room)[:, None]
    net.points = best[2]
    return first, best[1], float(np.linalg.norm(net.points - start, axis=1).max())
