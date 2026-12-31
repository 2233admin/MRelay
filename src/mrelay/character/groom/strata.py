# SPDX-License-Identifier: GPL-3.0-only
"""What lies over what, all round the head, and whether the loose strands are any good. Used by `groom.steps`.

A picture shows one side; these two look from everywhere. Rays go in from outside, and every lock they enter is one
layer: skin first where hair belongs is a hole, the inner layer first is a layer poking through, and two locks of
which now this one and now that one is in front are not lying on one another, they are passing through.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from mathutils.bvhtree import BVHTree

from . import store
from .guide import unit

SOLE = 0.25  # hair further than this from what it lies on, in head units, floats


class Locks:
    """All visible hair as one tree that can say which lock was hit."""

    def __init__(self):
        self.names, self.pieces, self.under = [], [], []
        self.points, self.faces, self.owner = [], [], []
        self.many = 0

    def add(self, piece, names, points, faces, owner, under=False):
        first = len(self.names)
        self.names += list(names)
        self.pieces += [piece] * len(names)
        self.under += [under] * len(names)
        self.points.append(np.asarray(points, float))
        self.faces += [[v + self.many for v in f] for f in faces]
        self.owner += [first + int(k) for k in owner]
        self.many += len(points)
        return first

    def done(self):
        self.tree = BVHTree.FromPolygons(np.concatenate(self.points).tolist(), self.faces)
        return self

    def through(self, start, way, far, most=8):
        """The locks a ray enters, from outside in: (lock, how far along)."""
        found, seen, at, step = [], set(), np.asarray(start, float), 1e-4
        way, gone = np.asarray(way, float), 0.0
        for _ in range(4 * most):
            hit = self.tree.ray_cast(at.tolist(), way.tolist(), far - gone)
            if hit[0] is None or len(found) >= most:
                break
            lock = self.owner[hit[2]]
            if lock not in seen:
                seen.add(lock)
                found.append((lock, gone + hit[3]))
            gone += hit[3] + step
            at = np.asarray(start, float) + way * gone
        return found


def around(low, turn=8.0, step=0.12):
    """Rays from all round: on a ball above the ears, level below them down to `low`. (round, start, way)"""
    out = []
    for side in np.arange(-180, 180, turn):
        a = np.radians(side)
        level = np.array([np.sin(a), -np.cos(a), 0.0])
        for high in np.radians(np.arange(5, 80, 10)):
            way = level * np.cos(high) + np.array([0, 0, np.sin(high)])
            out.append((side, store.MIDDLE + way * 3 * store.HEAD, -way))
        for z in np.arange(store.MIDDLE[2], low, -step):
            out.append((side, np.array([0, store.MIDDLE[1], z]) + level * 3 * store.HEAD, -level))
    return out


def layers(locks, skin):
    """How the locks lie on one another all round.

    holes: skin seen from behind or the side with hair both left and right of it; poke: an inner lock outermost with an outer
    one behind it; both: pairs of locks of different pieces each of which is in front somewhere; float: pairs with air between.
    """
    low = min(float(p[:, 2].min()) for p in locks.points)
    seen, grid = [], defaultdict(dict)
    for side, start, way in around(low):
        found = locks.through(start, way, 3 * store.HEAD)
        bare = min(
            (h[3] for t in skin for h in [t.ray_cast(start.tolist(), way.tolist())] if h[0] is not None),
            default=np.inf,
        )
        found = [(k, d) for k, d in found if d < bare]
        level = round(float(start[2]), 3)
        grid[level][side] = "hair" if found else "skin" if np.isfinite(bare) else "air"
        seen.append((side, level, found, bare))
    holes = []
    top = max(float(p[:, 2].max()) for p in locks.points)
    for level, row in grid.items():
        if level < low + 0.2 * (top - low):
            continue  # down here are the tips, with air between them
        sides = sorted(row)
        many = len(sides)
        for n, side in enumerate(sides):
            if row[side] == "hair" or abs(side) < 70:
                continue
            if not any(r.get(side) == "hair" for z, r in grid.items() if z < level):
                continue  # open below: that is the air between two tips
            near = [row[sides[(n + s * k) % many]] == "hair" for s in (-1, 1) for k in (1, 2)]
            if (near[0] or near[1]) and (near[2] or near[3]):
                holes.append((round(float(side)), round(float(level - store.MIDDLE[2]) / store.HEAD, 2)))
    front, poke, air = defaultdict(int), defaultdict(int), defaultdict(list)
    for _, _, found, bare in seen:
        for n, (a, da) in enumerate(found):
            for b, _ in found[n + 1 :]:
                front[a, b] += 1
                if locks.under[a] and not locks.under[b] and n == 0:
                    poke[a, b] += 1
            if n + 1 < len(found):
                b, db = found[n + 1]
                air[a, b].append(db - da)
            elif np.isfinite(bare):
                air[a, None].append(bare - da)
    named = lambda k: locks.names[k]  # noqa: E731
    both = [
        f"{named(a)}/{named(b)}"
        for (a, b), n in front.items()
        if a < b
        and locks.pieces[a] != locks.pieces[b]
        and min(n, front.get((b, a), 0)) >= max(2, 0.25 * (n + front.get((b, a), 0)))
    ]
    deep = [len(f) for side, level, f, _ in seen if abs(side) > 120 and f]
    fronts = defaultdict(int)
    for (a, b), n in front.items():
        fronts[named(a), named(b)] += n
    return {
        "front": dict(fronts),
        "layers_behind": float(np.median(deep)) if deep else 0.0,
        "single_behind": round(float(np.mean(np.array(deep) < 2)), 2) if deep else 1.0,
        "holes": holes,
        "poke": sorted({f"{named(a)}/{named(b)}" for (a, b), n in poke.items() if n >= 2}),
        "both": sorted(both),
        "floating": sorted(
            f"{named(a)}/{named(b) if b is not None else '皮肤'}"
            for (a, b), d in air.items()
            if len(d) >= 4 and np.median(d) > SOLE * store.HEAD and b is not None
        ),
    }


def covered(locks, lock, spots, out):
    """The share of these places over which other hair lies."""
    hid = 0
    for p, w in zip(spots, out, strict=True):
        found = locks.through(p + 1e-3 * w, w, store.HEAD, most=2)
        hid += any(k != lock for k, _ in found)
    return hid / max(len(spots), 1)


def strand(locks, lock, rings, parent_wide, skin):
    """What is wrong with one loose strand; `rings` (rows, 3, 3): left edge, ridge and right edge
    from its mouth in the parent to its tip."""
    middle = (rings[:, 0] + rings[:, 2]) / 2
    step = np.diff(middle, axis=0)
    way = unit(step)
    turn = np.degrees(np.arccos(np.clip((way[:-1] * way[1:]).sum(1), -1, 1)))
    wide = np.linalg.norm(rings[:, 0] - rings[:, 2], axis=1)
    far = np.r_[0, np.cumsum(np.linalg.norm(step, axis=1))]
    down = far / max(far[-1], 1e-9)
    body = float(wide[1:].max())
    wrong = []
    if len(turn) and turn[: max(2, len(turn) // 6)].max() > 50:
        wrong.append(f"根部折了 {turn[: max(2, len(turn) // 6)].max():.0f} 度，像倒钩")
    later = turn[max(2, len(turn) // 6) :]
    if len(later) and later.max() > 40:
        wrong.append(f"中间有硬折，{later.max():.0f} 度")
    top = rings[:, 1]
    quad = np.cross(rings[:-1, 2] - rings[:-1, 0], np.diff(top, axis=0))
    flip = (quad[:-1] * quad[1:]).sum(1) < 0
    if flip.any():
        wrong.append(f"面翻了 {int(flip.sum())} 处")
    if np.interp(0.92, down, wide) > 0.6 * body:
        wrong.append("尖是钝的")
    if parent_wide and body > 0.6 * parent_wide:
        wrong.append(f"太粗，有母束的 {body / parent_wide:.0%}")
    out = unit(top - middle)
    keep = down > 0.15
    hid = covered(locks, lock, top[keep], out[keep])
    if hid > 0.5:
        wrong.append(f"{hid:.0%} 被别的头发盖住，看不见")
    sunk = 0
    for p, w in zip(middle[keep], out[keep], strict=True):
        for tree in skin:
            hit = tree.ray_cast(p.tolist(), w.tolist(), 0.3 * store.HEAD)
            if hit[0] is not None and hit[1].dot(w.tolist()) > 0:
                sunk += 1
                break
    if sunk:
        wrong.append(f"{sunk} 圈埋进皮肤")
    return wrong
