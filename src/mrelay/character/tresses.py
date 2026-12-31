# SPDX-License-Identifier: GPL-3.0-only
"""Hair as groups: each group is one connected surface that only parts into locks where the drawing shows a notch.

A group is read in the view that faces it: `cuts` are the lines between its locks from the root down to the notch, the
first and the last one are its outline; `tips` are the points of the locks, one fewer than cuts. Two neighbours use the
same points down to their notch. How far off the head a group lies is read in a second view. No bpy.

Metres; x to her left, y back, z up. In a view: h to the right of the picture, z up, d towards who looks."""

from __future__ import annotations

import numpy as np

VIEWS = {  # view: x, y of the world from h, d
    "front": lambda h, d: (h, -d), "right": lambda h, d: (d, h), "back": lambda h, d: (-h, d), "left": lambda h, d: (-d, -h),
}  # fmt: skip
ACROSS = 4  # quads over a lock
UPPER, LOWER = 7, 7  # rows down to the notch, from there to the tip


def _smooth(points, n):
    """n points evenly along a soft curve through the given ones (centripetal Catmull-Rom)."""
    p = np.asarray(points, float)
    if len(p) == 2:
        return p[0] + (p[1] - p[0]) * np.linspace(0, 1, n)[:, None]
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for a, b, c, d in zip(q, q[1:], q[2:], q[3:], strict=False):
        t = np.linspace(0, 1, 16, endpoint=False)[:, None]
        k = max(np.linalg.norm(c - b), 1e-9)
        one = (c - a) / max(np.linalg.norm(b - a) + k, 1e-9) * k
        two = (d - b) / max(np.linalg.norm(d - c) + k, 1e-9) * k
        out.append(
            (2 * t**3 - 3 * t**2 + 1) * b + (t**3 - 2 * t**2 + t) * one
            + (3 * t**2 - 2 * t**3) * c + (t**3 - t**2) * two
        )  # fmt: skip
    line = np.vstack([*out, p[-1:]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = np.linspace(0, s[-1], n)
    return np.stack([np.interp(at, s, line[:, k]) for k in range(p.shape[1])], 1)


class Skull:
    """An egg about the head; below its widest part it goes straight down, as hair does."""

    def __init__(self, centre, size):
        self.centre, self.size = np.asarray(centre, float), np.asarray(size, float)

    def depth(self, view, h, z, lift):
        side = view in ("right", "left")
        sign = {"front": 1, "right": 1, "back": -1, "left": -1}[view]
        middle = sign * self.centre[1 if side else 0]
        toward = {"front": -1, "right": 1, "back": 1, "left": -1}[view] * self.centre[0 if side else 1]
        wide, deep = (self.size[1], self.size[0]) if side else (self.size[0], self.size[1])
        k = 1 + lift
        r = ((h - middle) / (wide * k)) ** 2 + (np.maximum(z - self.centre[2], 0) / (self.size[2] * k)) ** 2
        return toward + deep * k * np.sqrt(np.maximum(1 - r, 0))

    def out(self, p, least):
        """Points moved out of the egg, `least` of its size clear of it."""
        v = p - self.centre
        v[:, 2] = np.maximum(v[:, 2], 0)
        far = np.linalg.norm(v / self.size, axis=1)
        push = np.clip((1 + least) / np.maximum(far, 1e-3), 1, 1.6)[:, None]
        moved = self.centre + (p - self.centre) * [1, 1, 0] * push + (p - self.centre) * [0, 0, 1]
        moved[:, 2] = np.where(v[:, 2] > 0, self.centre[2] + v[:, 2] * push[:, 0], p[:, 2])
        return moved

    def crown(self, p, lift):
        """Roots at the top lie on the head, drawn together towards the whorl."""
        x = self.centre[0] + (p[:, 0] - self.centre[0]) * 0.6
        y = self.centre[1] + (p[:, 1] - self.centre[1]) * 0.45
        size = self.size * (1 + lift)
        far = ((x - self.centre[0]) / size[0]) ** 2 + ((y - self.centre[1]) / size[1]) ** 2
        return np.stack([x, y, self.centre[2] + size[2] * np.sqrt(np.maximum(1 - far, 0))], 1)


def edges(cuts, tips, tip=0.06):
    """For every lock its left and right border, (rows, 2) each. Neighbours agree down to the notch."""
    cuts = [np.asarray(c, float) for c in cuts]
    if len(cuts) != len(tips) + 1:
        raise ValueError(f"cuts 要比 tips 多一条：现在 {len(cuts)} 条 cuts、{len(tips)} 个 tips")
    upper = [_smooth(c, UPPER + 1) for c in cuts]
    out = []
    for k, end in enumerate(tips):
        end = np.asarray(end, float).reshape(-1, 2)  # one point, or the way of the middle line to the tip
        left, right = upper[k], upper[k + 1]
        middle = (left[-1] + right[-1]) / 2
        before = (left[-1] - left[-3] + right[-1] - right[-3]) / 2
        # The middle line leaves the notch the way the lock came down, then goes where it is drawn.
        way = _smooth(np.vstack([middle - before, middle, end]), 60)
        way = way[np.linalg.norm(way - middle, axis=1).argmin() :]
        way = _smooth(way, LOWER + 1)
        run = np.gradient(way, axis=0)
        angle = np.unwrap(np.arctan2(run[:, 1], run[:, 0]))
        turn = angle - np.arctan2(before[1], before[0])
        turn = (turn - 2 * np.pi * np.round(turn[0] / 2 / np.pi)) * np.minimum(np.arange(LOWER + 1) / 2, 1)
        t = np.linspace(0, 1, LOWER + 1)
        leaf = np.maximum((1 - t) ** 0.8 * (1 + 0.5 * t), tip)  # it stays full, then runs out
        lane = []
        for mine in (left, right):
            x, y = mine[-1] - middle  # the width turns with the lock
            off = np.stack([np.cos(turn) * x - np.sin(turn) * y, np.sin(turn) * x + np.cos(turn) * y], 1)
            lane.append(np.vstack([mine[:-1], way + off * leaf[:, None]]))
        out.append(tuple(lane))
    return out


def _row(line, z):
    """A second-view reading [(z, d), ...] at these heights."""
    p = np.asarray(line, float)
    p = p[np.argsort(p[:, 0])]
    return np.interp(z, p[:, 0], p[:, 1])


def build(group, skull):
    """One group: (points, quads, uv per point, lock per quad). Everything in metres, `cuts` and `tips` as [h, z].

    group: {"view", "cuts", "tips", "lift", "arch", "line": [[z, d]...] or "near" and "far": [[z, d]...]}. With `near`
    and `far`, its front and back seen from the side, it is a closed body; else a sheet that takes thickness later.
    `ends`: how deep each tip lies, or None: a lock that turns onto the cheek does not end in front of the face."""
    view, lift, arch = group["view"], group.get("lift", 0.08), group.get("arch", 0.16)
    lanes = edges(group["cuts"], group["tips"], group.get("tip", 0.06))
    n, rows = len(lanes), UPPER + LOWER + 1
    points, uv, quads, owner = [], [], [], []
    body, ends = "near" in group, group.get("ends")
    if ends and len(ends) != n:
        raise ValueError(f"ends 每个发尖一个，不知道的写 null：现在 {len(ends)} 个，发尖 {n} 个")
    u = np.linspace(0, 1, ACROSS + 1)
    left_all, right_all = lanes[0][0], lanes[-1][1]

    def place(flat, side, r, v):
        """From the picture into the world: how deep the point lies."""
        h, z = flat[:, 0], flat[:, 1]
        a, b = left_all[min(r, UPPER)], right_all[min(r, UPPER)]
        across = np.clip((h - a[0]) / (b[0] - a[0] if abs(b[0] - a[0]) > 1e-9 else 1e-9), 0, 1)
        if body:
            near, far = _row(group["near"], z), _row(group["far"], z)
            round_ = np.sqrt(np.maximum(1 - (2 * across - 1) ** 2, 0.02))
            fade = 1 if r <= UPPER else 1 - 0.75 * (r - UPPER) / LOWER
            return (near + far) / 2 + side * (near - far) / 2 * round_ * fade
        d = skull.depth(view, h, z, lift)
        if "line" in group:
            middle = np.array([(a[0] + b[0]) / 2])
            d = d + _row(group["line"], z) - skull.depth(view, middle, z, lift)
        return d

    index = {}
    for side in (1, -1) if body else (1,):
        for k, (left, right) in enumerate(lanes):
            ridge = 0.38 if k % 2 else 0.62  # one slope broad, the other steep
            grid = np.empty((rows, ACROSS + 1), int)
            for r in range(rows):
                flat = left[r] + (right[r] - left[r]) * u[:, None]
                wide = np.linalg.norm(right[r] - left[r])
                form = np.where(u < ridge, u / ridge, (1 - u) / (1 - ridge))
                form = np.sin(form * np.pi / 2)
                open_ = np.clip(r / 3, 0, 1)  # at the root the locks still lie together
                d = place(flat, side, r, u) + side * arch * wide * form * open_
                own = ends[k] if ends else None  # where the second view shows this tip
                late = (
                    0.0 if own is None else np.clip((r - UPPER * 0.5) / (rows - 1 - UPPER * 0.5), 0, 1) ** 1.2
                )
                if late:
                    d = d + (own - place(right[-1:] / 2 + left[-1:] / 2, side, rows - 1, u)) * late
                x, y = VIEWS[view](flat[:, 0], d)
                spots = np.stack([x, y, flat[:, 1]], 1)
                if not body:
                    spots += (skull.out(spots.copy(), 0.3 * lift) - spots) * (1 - late)
                    if r == 0 and spots[:, 2].min() > skull.centre[2] + 0.55 * skull.size[2]:
                        spots = skull.crown(spots, 0.5 * lift)
                for c in range(ACROSS + 1):
                    border = c in (0, ACROSS)
                    shared = border and r <= UPPER
                    key = (("cut", k + (c > 0)), r) if shared else (("lock", k, c), r)
                    # The two halves of a body meet all round it and along every lock once it is on its own.
                    rim = border and (r > UPPER or k + (c > 0) in (0, n))
                    key = (*key, 0 if rim or not body else side)
                    if key not in index:
                        index[key] = len(points)
                        points.append(spots[c])
                        uv.append(((k + u[c]) / n, 1 - r / (rows - 1)))
                    elif rim and body and side < 0:  # halfway between front and back
                        points[index[key]] = (points[index[key]] + spots[c]) / 2
                    grid[r, c] = index[key]
            for r in range(rows - 1):
                for c in range(ACROSS):
                    q = [grid[r, c], grid[r + 1, c], grid[r + 1, c + 1], grid[r, c + 1]]
                    quads.append(q if side > 0 else q[::-1])
                    owner.append(k)
            if body and side < 0:
                for r in (0, rows - 1):  # the ends are closed too
                    front = [
                        index[next(q for q in _keys(k, c, r, n) if q in index)] for c in range(ACROSS + 1)
                    ]
                    back = list(grid[r])
                    for c in range(ACROSS):
                        q = [front[c], front[c + 1], back[c + 1], back[c]]
                        q = [a for i, a in enumerate(q) if a not in q[:i]]
                        if len(q) > 2:
                            quads.append(q if r == 0 else q[::-1])
                            owner.append(k)
    return np.array(points), quads, np.array(uv), owner


def _keys(k, c, r, n):
    border = c in (0, ACROSS)
    if border and r <= UPPER:
        yield ("cut", k + (c > 0)), r, 1
        yield ("cut", k + (c > 0)), r, 0
    yield ("lock", k, c), r, 1
    yield ("lock", k, c), r, 0


def cap(skull, line, head=None, lift=0.05, around=48, down=14):
    """The layer under everything: closed over the crown, down to the hairline. `line`: [[degrees from the face, z], ...]
    for half the head. `head`: points of the head; the nape is not egg-shaped, there the layer lies on them."""
    angle = np.linspace(0, 2 * np.pi, around, endpoint=False)
    turn = np.degrees(np.abs((angle + np.pi) % (2 * np.pi) - np.pi))
    low = np.interp(turn, *np.asarray(line, float).T)
    size, points, quads = skull.size * (1 + lift), [], []
    top = skull.centre[2] + size[2]
    for r in range(1, down + 1):
        t = r / down
        lowest = np.arccos(np.clip((low - skull.centre[2]) / size[2], -0.85, 0.999))
        a = lowest * t
        flat, z = np.sin(a), skull.centre[2] + size[2] * np.cos(a)
        x = skull.centre[0] + size[0] * flat * np.sin(angle)
        y = skull.centre[1] - size[1] * flat * np.cos(angle)
        if head is not None:
            for i in np.flatnonzero(z < skull.centre[2]):
                way = np.array([np.sin(angle[i]), -np.cos(angle[i])])
                off = head[:, :2] - skull.centre[:2]
                out, aside = off @ way, np.abs(off @ [-way[1], way[0]])
                near = (np.abs(head[:, 2] - z[i]) < 0.12 * size[2]) & (aside < 0.12 * size[0]) & (out > 0)
                if near.any():
                    far = max(
                        out[near].max() * (1 + lift), np.hypot(x[i] - skull.centre[0], y[i] - skull.centre[1])
                    )
                    x[i], y[i] = skull.centre[:2] + way * far
        points.append(np.stack([x, y, z], 1))
    points = np.vstack([*points, [[skull.centre[0], skull.centre[1], top]]])
    for r in range(down - 1):
        for i in range(around):
            j = (i + 1) % around
            quads.append([r * around + i, (r + 1) * around + i, (r + 1) * around + j, r * around + j])
    last = len(points) - 1
    quads += [[last, i, i + 1, (i + 2) % around] for i in range(0, around, 2)]
    uv = np.stack([np.tile(angle / 2 / np.pi, down + 1)[: len(points)], np.linspace(1, 0, len(points))], 1)
    return points, quads, uv
