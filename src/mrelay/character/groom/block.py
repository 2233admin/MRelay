# SPDX-License-Identifier: GPL-3.0-only
"""Hair from a block, one step at a time, in the order kensyouen_Y works in (x.com/kensyouen_Y/status/2126241967948611995:
"split, extrude, fill the hole, bend, and one day it is hair"):

  1. `groom.cap`   a low hood round the head, as wide as the hair in the drawing, a colour for every lock;
  2. `groom.cut`   cut open from below between two locks, split a lock into several ends, make it longer or shorter;
  3. `groom.bend`  drag whole locks to their lines in the drawing; edges they share go along;
  4. `groom.finish` more faces and a thickness, once the form is right;
  5. `groom.open`  small locks come out of the big form last.

Every step changes the net itself and can be looked at at once. What is kept is only the low net of the outside (`Net`);
points, thickness and openings are put on it anew every time, so no step has to undo another one.
"""

from __future__ import annotations

import json
from functools import partial
from itertools import pairwise

import numpy as np
from mathutils.bvhtree import BVHTree

from ...core.ops import REGISTRY, Operation, Param, Result
from . import (
    apart,
    author,
    braid,
    even,
    hood,
    live,
    look,
    marks,
    mend,
    ops,
    over,
    plan,
    sprout,
    store,
    strand,
    style,
    views,
    volume,
)
from .guide import Guide, catmull, polar, tree_of, unit
from .sheet import lock_of

KEY = "mrelay_block"
FORMS = {  # the section of a lock from its left edge (0) to its right one (1)
    "圆": lambda x: 4 * x * (1 - x),
    "脊": lambda x: 1.8 * (1 - np.abs(2 * x - 1)) ** 1.3,
    "平": lambda x: 0.3 * np.minimum(1, 4 * np.minimum(x, 1 - x)),
}
TIP = 0.002  # a point is a ring this small, never a single point
CROWN = 0.05  # the small circle the hood begins with, as a share of the way down
SHORT = 5  # rows of faces the shortest lock has at least
WHOLE = {
    "刘海左": [-50, -17, 0.62],
    "刘海中": [-17, 17, 0.6],
    "刘海右": [17, 50, 0.62],
    "侧右": [50, 95, 1.05],
    "后右": [95, 140, 1.25],
    "后中右": [140, 180, 1.3],
    "后中左": [180, 220, 1.3],
    "后左": [220, 265, 1.25],
    "侧左": [265, 310, 1.05],
}


def _soft(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- the net
class Net:
    """The outside of the hood: for every lock its lines of points from the crown down, from its left edge to its right one
    as seen from outside. Locks lie in order round the head; two neighbours share the points of their edge down to where
    they are cut apart. It need not go all the way round: a fringe is a net whose last lock never met its first one."""

    def __init__(self, names, lines, points, **more):
        self.names, self.points = list(names), np.asarray(points, float).reshape(-1, 3)
        self.lines = [np.asarray(q, int) for q in lines]
        self.eye = more.get("eye")
        self.shoulder = more.get("shoulder")
        self.outlined = bool(more.get("outlined", False))
        self.sharp = dict(more.get("sharp") or {})  # lock -> 0 blunt .. 1 a point; as soon as it is cut free
        self.thick, self.round = float(more.get("thick", 0)), float(more.get("round", 0.5))
        self.form = dict(more.get("form") or {})  # lock -> one of FORMS, where it is not round
        self.open = dict(more.get("open") or {})  # small locks: name -> how they were drawn
        self.swell = dict(
            more.get("swell") or {}
        )  # lock -> how high its middle rises, as a share of its width
        self.layer = dict(more.get("layer") or {})  # lock -> how far it stands out where it hangs free

    def dump(self):
        return json.dumps(
            {
                "names": self.names,
                "lines": [q.tolist() for q in self.lines],
                "points": self.points.round(5).tolist(),
                "sharp": self.sharp,
                "outlined": self.outlined,
                "eye": self.eye,
                "shoulder": self.shoulder,
                "thick": self.thick,
                "round": self.round,
                "form": self.form,
                "open": self.open,
                "swell": self.swell,
                "layer": self.layer,
            },
            ensure_ascii=False,
        )

    @classmethod
    def load(cls, text):
        return cls(**json.loads(text))

    def beside(self, i):
        return (i - 1) % len(self.lines), (i + 1) % len(self.lines)

    def joined(self, i):
        """Down to which row lock `i` hangs together with the one before it and the one after it."""
        a, b = self.beside(i)

        def rows(p, q):
            n = min(len(p), len(q))
            same = p[:n] == q[:n]
            return int(n if same.all() else np.argmin(same)) - 1

        return rows(self.lines[i][0], self.lines[a][-1]), rows(self.lines[i][-1], self.lines[b][0])

    def at(self, name):
        if name not in self.names:
            raise ValueError(f"没有叫 {name} 的一束；现有：{'、'.join(self.names)}")
        return self.names.index(name)

    def parts(self, name):
        """The strands a lock was split into, by the name it had as one; the lock itself if it is whole."""
        found = [n for n in self.names if n.rpartition(".")[0] == name and n.rpartition(".")[2].isdigit()]
        return [self.at(n) for n in found] if found and name not in self.names else [self.at(name)]

    def tidy(self):
        """Drop the points nobody uses any more."""
        used, back = np.unique(np.concatenate([q.ravel() for q in self.lines]), return_inverse=True)
        sizes = np.cumsum([0, *[q.size for q in self.lines]])
        self.lines = [
            back[a:b].reshape(q.shape) for a, b, q in zip(sizes, sizes[1:], self.lines, strict=False)
        ]
        self.points = self.points[used]
        return used

    # ------------------------------------------------------------ steps
    def cut(self, i, row):
        """Cut lock `i` off from the one after it, from below up to `row`."""
        j = self.beside(i)[1]
        now = self.joined(i)[1]
        if row >= now:
            return False
        fresh = self.lines[j].copy()
        old = fresh[0, row + 1 : now + 1].copy()
        fresh[0, row + 1 : now + 1] = np.arange(len(old)) + len(self.points)
        self.points = np.concatenate([self.points, self.points[old]])
        self.lines[j] = fresh
        return True

    def zip(self, i, row):
        """The other way round: lock `i` and the one after it hang together again, from above down to `row`."""
        j = self.beside(i)[1]
        now, a, b = self.joined(i)[1], self.lines[i], self.lines[j].copy()
        ends = a.shape[1] - 1, b.shape[1] - 1
        row = min(row, *ends) if ends[0] == ends[1] else min(row, min(ends) - 1)
        if row <= now:
            return False
        one, two = a[-1, now + 1 : row + 1], b[0, now + 1 : row + 1].copy()
        self.points[one] = (self.points[one] + self.points[two]) / 2
        b[0, now + 1 : row + 1] = one
        self.lines[j] = b
        return True

    def widen(self, i, columns):
        """Lock `i` with that many columns of faces: new lines from the crown down, as a loop cut makes them."""
        q = self.lines[i]
        have = len(q) - 1
        if columns <= have:
            return
        t = np.linspace(0, have, columns + 1)
        whole = self.points[q]
        k = np.minimum(t.astype(int), have - 1)
        u = (t - k)[:, None, None]
        made = whole[k] * (1 - u) + whole[k + 1] * u
        lines = np.empty((columns + 1, q.shape[1]), int)
        lines[0], lines[-1] = q[0], q[-1]
        begin = len(self.points)
        lines[1:-1] = begin + np.arange((columns - 1) * q.shape[1]).reshape(columns - 1, -1)
        self.points = np.concatenate([self.points, made[1:-1].reshape(-1, 3)])
        self.lines[i] = lines

    def fork(self, i, names, row):
        """Lock `i` becomes several locks side by side that are cut apart up to `row`."""
        many = len(names)
        self.widen(i, max(len(self.lines[i]) - 1, 2 * many))
        q, old = self.lines[i], self.names[i]
        at = np.linspace(0, len(q) - 1, many + 1).round().astype(int)
        self.names[i : i + 1] = names
        self.lines[i : i + 1] = [q[a : b + 1].copy() for a, b in pairwise(at)]
        for told, usual in ((self.sharp, 1.0), (self.swell, 0.0), (self.layer, 0.0)):
            for n in names:
                told[n] = told.get(old, 0 if self.outlined else usual)
            if old not in names:
                told.pop(old, None)
        for k in range(many - 1):
            self.cut(i + k, row)

    def stretch(self, i, share):
        """The part of lock `i` that hangs free, that much longer or shorter, along the way it goes."""
        q = self.lines[i]
        row = max(self.joined(i))
        if row >= q.shape[1] - 1:
            raise ValueError(f"{self.names[i]}还没有剪开，先剪再改长短")
        t = np.arange(q.shape[1] - row) * share
        for line in q:
            p = self.points[line[row:]]
            k = np.minimum(t.astype(int), len(p) - 2)
            self.points[line[row + 1 :]] = (p[k] + (p[k + 1] - p[k]) * (t - k)[:, None])[1:]

    def gather(self, bends=0.0, tips=0.0):
        """Move the rows of the hanging part along the locks: closer where a lock bends (0 even, 1 as the bend asks) and
        towards its point. Rows two locks share stay where they are, and no face is added."""
        for i, q in enumerate(self.lines):
            start = max(*self.joined(i), 0)
            free = self.points[q[:, start:]]
            many = free.shape[1]
            if many < 4:
                continue
            fine = np.linspace(0, 1, 16 * (many - 1) + 1)
            curves = np.array([catmull(line, fine) for line in free])
            step = np.diff(curves.mean(0), axis=0)
            length = np.maximum(np.linalg.norm(step, axis=1), 1e-9)
            turn = np.arccos(np.clip((step[1:] * step[:-1]).sum(1) / length[1:] / length[:-1], -1, 1))
            bent = np.convolve(np.pad(np.r_[turn, turn[-1]] / length, 8, "edge"), np.ones(17) / 17, "valid")
            bent = np.sqrt(bent)  # what makes the gap between the faces and the curve the same everywhere
            mean = (bent * length).sum() / length.sum()
            wish = np.ones(len(length)) if mean < 1e-6 else 1 - bends + bends * bent / mean
            down = (np.cumsum(length) - length / 2) / length.sum()
            wish = np.clip(wish, 0.4, 2.5) * (1 + tips * down**2)
            sofar = np.r_[0, np.cumsum(wish * length)]
            at = np.interp(np.linspace(0, sofar[-1], many), sofar, fine)
            self.points[q[:, start + 1 : -1]] = [catmull(line, at[1:-1]) for line in free]

    def denser(self):
        """Every face becomes four. The old points stay; the new ones lie on a smooth curve through them."""
        points = [*self.points]

        def between(line, known):
            """The points half way along a line: known ones are taken, so shared edges stay shared."""
            p = self.points[line] if known is self.points else np.array([points[v] for v in line])
            q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
            return (9 * (q[1:-2] + q[2:-1]) - q[:-3] - q[3:]) / 16

        edges, rows = {}, []
        for q in self.lines:  # down every line
            out = np.empty((len(q), 2 * q.shape[1] - 1), int)
            for c, line in enumerate(q):
                out[c, ::2] = line
                mid = between(line, self.points)
                for r, p in enumerate(mid):
                    key = (int(line[r]), int(line[r + 1]))
                    if key in edges:
                        points[edges[key]] = (points[edges[key]] + p) / 2
                    else:
                        edges[key] = len(points)
                        points.append(p)
                    out[c, 2 * r + 1] = edges[key]
            rows.append(out)
        lines = [np.empty((2 * len(q) - 1, q.shape[1]), int) for q in rows]
        for i, q in enumerate(rows):  # across every row, on into the neighbour where the two hang together
            lines[i][::2] = q
            a, b = self.beside(i)
            for r in range(q.shape[1]):
                p = np.array([points[v] for v in q[:, r]])
                first, last = 2 * p[0] - p[1], 2 * p[-1] - p[-2]
                if r < rows[a].shape[1] and rows[a][-1, r] == q[0, r]:
                    first = points[rows[a][-2, r]]
                if r < rows[b].shape[1] and rows[b][0, r] == q[-1, r]:
                    last = points[rows[b][1, r]]
                e = np.concatenate([[first], p, [last]])
                mid = (9 * (e[1:-2] + e[2:-1]) - e[:-3] - e[3:]) / 16
                lines[i][1::2, r] = np.arange(len(mid)) + len(points)
                points.extend(mid)
        self.points, self.lines = np.array(points), lines

    def even(self, strength=1.0, most=0.02):
        """Let the surface run evenly: points move a little, roots, tips and the ends of the cuts stay.
        Returns how bumpy it was and is."""

        runs = even._runs(self.lines)
        held = [v for q in self.lines for v in (*q[:, 0], *q[:, -1])]
        for i, q in enumerate(self.lines):
            row = self.joined(i)[1]
            if 0 < row < q.shape[1] - 1:
                held.append(q[-1, row])
        before = even.bumps(self.points, runs)
        edges = [v for q in self.lines for v in (*q[0], *q[-1])]  # these were drawn after the picture
        self.points = even.even(self.points, runs, 10.0 * strength, held, most, edges)
        return before, even.bumps(self.points, runs)

    def bent(self, i, line, half=None):
        """Where the points of lock `i` belong if its middle runs along `line` (from somewhere under the crown to the
        point) and it is as wide as `half` says at the same places. Above the line it goes over into what is there."""
        q = self.lines[i]
        p = self.points[q]
        middle = (p[(len(q) - 1) // 2] + p[len(q) // 2]) / 2
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]
        begin = int(np.argmin(np.linalg.norm(middle[:-1] - line[0], axis=1)))
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        t = (far[begin:] - far[begin]) / (far[-1] - far[begin]) * run[-1]
        goal = middle.copy()
        goal[begin:] = np.stack([np.interp(t, run, line[:, k]) for k in range(3)], 1)
        if begin:
            goal[:begin] += (goal[begin] - middle[begin]) * _soft(np.arange(begin) / begin)[:, None]
        way, now = unit(np.gradient(middle, axis=0)), unit(np.gradient(goal, axis=0))
        off = p - middle
        axis, turn = np.cross(way, now), (way * now).sum(1)  # the rows turn with the way the lock goes
        off = (
            off
            + np.cross(axis, off)
            + np.cross(axis, np.cross(axis, off)) / (1 + np.maximum(turn, -0.9))[:, None]
        )
        if half is not None:
            left, right = self.joined(i)
            cut = far[min(max(left, right), len(far) - 2)]
            slim = (
                1 - self.sharp.get(self.names[i], 1.0) * np.clip((far - cut) / (far[-1] - cut), 0, 1) ** 2.2
            )
            have = np.linalg.norm(off[-1] - off[0], axis=1) / 2
            want = np.interp(t, run, half) / np.maximum(slim[begin:], 0.4)
            size = np.ones(len(middle))
            size[begin:] = np.clip(want / np.maximum(have[begin:], 1e-9), 0.3, 2.5)
            if begin:
                size[:begin] = 1 + (size[begin] - 1) * _soft(np.arange(begin) / begin)
            off = off * size[:, None]
        return goal + off

    def bend(self, told):
        """{lock: its new points}. An edge two locks share goes where both want it, and all of a lock follows its edges, so
        a neighbour nobody spoke of gives way as a whole, down to its point, and there is no step where the cut begins."""
        want = [told.get(i, self.points[q]) for i, q in enumerate(self.lines)]
        total, weight = np.zeros_like(self.points), np.zeros(len(self.points))
        for i, q in enumerate(self.lines):
            w = 1.0 if i in told else 0.15
            np.add.at(total, q, want[i] * w)
            np.add.at(weight, q, w)
        middle = total / weight[:, None]
        for i, q in enumerate(self.lines):
            end, x = q.shape[1] - 1, np.linspace(0, 1, len(q))[:, None, None]
            pull = []
            for edge, row in zip((0, -1), self.joined(i), strict=True):
                off = middle[q[edge]] - want[i][edge]
                fade = 1 - _soft((np.arange(end + 1) - row) / max(end - row, 1))
                pull.append(np.where(np.arange(end + 1)[:, None] <= row, off, off[row] * fade[:, None]))
            self.points[q] = want[i] + pull[0] * (1 - x) + pull[1] * x

    def edge_to_edge(self, bent, leave=()):
        """Neighbours on one net lie side by side: where their edges have slid a little past each other they meet half way,
        turned round the head, so nothing comes nearer to it. Whoever is on top later has nothing to push out of the way
        then. A lock that lies clearly over the next one, or crosses it, was meant to. `bent`: the locks that moved;
        `leave`: pairs of names to leave."""
        turn = [np.zeros((2, q.shape[1])) for q in self.lines]

        def seen(line):  # degrees round the head, how far out, how high
            p = self.points[line] - store.MIDDLE
            way = np.unwrap(np.degrees(np.arctan2(p[:, 0], -p[:, 1])), period=360)
            return way, np.linalg.norm(p[:, :2], axis=1), p[:, 2]

        for i, q in enumerate(self.lines):
            b = self.beside(i)[1]
            if (
                b == i
                or not {i, b} & set(bent)
                or {self.names[i], self.names[b]} in leave
                or {lock_of(self.names[i]), lock_of(self.names[b])} in leave
            ):
                continue
            row, mine, theirs = max(self.joined(i)[1], 0), q[-1], self.lines[b][0]
            both = seen(mine[row:]), seen(theirs[row:])
            wide = [
                np.linalg.norm(self.points[k[-1, row:]] - self.points[k[0, row:]], axis=1)
                for k in (q, self.lines[b])
            ]
            for (way, out, high), (way2, out2, high2), size, sign, into in (
                (*both, np.minimum(wide[0], np.median(wide[1])), 1, turn[i][1]),
                (*both[::-1], np.minimum(wide[1], np.median(wide[0])), -1, turn[b][0]),
            ):
                order = np.argsort(high2)
                there = np.interp(high, high2[order], way2[order], left=np.nan, right=np.nan)
                past = sign * ((way - there + 180) % 360 - 180)
                far = np.radians(past) * out
                gap = np.abs(out - np.interp(high, high2[order], out2[order]))
                ok = (past > 0.05) & (far < 0.6 * size) & (gap < 0.12 * store.HEAD) & (out > 0.1 * store.HEAD)
                ok[0] = False  # the point both have
                into[row:] -= sign * np.where(ok, past / 2, 0)
        for q, (one, two) in zip(self.lines, turn, strict=True):
            x = np.linspace(0, 1, len(q))[:, None]
            a = np.radians(one * (1 - x) + two * x)
            p = self.points[q] - store.MIDDLE
            cos, sin = np.cos(a), np.sin(a)
            self.points[q] = store.MIDDLE + np.stack(
                [p[..., 0] * cos - p[..., 1] * sin, p[..., 0] * sin + p[..., 1] * cos, p[..., 2]], -1
            )

    # ------------------------------------------------------------ what is made of it
    def _shaped(self):
        """Where the outside is: free ends run to their points, and a lock swells between its cuts."""
        p = self.points.copy()
        normal = self._normals(p)
        full, rings = np.ones(len(p)), {}
        for i, q in enumerate(self.lines):
            end, name = q.shape[1] - 1, self.names[i]
            sharp = self.sharp.get(name, 0 if self.outlined else 1.0)
            left, right = self.joined(i)
            place = self.points[q]
            x = np.linspace(0, 1, len(q))
            rows = np.arange(end + 1)
            middle = (place[(len(q) - 1) // 2] + place[len(q) // 2]) / 2
            far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]
            free = [
                np.clip((far - far[max(j, 0)]) / max(far[-1] - far[max(j, 0)], 1e-9), 0, 1)
                for j in (left, right)
            ]
            hangs = min(free[0][-1], free[1][-1]) > 0  # both sides are free: only then can it come to a point
            w = [1 - (sharp if hangs else 0.6 * sharp) * v**2.2 for v in free]
            side = np.where(x < 0.5, 0, 1)
            width = np.stack([w[s] for s in side])
            made = middle + (place - middle) * width[..., None]
            near = max(
                min(left, right), 0
            )  # between the cuts it swells, up at the crown it is still one surface
            grown = _soft(rows / max(near, 1)) if near else np.ones(end + 1)
            high = FORMS[self.form.get(name, "圆")](x)
            slim = np.minimum(*w)
            pointed = sharp > 0.95
            if self.outlined:
                span = np.linalg.norm(place[-1] - place[0], axis=1)
                slim *= np.minimum(1, span / max(2 * self.thick, 0.03))
                pointed |= span[-1] <= TIP * 2.1
            swell = self.round * max(self.thick, 0.03) * high[:, None] * grown * slim
            if name in self.swell or name in self.layer:
                broad = np.linalg.norm(place[-1] - place[0], axis=1)
                swell = swell + self.swell.get(name, 0.0) * broad * high[:, None] * grown * slim
                swell = swell + self.layer.get(name, 0.0) * _soft((far - far[near]) / (0.2 * store.HEAD))
            made = made + normal[q] * swell[..., None]
            if hangs and pointed:
                across = unit(place[-1, -1] - place[0, -1])
                n = unit(normal[q[:, -1]].mean(0))
                a = np.pi * (1 - (np.arange(len(q)) + 0.5) / len(q))[:, None]
                made[:, -1] = middle[-1] + TIP * (np.cos(a) * across + np.sin(a) * n)
                rings[i] = middle[-1] + TIP * (np.cos(a) * across - np.sin(a) * n)
            inside = np.ones(q.shape, bool)
            inside[0, : left + 1] = inside[-1, : right + 1] = False
            p[q[inside]] = made[inside]
            full[q[inside]] = np.broadcast_to(np.maximum(slim, 0) ** 0.6, q.shape)[inside]
        return p, self._normals(p), full, rings

    def _normals(self, p):
        n = np.zeros_like(p)
        for q in self.lines:
            a, b, c, d = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]
            m = np.cross(p[c] - p[a], p[d] - p[b])
            for corner in (a, b, c, d):
                np.add.at(n, corner, m)
        return unit(n)

    def lid(self):
        """The small hole at the crown is filled with a ladder of faces; a net that does not go round has none."""
        if any(q[-1, 0] != self.lines[self.beside(i)[1]][0, 0] for i, q in enumerate(self.lines)):
            return []
        round_ = np.concatenate([q[:-1, 0] for q in self.lines]).tolist()
        n = len(round_)
        if n % 2:
            return []
        return [[round_[k], round_[k + 1], round_[n - 2 - k], round_[n - 1 - k]] for k in range(n // 2 - 1)]

    def build(self):
        """The mesh, in head units, with what `store` wants to know about it. The first points are those of the net."""
        p, normal, full, rings = self._shaped()
        faces, owner, tips = [], [], []
        many = len(p)
        ring = np.zeros(many, int)
        whose = np.zeros(many, int)
        solid = self.thick > 0
        lid = self.lid()
        for i, q in enumerate(self.lines):
            ring[q], whose[q] = np.arange(q.shape[1])[None], i
            cells = np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]], -1).reshape(-1, 4)
            made = [cells]
            if solid:
                made.append(cells[:, [0, 3, 2, 1]] + many)  # split along the same diagonal as the outside
                left, right = (max(j, 0) for j in self.joined(i))
                a, b = q[0, left:], q[-1, right:]
                made.append(np.stack([a[:-1] + many, a[1:] + many, a[1:], a[:-1]], -1))
                made.append(np.stack([b[:-1], b[1:], b[1:] + many, b[:-1] + many], -1))
                if not lid and self.outlined:
                    top = q[:, 0]
                    made.append(np.stack([top[:-1], top[1:], top[1:] + many, top[:-1] + many], -1))
                end = q[:, -1]
                if i in rings:
                    tips += [*end.tolist(), *(end + many).tolist()]
                else:
                    made.append(np.stack([end[1:], end[:-1], end[:-1] + many, end[1:] + many], -1))
            made = np.concatenate([m.reshape(-1, 4) for m in made])
            faces += made.tolist()
            owner += [i] * len(made)
        if lid:
            faces += lid
            owner += [int(whose[f[0]]) for f in lid]
            if solid:
                faces += [[v + many for v in f[::-1]] for f in lid]
                owner += [int(whose[f[0]]) for f in lid]
        if solid:
            ends = [(self.lines[i][:, -1], half) for i, half in rings.items()]

            def inside(deep):
                out = p - normal * deep[:, None]
                for end, half in ends:
                    out[end] = half
                return out

            inner = inside(
                even.fitting(p, inside, faces, even.deep(p, normal, self.lines, self.thick * full))
            )
            p, ring, whose = np.concatenate([p, inner]), np.tile(ring, 2), np.tile(whose, 2)
        else:
            tips = [v for i in rings for v in self.lines[i][:, -1].tolist()]
        meta = {
            "group": "一体",
            "name": list(self.names),
            "split": [self.joined(i) for i in range(len(self.lines))],
            "lines": [q.tolist() for q in self.lines],
            "face": owner,
            "at": np.stack([whose, 0 * whose, ring], -1),
        }
        return p, [tuple(map(int, f)) for f in faces], None, {}, sorted(set(tips)), meta


# ---------------------------------------------------------------- the block
def _asked(told, columns):
    """The locks as the agent named them, in order round the head, with how many columns each gets."""
    rows = []
    for name, spec in told.items():
        try:
            a, b, long = (float(v) for v in spec[:3])
            many = int(spec[3]) if len(spec) > 3 else max(1, round((b - a) / (360 / columns)))
        except (TypeError, ValueError, IndexError):
            raise ValueError(
                f"{name}写成 [从几度, 到几度, 垂到几个头长]，例如 [-17, 17, 0.6]；0 度是正脸"
            ) from None
        if b <= a or long <= 0.1 or many < 1:
            raise ValueError(f"{name}的角度要从小到大，长度要大于 0.1 个头")
        rows.append([name, a, b, long, many])
    rows.sort(key=lambda r: r[1])
    if len(rows) < 3:
        raise ValueError("一圈至少分三束")
    for one, two in zip(rows, [*rows[1:], None], strict=True):
        gap = (two[1] if two else rows[0][1] + 360) - one[2]
        if abs(gap) > 0.6:
            raise ValueError(
                f"{one[0]}和{(two or rows[0])[0]}之间差 {gap:.0f} 度；要一束接一束绕满一圈，共 360 度"
            )
    if sum(r[4] for r in rows) % 2:
        max(rows, key=lambda r: (r[2] - r[1]) / r[4])[4] += 1
    return rows


def _hood_of(head, rows, many, loose):
    """The low hood on a guide round the head."""
    long = max(r[3] for r in rows)
    guide = Guide(head, {"height": long, "offset": loose, "fit_y": 0.35, "clear": 0})
    down, ends = np.linspace(CROWN, 1, 400), []
    for _, a, b, length, _ in rows:
        high = guide.put(polar(np.full(len(down), (a + b) / 2), down))[:, 2]
        low = high <= head.top - length * store.HEAD
        ends.append(float(down[int(np.argmax(low))]) if low.any() else 1.0)
    # the shortest lock needs rows enough to be cut and bent; below it they lie further and further apart
    short, long_ = min(ends), max(ends)
    first = max(SHORT, round(many * (short - CROWN) / (long_ - CROWN)))
    levels = np.linspace(CROWN, short, first + 1).tolist()
    step = levels[1] - levels[0]
    while levels[-1] < long_ - 1e-6:
        step = min(step * 1.25, 1.3 * (long_ - CROWN) / many)
        levels.append(min(levels[-1] + step, long_))
    levels = np.array(levels)
    names, lines, points = [], [], []
    edge = {}  # (angle, row) -> point: neighbours share what they have at the same height
    for (name, a, b, _, columns), end in zip(rows, ends, strict=True):
        angles = np.linspace(a, b, columns + 1)
        n = max(SHORT, int(np.argmin(np.abs(levels - end))))
        at = np.r_[levels[:n], end]
        q = np.empty((columns + 1, n + 1), int)
        place = guide.put(polar(angles[:, None], at[None]).reshape(-1, 2)).reshape(columns + 1, n + 1, 3)
        for c in range(columns + 1):
            for r in range(n + 1):
                key = (round(float(angles[c]) % 360, 2) % 360, round(float(at[r]), 5))
                border = c in (0, columns)
                if border and key in edge:
                    q[c, r] = edge[key]
                    continue
                q[c, r] = len(points)
                points.append(place[c, r])
                if border:
                    edge[key] = q[c, r]
        names.append(name)
        lines.append(q)
    return Net(names, lines, points), guide


def _paper(seen, sheets):
    """{view: where the drawing is not paper}, without the views held out."""
    masks = {}  # mostly all views lie on one sheet
    for path in {v.path for v in seen.values()} & set(sheets):
        rgb = sheets[path]
        edge = np.median(np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), 0)
        masks[path] = np.linalg.norm(rgb - edge, axis=2) > 0.08
    return {name: masks[v.path] for name, v in seen.items() if v.path in masks}


def _run_of(row, x):
    """The first and the last pixel of what lies round column `x` without a gap wider than a few pixels."""
    on = np.nonzero(row)[0]
    if not len(on):
        return None
    parts = np.split(on, np.nonzero(np.diff(on) > max(4, len(row) // 200))[0] + 1)
    best = min(parts, key=lambda p: max(p[0] - x, x - p[-1], 0))
    return (best[0], best[-1]) if max(best[0] - x, x - best[-1]) < len(row) / 50 else None


def fit(net, head, seen, sheets):
    """Make the hood as wide, as deep and as high as the drawn hair, row by row; never into the head."""
    paper = _paper(seen, sheets)
    if not paper:
        return []
    middle = np.array([*head.middle[:2], 0.0])
    p = net.points
    rows = max(q.shape[1] for q in net.lines)
    level = [np.unique(np.concatenate([q[:, r] for q in net.lines if r < q.shape[1]])) for r in range(rows)]
    top = p[:, 2].max()
    # the height first: over the middle of the head, by what several columns say, so that one loose hair does not count
    high = []
    for name, on in paper.items():
        view = seen[name]
        mid = view.pixels(np.array([[*middle[:2], head.middle[2]]]))[0]
        for x in np.linspace(-0.22, 0.22, 9) * store.HEAD * view.scale + mid[0]:
            if 0 <= int(x) < on.shape[1]:
                column = np.nonzero(on[: int(mid[1]), int(x)])[0]
                if len(column):
                    high.append((mid[1] - column[0]) / view.scale / (top - head.middle[2]))
    said = []
    if high:
        k = float(np.clip(np.median(high), 0.9, 1.4))
        up = p[:, 2] > head.middle[2]
        p[up, 2] = head.middle[2] + (p[up, 2] - head.middle[2]) * k
        said.append(f"高度 ×{k:.2f}")
    share, last = [], {}
    for on_row in level:
        z = float(p[on_row, 2].mean())
        found = {}
        if z > head.bottom:
            for name, on in paper.items():
                view = seen[name]
                mid = view.pixels(np.array([[*middle[:2], z]]))[0]
                y = round(float(mid[1]))
                run = _run_of(on[y], mid[0]) if 0 <= y < len(on) else None
                if run is None:
                    continue
                mine = view.pixels(p[on_row])[:, 0] - mid[0]
                for way, reach, now in ((1, run[1] - mid[0], mine.max()), (-1, mid[0] - run[0], -mine.min())):
                    if now > 1:
                        d = view.right * way
                        a = float(np.degrees(np.arctan2(d[0], -d[1])) % 360)
                        found.setdefault(round(a), []).append(float(np.clip(reach / now, 0.85, 1.5)))
            last = {a: float(np.mean(v)) for a, v in found.items()} or last
        share.append(dict(last))
    angles = sorted({a for s in share for a in s})
    if angles:
        table = np.array([[s.get(a, np.nan) for a in angles] for s in share])
        for c in range(len(angles)):  # rows that say nothing take what the next one says
            known = np.nonzero(np.isfinite(table[:, c]))[0]
            table[:, c] = np.interp(np.arange(rows), known, table[known, c]) if len(known) else 1
        if rows > 2:
            table[1:-1] = (table[:-2] + 2 * table[1:-1] + table[2:]) / 4
        for on_row, line in zip(level, table, strict=True):
            d = p[on_row] - [*middle[:2], 0]
            a = np.degrees(np.arctan2(d[:, 0], -d[:, 1])) % 360
            p[on_row, :2] = middle[:2] + d[:, :2] * np.interp(a, angles, line, period=360)[:, None]
        said.append(f"宽窄 ×{table.min():.2f}–{table.max():.2f}")
    p += _outwards(net, head, 0.03)
    return said


def _cells(net, locks=None):
    lines = net.lines if locks is None else [net.lines[i] for i in locks]
    return np.concatenate(
        [np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]], -1).reshape(-1, 4) for q in lines]
        + ([np.array(net.lid(), int).reshape(-1, 4)] if locks is None else [])
    )


def _clearance(p, cells, depth):
    """A corner answers for itself, its two edges and the face. A coarse face may cut through skin in the middle."""
    corner = p[cells]
    spots = np.concatenate([corner, (corner + np.roll(corner, 1, 1)) / 2, corner.mean(1, keepdims=True)], 1)
    deep = depth(spots.reshape(-1, 3)).reshape(spots.shape[:2])
    need = np.zeros(len(p))
    for k in range(4):
        np.maximum.at(need, cells[:, k], deep[:, [k, 4 + k, 4 + (k + 1) % 4, 8]].max(1))
    return need


def _toward(p, cells, tree, eye, gap, spread=False):
    """Clear the visible surface along the eye only. At the shoulder ease the change over nearby rows."""
    travel = 3 * store.HEAD
    direction = (-eye).tolist()

    def depth(a):
        hit = tree.ray_cast((a + eye * travel).tolist(), direction)
        return travel - hit[3] + gap if hit[0] is not None else 0

    need = _clearance(p, cells, lambda a: np.array([depth(v) for v in a]))
    if spread and np.any(need):
        i, j = cells.ravel(), np.roll(cells, 1, 1).ravel()
        edge = p[i] - p[j]
        run = np.linalg.norm(edge - np.outer(edge @ eye, eye), axis=1)
        for _ in range(6):
            np.maximum.at(need, i, need[j] - 0.55 * run)
            np.maximum.at(need, j, need[i] - 0.55 * run)
    return need[:, None] * eye


def _outwards(net, head, gap):
    """What brings the net out of the head, `gap` above the skin."""
    cells = _cells(net)
    if net.eye is not None:
        return _toward(net.points, cells, head.tree, np.asarray(net.eye), gap)
    skin = Guide(head, {"offset": gap, "fit_x": 1, "fit_y": 1, "clear": 0})
    p = net.points.copy()
    for _ in range(4):
        need = _clearance(p, cells, lambda a: -skin.locate(a)[1])
        if need.max() < 1e-3:
            break
        p += skin.locate(p)[2] * need[:, None]
    return p - net.points


def _kept_out(net, head, was=None):
    """A line drawn a little wrong must not take a lock through the head. Under the chin there is no head any more.
    Gives how far every lock had to come out. Points that still lie where they `was` are left alone."""
    chin = store.MIDDLE[2] - store.HEAD / 2
    push = _outwards(net, head, max(net.thick, 0.04) + (0.035 if net.eye is not None else 0.02))
    push *= _soft((net.points[:, 2] - chin + 0.4) / 0.4)[:, None]
    if net.shoulder:
        if head.body is None:
            raise ValueError("要绕开肩膀，先在头发面板里指定身体的网格")
        eye = views.View(views.TURN[net.shoulder]).eye
        gap = max(net.thick, 0.045) + 0.05
        push += _toward(net.points + push, _cells(net), head.body, eye, gap, spread=True)
    if was is not None:
        push[np.abs(net.points - was).max(1) < 1e-6] = 0
    net.points += push
    far = np.linalg.norm(push, axis=1)
    return {n: float(far[q].max()) for n, q in zip(net.names, net.lines, strict=True)}


# ---------------------------------------------------------------- on the object
DRAWN = "mrelay_drawn_sheet"
LAID = "mrelay_laid_locks"


def remember(obj, group, x):
    """Keep the outside vertex indices before the lips obscure some of them in store.read.
    Until the first cut the stroke editor still owns the mesh, including mirrored strokes."""
    small = {s["name"]: s for s in group["strands"] if "from" in s and s.get("show", True)}
    lines = {n: q for n, q in zip(x[5]["name"], x[5]["lines"], strict=True) if n not in small}
    if not lines or any(not q or min(map(min, q)) < 0 for q in lines.values()):
        return
    hair = strand.settings(group["hair"])
    openings = {
        n: {
            "points": s["points"],
            "hair": strand.settings(group["hair"], {"smoothness": 7, "root_in": 0}, s["hair"]),
            "from": s["from"],
            "guide": group["guide"],
        }
        for n, s in small.items()
    }
    obj[DRAWN] = json.dumps(
        {"lines": lines, "thick": hair["thickness"] * hair["thickness_ratio"], "open": openings},
        ensure_ascii=False,
    )
    obj["mrelay_block_points"] = len(x[0])


def _have(context, name=""):
    found = [o for o in live.hair(context.scene) if KEY in o or DRAWN in o]
    if name:
        found = [o for o in found if o.name == name]
    if not found:
        raise ValueError("还没有罩子，先用 groom.cap 或 groom.hood")
    return found[0]


def _read(obj, where):
    """The net of an object, with what was dragged by hand since the last step."""
    mesh = obj.data
    many = obj.get("mrelay_block_points", 0)
    if "hair_made" not in mesh.attributes or len(mesh.vertices) != many:
        raise ValueError(
            f"{obj.name} 的面被别的工具改过（缝合、修补），分步的工具接不上了；"
            "用 groom.versus back=true 退回，或者用 groom.cap 重新罩一张"
        )
    now = store.rest_points(obj, store.read(obj)[0])
    if KEY not in obj:
        drawing = json.loads(obj[DRAWN])
        lines = drawing.pop("lines")
        net = Net(list(lines), list(lines.values()), where.into(obj, now), outlined=True, round=0, **drawing)
        net.tidy()
        return net
    net = Net.load(obj[KEY])
    made = store._get(mesh, "hair_made", "vector", 3)
    away = where.into(obj, now) - where.into(obj, made)
    n = len(net.points)
    net.points += np.where(np.linalg.norm(away[:n], axis=1)[:, None] > 1e-4, away[:n], 0)
    return net


def _form(net, x, head):
    """The big form as something to draw on: a guide that lies where the hood lies, and the hood itself."""
    tree = BVHTree.FromPolygons(x[0].tolist(), [f for f in x[1]])
    long = (head.top - float(net.points[:, 2].min())) / store.HEAD
    params = {"height": max(long, 0.5), "offset": 0.1, "clear": 0}
    return Guide(head, params, Guide(head, params).fitted(tree)), tree


def _free_line(seen, spec):
    first, second = views.pair(seen, spec.get("views"))
    if "gap" in spec and (not views._number(spec["gap"]) or spec["gap"] < 0):
        raise ValueError("小束和下面发面的间距 gap 写零或正数，单位和厚度一样")
    rows = spec["stations"]
    if (
        not isinstance(rows, list)
        or len(rows) < 2
        or any(
            not isinstance(row, list) or len(row) != 4 or not all(views._number(x) for x in row)
            for row in rows
        )
    ):
        raise ValueError("小束的 stations 至少两排，每排写两张图的列、第一张的行和宽度")
    rows = np.asarray(rows, float)
    points = views.paired(first, second, rows[:, :3])
    if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) < 1e-6):
        raise ValueError("小束相邻两排重合了，去掉重复的点")
    width = rows[:, 3] / first.scale
    if np.any(width < 0) or np.any(width[1:-1] == 0) or not width.any():
        raise ValueError("宽度要为正，只有根和尖可以写零")
    told = spec.get("hair", {})
    if not isinstance(told, dict) or set(told) - {"thickness", "thickness_ratio", "ridge", "smoothness"}:
        raise ValueError("沿 stations 开口，hair 可写 thickness、thickness_ratio、ridge 和 smoothness")
    hair = strand.settings(hood.HAIR, {"thickness": 0.55 * width.max()})
    hair.update({k: style.checked("hair", k, v) for k, v in told.items()})
    if hair["thickness"] * hair["thickness_ratio"] <= 0:
        raise ValueError("从开口长出的小束要有厚度")
    return sprout.FreeLine(points, width / 2, first.eye, hair)


def _clear_rings(rings, *, tree, eye, gap):
    """Bring each whole cross section over the hair below, easing out of the opening."""
    many, around, _ = rings.shape
    q = np.arange(many * around).reshape(many, around)
    side = np.roll(q, 1, axis=1)
    cells = np.stack([q[:-1], q[1:], side[1:], side[:-1]], -1).reshape(-1, 4)
    need = _toward(rings.reshape(-1, 3), cells, tree, eye, gap, spread=True) @ eye
    depth = rings.mean(axis=1) @ eye
    outer = depth + need.reshape(many, around).max(axis=1)
    for _ in range(5):
        average = (outer[2:] + 2 * outer[1:-1] + outer[:-2]) * 0.25
        outer[1:-1] = np.maximum(outer[1:-1], average)
    rise = (outer - depth) * store.ease(np.arange(1, many + 1) / (sprout.EASE * many))
    return rings + rise[:, None, None] * eye


def _grown(context, net, head, seen):
    """The mesh of the net with its small locks; what has to be said about them."""
    x, said = net.build(), []
    if not net.open:
        return x, said
    guide = None
    for name, spec in net.open.items():
        if "stations" in spec:
            line = _free_line(seen, spec)
            clear = None
            if "gap" in spec:
                clear = partial(_clear_rings, tree=tree_of(x[0], x[1]), eye=line.out, gap=spec["gap"])
            x = sprout.grow_line(x, name, line, spec["from"], clear=clear)
            continue
        if "points" in spec:
            x = sprout.grow(
                style.guide_of(spec, head),
                x,
                name,
                spec["points"],
                spec["hair"],
                style.below([x]),
                spec["from"],
            )
            continue
        if guide is None:
            guide, tree = _form(net, x, head)
        lines = views.told_lines(spec["seen"], seen)
        if spec.get("weave"):
            x = _braided(guide, x, name, spec, lines, seen, tree)
            continue
        points, wide, words = hood._stroke(guide, seen, lines, tree, False, 7, -0.02)
        said += [f"{name}：{w}" for w in words]
        width = wide.get("width", 0.1)
        thick = {"thickness": round(float(np.clip(0.55 * width, 0.02, max(net.thick, 0.05))), 4)}
        hair = strand.settings(hood.HAIR, {**wide, **thick, **(spec.get("hair") or {})})
        x = sprout.grow(guide, x, name, points, hair, None, spec.get("from") or "")
    return x, said


def _braided(guide, x, name, spec, lines, seen, tree):
    """A braid along the drawn line; every strand comes out of an opening of its own."""
    points, wide, _ = hood._stroke(guide, seen, lines, tree, False, 9, 0.0)
    t = np.linspace(0, len(points) - 1, 60)
    q = np.stack([np.interp(t, np.arange(len(points)), points[:, k]) for k in range(3)], 1)
    # A braid has a round section. A ribbon's foreshortening correction would inflate it at the temples.
    widths = [
        line[:, 2].max() / seen[k].scale
        for k, line in lines.items()
        if line.shape[1] == 3 and line[:, 2].any()
    ]
    half = max(widths, default=wide.get("width", 0.2)) / 2
    q[:, 2] += 0.6 * half * _soft(np.linspace(0, 6, 60))  # it lies on the hair, not in it
    middle = guide.put(q[:, :2], q[:, 2])
    out = guide.locate(middle)[2]
    told = {k: spec[k] for k in ("strands", "turns") if spec.get(k)}
    made = braid.weave(middle, half, out, spec["weave"], **told)
    # the strands are gathered from a row of openings side by side above the braid, one face of the net for each
    near = np.array(x[0])[[f for f in x[1] if len(f) == 4]]
    near = near[np.argsort(np.linalg.norm(near.mean(1) - middle[0], axis=1))[:12]]
    cell = float(np.median(np.linalg.norm(near - np.roll(near, 1, 1), axis=2)))
    run = unit(middle[3] - middle[0])
    side = unit(np.cross(run, out[0]))
    order = np.argsort([(p[0] - middle[0]) @ side for p, _ in made])
    for k in range(len(made)):
        path, own = made[k]
        row = int(np.nonzero(order == k)[0][0]) - (len(made) - 1) / 2
        root = middle[0] + 1.05 * cell * row * side - (0.6 + 0.25 * len(made)) * cell * run
        path = np.r_[[root, 0.45 * root + 0.55 * path[0]], path]
        at, off, _ = guide.locate(path)
        off[0] = 0
        rings = {
            "width": round(1.6 * own, 4),
            "thickness": round(0.65 * own, 4),
            "ridge": 0.5,
            "curve": [0.45, 1, 1, 1, 0.2],
        }
        hair = strand.settings(
            hood.HAIR, {**rings, "smoothness": min(80, 2 * len(path))}, spec.get("hair") or {}
        )
        x = sprout.grow(guide, x, f"{name}.{k + 1}", np.c_[at, off], hair, None, spec.get("from") or "")
    return x


def _write(context, obj, net, head, where, seen):
    x, said = _grown(context, net, head, seen)
    made = where.out(obj, x[0])
    mesh = author._fresh(obj, made, x[1])
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    store.mark(obj, x)
    sharp = np.zeros(len(made), np.float32)
    sharp[x[4]] = 1
    store._put(mesh, "crease_vert", "FLOAT", "POINT", "value", sharp)
    store.write(obj, made, made)
    store._put(mesh, "hair_made", "FLOAT_VECTOR", "POINT", "vector", np.asarray(made, np.float32))
    obj.pop(DRAWN, None)
    obj[KEY] = net.dump()
    obj["mrelay_block_points"] = len(made)
    obj[mend.SHEET] = net.thick <= 0
    ops._refill(context)
    live.run(context.scene)
    even.shade(obj.data)
    return said


def _shown(context, values, text, obj, net, said, seen):
    """What the agent gets back after every step: the picture, the numbers, and which step comes next."""
    out = {
        "object": obj.name,
        "faces": len(obj.data.polygons),
        "locks": {
            n: {"rows": q.shape[1] - 1, "columns": len(q) - 1, "joined": list(net.joined(i))}
            for i, (n, q) in enumerate(zip(net.names, net.lines, strict=True))
        },
    }
    if values.get("look", True) and look.unheld(context.scene, seen):
        shown = look._look(context, {"names": True})
        out |= {k: v for k, v in shown.outputs.items() if k not in out}
        said = [*said, shown.message]
    return Result(True, "；".join([text, *said]), out)


def _start(context):
    author._leave_edit(context)
    head, where = author._place(context)
    live.runnable(context.scene)
    return head, where, look._calibrated(context.scene, False)[0]


# ---------------------------------------------------------------- the operations
def _cap(context, values):
    head, where, seen = _start(context)
    told = _told(context, values, "locks", "locks", "绕头的分法") or WHOLE
    rows = _asked(told, max(int(values.get("columns") or 14), 6))
    net, _ = _hood_of(head, rows, max(int(values.get("rows") or 6), 3), float(values.get("loose") or 0.1))
    sheets = {v.path: look._sheet(v.path) for v in seen.values() if v.path}
    held = json.loads(context.scene.mrelay_groom.held or "[]")
    drawn = {k: v for k, v in seen.items() if k not in held}
    said = fit(net, head, drawn, sheets) if values.get("fit", True) else []
    name = values.get("name") or "Hair.罩子"
    obj = context.scene.objects.get(name)
    if obj is not None and KEY not in obj:
        raise ValueError(f"已经有一个叫 {name} 的物体，换个名字")
    if obj is None:
        obj = author._object(context, name)
        smooth = obj.modifiers.new("细分", "SUBSURF")
        smooth.levels, smooth.render_levels = 0, 2
    said += _write(context, obj, net, head, where, seen)
    said.append("照图看外形对不对，对了再用 groom.cut 剪开")
    text = f"在 {context.scene.mrelay_groom.head.name} 上罩好了：{len(rows)} 束"  # the head may be a guess
    return _shown(context, values, text, obj, net, said, seen)


def _row(net, i, value, seen):
    """Where a cut ends: a share of the lock from the point up, or the pixel in a view where the gap begins."""
    q = net.lines[i]
    end = q.shape[1] - 1
    if isinstance(value, dict):
        ((view, spot),) = value.items()
        if view not in seen:
            raise ValueError(f"没有 {view} 这张图；有：{'、'.join(seen)}")
        pixels = seen[view].pixels(net.points[q[-1]])
        return int(
            np.clip(np.argmin(np.linalg.norm(pixels - np.asarray(spot[:2], float), axis=1)), 0, end - 1)
        )
    share = float(value)
    if not 0 <= share <= 1:
        raise ValueError(
            '剪多深写 0 到 1：从发尖往上占这一束的多少；或者写裂口顶端的像素，如 {"front": [512, 300]}'
        )
    return int(np.clip(round(end * (1 - share)), 0, end))


def _told(context, values, key, part, what):
    """What an agent wrote, or, for the word "marks", what was read off the drawing before."""
    text = values.get(key) or "{}"
    return marks.kept(context.scene, part, what) if text == marks.WORD else author._json(text, key, dict)


def _cut(context, values):
    head, where, seen = _start(context)
    obj = _have(context, values.get("name") or "")
    net = _read(obj, where)
    cuts = _told(context, values, "cuts", "cuts", "剪口")
    shut = author._json(values.get("zip") or "{}", "zip", dict)
    into = author._json(values.get("into") or "{}", "into", dict)
    long = author._json(values.get("long") or "{}", "long", dict)
    sharp = author._json(values.get("sharp") or "{}", "sharp", dict)
    if not (cuts or shut or into or long or sharp):
        raise ValueError('写 cuts、zip、into、long、sharp 里至少一样，例如 cuts={"刘海左|刘海中": 0.6}')
    said, before = [], []
    for key, value in shut.items():
        names = [n.strip() for n in key.split("|")]
        if len(names) != 2 or net.beside(net.at(names[0]))[1] != net.at(names[1]):
            raise ValueError('zip 写挨着的两束，按绕头的顺序：{"刘海左|刘海中": 0.2} 只留下面两成是开的')
        if not net.zip(net.at(names[0]), _row(net, net.at(names[0]), value, seen)):
            said.append(f"{key} 本来就连到这么低，没有动")
    for key, value in cuts.items():
        names = [n.strip() for n in key.split("|")]
        if len(names) == 1:  # both sides of one lock
            i = net.at(names[0])
            pairs = [net.beside(i)[0], i]
        else:
            i, j = (net.at(n) for n in names[:2])
            if net.beside(i)[1] == j:
                pairs = [i]
            elif net.beside(j)[1] == i:
                pairs = [j]
            else:
                raise ValueError(f"{names[0]}和{names[1]}不挨着，中间没有边可以剪")
        for i in pairs:
            row = _row(net, i, value, seen)
            if not net.cut(i, max(row, 1)):
                before.append(f"{net.names[i]}|{net.names[net.beside(i)[1]]}")
    if before:
        said.append(f"{'、'.join(before)} 本来就开到这么高，没有再剪")
    for name, spec in into.items():
        i = net.at(name)
        deep = isinstance(spec, list) and len(spec) == 2 and not isinstance(spec[1], str)  # else two names
        many, depth = spec if deep else (spec, 0.35)
        names = many if isinstance(many, list) else [f"{name}.{k + 1}" for k in range(int(many))]
        if len(names) < 2:
            raise ValueError(f"{name}要分成两股以上")
        taken = {*net.names, *net.open} - {name}
        if wrong := [n for k, n in enumerate(names) if n in taken or n in names[:k]]:
            raise ValueError(f"{'、'.join(wrong)}这个名字已经有了，每一股要有自己的名字")
        net.fork(i, names, max(_row(net, i, depth, seen), 1))
        for small in net.open.values():
            if small.get("from") == name:  # it grows on from the strand that lies where it begins
                parts = range(i, i + len(names))
                if "stations" in small:
                    small["from"] = _closest(net, parts, _free_line(seen, small).points[0])
                elif "points" in small:
                    a = np.array(small["points"][0])
                    root = style.guide_of(small, head).put(a[None, :2], a[2])[0]
                    small["from"] = _closest(net, parts, root)
                else:
                    small["from"] = _nearest(net, parts, small["seen"], seen)
        said.append(f"{name}分成 {'、'.join(names)}")
    for name, share in long.items():
        if not 0.2 <= float(share) <= 4:
            raise ValueError("long 写倍数，0.2 到 4")
        net.stretch(net.at(name), float(share))
    for name, share in sharp.items():
        net.at(name)
        net.sharp[name] = float(np.clip(float(share), 0, 1))
    net.tidy()
    said += _write(context, obj, net, head, where, seen)
    return _shown(context, values, "剪好了", obj, net, said, seen)


def _bend(context, values):
    head, where, seen = _start(context)
    if not seen:
        raise ValueError("还没有标定设定图，先用 groom.views")
    obj = _have(context, values.get("name") or "")
    net = _read(obj, where)
    told = _told(context, values, "lines", "lines", "线")
    if values.get("lines") == marks.WORD:  # the thin ones come later, out of openings
        have = {*net.names, *(n.rpartition(".")[0] for n in net.names)}
        told = {k: v for k, v in told.items() if k in have}
    if not told:
        raise ValueError('写成 {"刘海中": {"front": [[x, y, 宽], ...]}, ...}，从看得见的最上面到发尖')
    guide, tree = _form(net, net.build(), head)
    goal, said = {}, []
    twin = _twins(net, values.get("mirror") or "", told, head)
    for name, lines in told.items():
        parts = net.parts(name)
        twins = net.parts(twin[name]) if name in twin else []
        lines = views.told_lines({k: lines[k] for k in views_of(seen, lines)}, seen)
        points, wide, words = hood._stroke(guide, seen, lines, tree, False, 9, 0.0)
        said += [f"{name}：{w}" for w in words]
        t = np.linspace(0, len(points) - 1, 60)
        q = np.stack([np.interp(t, np.arange(len(points)), points[:, k]) for k in range(3)], 1)
        half = None
        if any(line.shape[1] > 2 for line in lines.values()) and "width" in wide:
            curve = np.asarray(wide.get("curve") or [1, 1], float)
            half = wide["width"] * np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(curve)), curve)
        middle = guide.put(q[:, :2], q[:, 2])
        flip = np.array([2 * head.middle[0], 0, 0]) + middle * [-1, 1, 1]
        for these, way in ((parts, middle), (twins, flip)):
            if len(these) == 1:
                goal[these[0]] = net.bent(these[0], way, half)
            elif these:
                shares = _shared(net, these, way, half)
                goal |= {i: net.bent(i, *one) for i, one in zip(these, shares, strict=True)}
    was = net.points.copy()
    net.bend(goal)
    net.edge_to_edge(goal, [set(q) for q in over.load(context.scene.mrelay_groom)])
    out = {n: far for n, far in _kept_out(net, head, was).items() if far > 0.05 * store.HEAD}
    if out:
        said.append(
            "线把头发带进头里了，已经挡在外面："
            + "、".join(f"{n} {100 * far / store.HEAD:.0f}%头高" for n, far in out.items())
            + "；多半是其中一张图的线画得太靠里"
        )
    said += _write(context, obj, net, head, where, seen)
    off = _apart(net, {k: v for k, v in told.items() if k in net.names}, seen)
    if off:
        said.append("离画的线平均差（头高的百分之几）：" + "、".join(f"{k} {v:.1f}" for k, v in off.items()))
    result = _shown(
        context,
        values,
        f"弯了 {len(told)} 束" + "".join(f"，{b} 照 {a} 镜像" for a, b in twin.items()),
        obj,
        net,
        said,
        seen,
    )
    result.outputs["off"] = off
    return result


def _twins(net, text, told, head):
    """{lock with a line: the lock on the other side of the head that goes the same way, mirrored}."""
    if not text or text == "false":
        return {}
    if text != "true":
        twin = author._json(text, "mirror", dict)
        for one, two in twin.items():
            if one not in told:
                raise ValueError(f"mirror 里的 {one} 没有线")
            net.parts(two)
        return twin

    def turn(parts):  # how far round the head from the middle of the face a lock hangs, over its upper half
        p = np.concatenate(
            [net.points[net.lines[i][:, 1 : net.lines[i].shape[1] // 2 + 1]].reshape(-1, 3) for i in parts]
        )
        x, y = (p - head.middle)[:, :2].mean(0)
        return float(np.degrees(np.arctan2(x, -y)))

    every, out = {n: turn([i]) for i, n in enumerate(net.names)}, {}
    for name in told:
        parts = net.parts(name)
        far = {
            n: abs((a + turn(parts) + 180) % 360 - 180)
            for i, (n, a) in enumerate(every.items())
            if i not in parts
        }
        near = min(far, key=far.get, default=None)
        if (
            near
            and far[near] < 25
            and not any(net.at(near) in net.parts(n) for n in told)
            and near not in out.values()
        ):
            out[name] = near
    return out


def _shared(net, parts, middle, half):
    """The line drawn for a whole lock, shared out among its strands side by side: [(line, half its width)]."""
    if half is None:  # as wide as it is now
        q = [net.points[net.lines[i]] for i in parts]
        half = np.full(len(middle), sum(np.linalg.norm(p[-1] - p[0], axis=1).max() for p in q) / 2)
    u, run = np.linspace(0, 1, len(middle)), unit(np.gradient(middle, axis=0))
    round_ = np.c_[
        -middle[:, 1] + store.MIDDLE[1], middle[:, 0] - store.MIDDLE[0], 0 * u
    ]  # the way the locks count
    side = unit(round_ - (round_ * run).sum(1)[:, None] * run)
    wide = np.where(
        u > np.argmax(half) / len(u), np.maximum(half, 0.6 * half.max()), half
    )  # the points stay apart
    many = len(parts)
    return [
        (middle + ((2 * j + 1) / many - 1) * wide[:, None] * side, wide / many * np.sqrt(1 - 0.98 * u**4))
        for j in range(many)
    ]


def _apart(net, told, seen):
    """How far the middle of every lock lies from its line, in hundredths of a head."""
    out = {}
    for name, lines in told.items():
        q = net.lines[net.at(name)]
        p = net.points[q]
        middle = (p[(len(q) - 1) // 2] + p[len(q) // 2]) / 2
        far = []
        for view, line in views.told_lines({k: lines[k] for k in views_of(seen, lines)}, seen).items():
            mine = views.even(seen[view].pixels(middle), 200)
            fine = views.even(line[:, :2], 40)
            near = np.linalg.norm(fine[:, None] - mine[None], axis=2).min(1)
            far.append(100 * near.mean() / (seen[view].scale * store.HEAD))
        out[name] = round(float(np.mean(far)), 2)
    return out


def _finish(context, values):
    asked = any(float(values.get(k, -1)) >= 0 for k in ("bends", "tips", "thick", "round", "even"))
    if not (asked or int(values.get("denser") or 0) > 0 or values.get("form")):
        raise ValueError("写 denser、even、bends、tips、thick、round、form 里至少一样，例如 denser=1")
    head, where, seen = _start(context)
    obj = _have(context, values.get("name") or "")
    net = _read(obj, where)
    if int(values.get("denser") or 0) > 0 and min(q.shape[0] - 1 for q in net.lines) >= volume.LEAST:
        volume.hold(context.scene, head, where, "再加密", values.get("anyway"))
    for _ in range(int(values.get("denser") or 0)):
        if 4 * sum((len(q) - 1) * (q.shape[1] - 1) for q in net.lines) > 20000:
            raise ValueError("再加密面数就太多了；腱鞘炎整头头发也就两三万个三角面")
        net.denser()
    bends, tips = float(values.get("bends", -1)), float(values.get("tips", -1))
    if bends >= 0 or tips >= 0:
        net.gather(min(max(bends, 0), 1), max(tips, 0))
    smooth = float(values.get("even", -1))
    if smooth < 0:
        smooth = 0.3 if int(values.get("denser") or 0) > 0 else 0.0
    evened = net.even(min(smooth, 1.0)) if smooth > 0 else None
    thicker = (thick := float(values.get("thick", -1))) > net.thick
    if thick >= 0:
        net.thick = thick
    if (swell := float(values.get("round", -1))) >= 0:
        net.round = swell
    if form := values.get("form"):
        told = (
            author._json(form, "form", dict)
            if form.lstrip().startswith("{")
            else dict.fromkeys(net.names, form)
        )
        for n, kind in told.items():
            if kind not in FORMS:
                raise ValueError(f"form 只有：{'、'.join(FORMS)}")
            net.form |= {net.names[i]: kind for i in net.parts(n)}
            if any(len(net.lines[i]) < 5 for i in net.parts(n)):
                raise ValueError(f"{n} 横着不到四格，分不出截面；加 denser=1 一起写")
    if thicker or (net.shoulder and values.get("denser")):
        _kept_out(net, head)  # the thickness goes inwards, so the outside has to make room for it
    moved = None
    if net.thick > 0 and values.get("apart", True):
        moved = apart.apart(
            net, _beside(context, obj, where), _skin(head), over=plan.order(plan.read(context.scene))
        )
    said = _write(context, obj, net, head, where, seen)
    if moved and moved[0]:
        said = [*said, f"发束互相穿过的地方 {moved[0]} → {moved[1]}，被盖住的往里收，最多 {moved[2]:.2f}"]
    if evened:
        said = [*said, f"面理顺了：起伏最大的那些地方从 {evened[0][1]:.0f} 度降到 {evened[1][1]:.0f} 度"]
    return _shown(context, values, "加密、加厚好了", obj, net, said, seen)


def _beside(context, obj, where):
    """All other hair one can see, as it stands now."""
    out = []
    for o in live.hair(context.scene):
        if o != obj and o.visible_get():
            x = store.read(o)
            out.append((where.into(o, x[0]), x[1], x[5]["face"], x[5]["name"]))
    return out


def _skin(head):
    return [t for t in (head.tree, head.body) if t is not None]


def _part_all(context, values):
    head, where, seen = _start(context)
    pieces = [o for o in live.hair(context.scene) if KEY in o and o.visible_get()]
    if not pieces:
        raise ValueError("没有分步做的头发；认来的旧头发用 groom.repair")
    first, last, far = {}, {}, 0.0
    for _ in range(int(values.get("passes") or 2)):
        for obj in pieces:
            net = _read(obj, where)
            was, now, moved = apart.apart(
                net,
                _beside(context, obj, where),
                _skin(head),
                gap=float(values.get("gap", 0.012)),
                over=plan.order(plan.read(context.scene)),
            )
            first.setdefault(obj.name, was)
            last[obj.name], far = now, max(far, moved)
            if moved > 1e-5:
                _write(context, obj, net, head, where, seen)
        if not any(last.values()):
            break
    rows = {n: {"before": first[n], "after": last[n]} for n in first}
    told = "；".join(f"{n} {v['before']} → {v['after']}" for n, v in rows.items())
    return Result(True, f"互相穿过的地方：{told}。最多挪 {far:.2f}", {"pieces": rows, "moved": round(far, 4)})


def _open(context, values):
    head, where, seen = _start(context)
    if not seen:
        raise ValueError("还没有标定设定图，先用 groom.views")
    obj = _have(context, values.get("name") or "")
    net = _read(obj, where)
    told = _told(context, values, "locks", "open", "细束")
    if told:
        volume.hold(context.scene, head, where, "做碎发", values.get("anyway"))
    for name in author._names(values.get("remove") or ""):
        if name not in net.open:
            raise ValueError(f"没有叫 {name} 的小束；现有：{'、'.join(net.open) or '没有'}")
        del net.open[name]
    for name, spec in told.items():
        if name in net.names:
            raise ValueError(f"{name}是大束的名字，小束换一个")
        if not isinstance(spec, dict):
            raise ValueError('写成 {"碎发1": {"from": "刘海中", "front": [[x, y, 宽], ...]}}')
        source = str(spec.get("from") or "")
        if "stations" in spec:
            if set(spec) - {"from", "views", "stations", "hair", "gap"}:
                raise ValueError("stations 和单图画线、编辫子分开写")
            line = _free_line(seen, spec)
            if source:
                source = _closest(net, net.parts(source), line.points[0])
            net.open[name] = {**spec, "from": source}
            continue
        lines = {k: v for k, v in spec.items() if k in views_of(seen, spec)}
        if source:
            source = _nearest(net, net.parts(source), lines, seen)
        net.open[name] = {"from": source, "seen": lines, "hair": spec.get("hair") or {}}
        if spec.get("weave"):
            net.open[name] |= {k: spec[k] for k in ("weave", "strands", "turns") if k in spec}
    if not told and not values.get("remove"):
        raise ValueError("写 locks（开哪几个口）或 remove（去掉哪几束）")
    if net.thick <= 0:
        net.thick = 0.06
    said = _write(context, obj, net, head, where, seen)
    return _shown(context, values, f"开了 {len(net.open)} 个口", obj, net, said, seen)


def _closest(net, parts, root):
    near = min(parts, key=lambda j: np.linalg.norm(net.points[net.lines[j]] - root, axis=2).min())
    return net.names[near]


def _nearest(net, parts, lines, seen):
    """Of the strands of a lock that was split, the one that lies where a small lock begins."""
    spots = {k: q[0, :2] for k, q in views.told_lines(lines, seen).items()}

    def far(i):
        q = net.points[net.lines[i]].mean(0)
        return sum(np.linalg.norm(seen[k].pixels(q) - spot, axis=1).min() for k, spot in spots.items())

    return net.names[min(parts, key=far)]


def views_of(seen, spec):
    named = [k for k in spec if k not in ("from", "hair", "weave", "strands", "turns")]
    if wrong := [k for k in named if k not in seen]:
        raise ValueError(f"没有 {'、'.join(wrong)} 这张图；有：{'、'.join(seen)}")
    if not named:
        raise ValueError('小束要在一张图上画线，例如 "front": [[x, y, 宽], ...]')
    return named


_ANYWAY = Param("anyway", "str", "头发还是大片时不让往下做；用户看过说可以，才写他的原话，交活时会报出来")
_NAME = Param("name", "str", "哪一张罩子（物体名）；空着就用场景里那一张")
_LOOK = Param("look", "bool", "做完出对照图", default=True)

REGISTRY.add(
    Operation(
        id="groom.cap",
        label="第一步：罩一个低面数罩子",
        description="照腱鞘炎的顺序从头做一张头发的第一步。绕头一圈分成几束、每束一个颜色，"
        "罩子的高和宽窄自动照设定图的外轮廓撑开。面数故意很低，先看大形；再调用一次就是重新罩",
        params=(
            Param(
                "locks",
                "str",
                'JSON，绕头一圈一束接一束：{"刘海中": [-17, 17, 0.6], ...}，依次是从几度、到几度、垂到几个头长。'
                "0 度正脸，90 度是正面图的右边，180 度正后；0.6 约到眉毛，1 到下巴。第四个数可写分几列。空着用一套九束的；"
                "先用 groom.read 读过标注，就直接写 marks",
            ),
            Param("columns", "int", "一圈共约几列", default=14),
            Param("rows", "int", "从头顶到最长处约几行；最短的那束至少有五行", default=6),
            Param("loose", "float", "离头多远（头高的单位约 2.5）", default=0.1),
            Param("fit", "bool", "照设定图的外轮廓撑开", default=True),
            _NAME,
            _LOOK,
        ),
        run=_cap,
    )
)
REGISTRY.add(
    Operation(
        id="groom.cut",
        label="第二步：从下往上剪开",
        description="沿两束之间的边从下往上剪开，剪开的地方收成尖；也能把一束分成几股、改长短、改尖还是平。"
        "剪好后用 groom.bend 照图把每束弯到位",
        params=(
            Param(
                "cuts",
                "str",
                'JSON：{"刘海左|刘海中": 0.6} 从发尖往上剪掉这束长度的六成；只写一束的名字就两边都剪；'
                '也可以写裂口顶端在图上的像素：{"刘海左|刘海中": {"front": [512, 300]}}；读过标注就写 marks',
            ),
            Param(
                "zip",
                "str",
                'JSON，剪过头了再合上：{"刘海左|刘海中": 0.2} 从上往下重新连起来，只留下面两成是开的',
            ),
            Param("into", "str", 'JSON：{"刘海中": 3} 分成三股；{"刘海中": [3, 0.4]} 并写明分叉多深'),
            Param("long", "str", 'JSON：{"刘海中.2": 0.8} 剪开的那段变成原来的几倍长'),
            Param("sharp", "str", 'JSON：{"后中左": 0} 0 齐平，1 收成尖（默认）'),
            _NAME,
            _LOOK,
        ),
        run=_cut,
    )
)
REGISTRY.add(
    Operation(
        id="groom.bend",
        label="第三步：照图把每束弯到位",
        description="在设定图上画出每束的中线，整束拖过去，连着的边和邻居一起走，网不会破。"
        "几束一起写比一束一束写好；刘海行数太少弯不动时，先用 groom.finish denser=1",
        params=(
            Param(
                "lines",
                "str",
                'JSON：{"刘海中": {"front": [[x, y, 宽], ...]}, ...}，从看得见的最上面到发尖，原图像素；'
                "宽可以不写，写了就照画的宽窄改。两张图都看得见的束两张都画，深浅才准。读过标注就写 marks",
            ),
            Param(
                "mirror",
                "str",
                'true：给了线的束，另一边对称的那束没给线就照镜像弯；也可以指定，JSON：{"侧右": "侧左"}',
            ),
            _NAME,
            _LOOK,
        ),
        run=_bend,
    )
)
REGISTRY.add(
    Operation(
        id="groom.finish",
        label="第四步：加密加厚",
        description="大形对了以后再做：每个面分成四个，再把面理顺（根、尖和分叉口不动，别处最多挪 0.02 头单位），给整张网加厚度，每束中间鼓起。可以随时改回去",
        params=(
            Param("denser", "int", "加密几次，一次面数变四倍", default=0),
            Param(
                "even",
                "float",
                "把面理顺多少，去掉鼓包和折角：0 不动，1 最顺；-1 是加密时用 0.3，不加密就不动",
                default=-1,
            ),
            Param(
                "bends",
                "float",
                "剪开的那一段，弯的地方圈排密多少：0 均匀，1 全按弯度；面数不变，-1 不动",
                default=-1,
            ),
            Param("tips", "float", "越靠发尖圈越密多少：0 均匀，1 尖上密一倍；-1 不动", default=-1),
            Param("thick", "float", "厚度，0 是一层皮，常用 0.05–0.1；-1 不改", default=-1),
            Param("round", "float", "每束中间鼓多少，0 平，1 鼓出一个厚度；-1 不改", default=-1),
            Param(
                "form", "str", '每束的截面：圆、脊（中间一条棱）、平；一个字管全部，或 JSON：{"刘海中": "脊"}'
            ),
            Param(
                "apart", "bool", "有厚度时把互相穿过的发束分开，被盖住的那段往里收；关掉就不动", default=True
            ),
            _ANYWAY,
            _NAME,
            _LOOK,
        ),
        run=_finish,
    )
)
REGISTRY.add(
    Operation(
        id="groom.apart",
        label="把整头发束分开",
        description="加厚、开口、压沟都做完以后跑一次：几件头发、每件里的各束，凡是互相穿过的，被盖住的那段往里收，看得见的面和轮廓不动，"
        "旁边的点跟着顺过去。谁在上面听 groom.plan 的 over，同一张片里交叉的两束也这样定；没写的按现在的样子。只动分步做的罩子头发",
        params=(
            Param("gap", "float", "两层之间留多少，头单位", default=0.012, min=0.001, max=0.2),
            Param("passes", "int", "几件之间来回让几次", default=2, min=1, max=5),
        ),
        run=_part_all,
    )
)
REGISTRY.add(
    Operation(
        id="groom.open",
        label="第五步：开口长出碎发",
        description="最后做的小碎发：在大束的面上抬起一条，从翻开的下沿接着往外长，和大束是同一张网，不是贴上去的",
        params=(
            Param(
                "locks",
                "str",
                'JSON：{"碎发1": {"from": "刘海中", "front": [[x, y, 宽], ...]}}，点从根到尖，原图像素；from 空着就近开口。'
                '离开头皮的弯发可改用 "views":["front","right"], "stations":[[正面列,侧面列,正面行,正面宽], ...]。'
                "配合 stations 写 gap 时，按第一张图的视线避开本物体已有的头发，离开根部后留出这段间距，单位同厚度。"
                '编辫子加 "weave"：三股、反三股、鱼骨、麻花，可再写 strands 几股、turns 绕几个来回。读过标注就写 marks',
            ),
            Param("remove", "str", "去掉哪几束小的，逗号隔开"),
            _ANYWAY,
            _NAME,
            _LOOK,
        ),
        run=_open,
    )
)
