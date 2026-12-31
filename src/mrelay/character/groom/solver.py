# SPDX-License-Identifier: GPL-3.0-only
"""Hair out of the skin, locks out of each other and faces out of their twist, the whole head at once.

It is the last step of the stack, like Push Away from Surface and Resolve Collisions in a groom plug-in: no simulation, no
hand work, the same answer every time.
  layers    one order from inside to outside. The group says so first; inside a group whole sheets are ordered, never single
            locks: two locks that hang together cannot lie one over and one under the same neighbour.
  contacts  along the way out of the head the outer lock has to be `gap` above the inner one, all hair `skin` above the body.
  twist     a four-sided face whose corners leave one plane by more than `flat` is pressed back.
  give way  all points move together, as little as possible, and every edge keeps its length and direction as well as it can.
Roots are nailed down. A lock may begin under another one and come out from under it over the first `ROOT` of its length.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from mathutils.bvhtree import BVHTree

from . import TIP
from .guide import tree_of
from .stencil import stencil
from .store import MIDDLE, lock_of, unit

LAYER = {"头皮": 0, "里层": 1, "后发": 2, "刘海": 2, "鬓发": 3, "脸侧": 4, "飘丝": 5}
ROOT = 0.35
REACH = 0.3


@dataclass(frozen=True)
class Settings:
    gap: float = 0.012
    skin: float = 0.012
    flat: float = 0.008
    rounds: int = 16
    patience: int = 14  # give up when so many rounds brought nothing better
    more: float = 0.007
    finish: int = 40  # more rounds that push harder where faces still cross
    steps: int = 40
    middle: tuple[float, float, float] = tuple(MIDDLE.tolist())  # of the head, for the way out
    layers: tuple[tuple[str, int], ...] = tuple(LAYER.items())
    # (this lock, lies over that one): read off the drawing, beats every guess; with two heights only between them
    over: tuple[tuple, ...] = ()


def way_out(points, middle):
    """Straight out of the head above, level below the ears."""
    d = np.asarray(points, float) - middle
    d[:, 2] = np.maximum(d[:, 2], 0)
    return unit(d)


def way_from(points, axis):
    """Out of the middle line of a tail, for the points of one lock. `axis`: points down that line. A tail is thin, so
    parts of a lock may reach over its middle: they still belong to the side the lock as a whole lies on."""
    axis = np.asarray(axis, float)
    a, step = axis[:-1], np.diff(axis, axis=0)
    t = ((points[:, None] - a) * step).sum(2) / ((step**2).sum(1) + 1e-12)
    near = a + np.clip(t, 0, 1)[:, :, None] * step
    d = points[:, None] - near
    i = (d**2).sum(2).argmin(1)
    d = d[np.arange(len(points)), i]
    many = np.bincount(i, minlength=len(a))
    have = np.nonzero(many)[0]
    side = np.stack([np.bincount(i, d[:, c], len(a))[have] / many[have] for c in range(3)], 1)
    side = np.stack([np.interp(i, have, side[:, c]) for c in range(3)], 1)
    return unit(d + side)


def along(x):
    """How far down its lock every cage point lies: 0 at the root, 1 at the tip. Scalp plates count as root all over."""
    points = np.asarray(x[0], float)
    meta = x[5]
    far = np.full(len(points), 9.0)
    for lines in meta["lines"]:
        if not lines:
            continue
        at = [(r, v) for r, v in enumerate(lines[len(lines) // 2]) if v >= 0]
        middle = points[[v for _, v in at]]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])
        # what comes out of an opening is as far from the root as the hair it comes out of
        begin = max(far[at[0][1]], 0) if at[0][0] and far[at[0][1]] <= 1 else 0
        down = np.full(len(lines[0]), 9.0)
        down[[r for r, _ in at]] = begin + (1 - begin) * s / max(s[-1], 1e-9)
        for line in lines:
            for v, t in zip(line, down, strict=False):
                if v >= 0:
                    far[v] = min(far[v], t)
    have = np.nonzero(far <= 1)[0]
    if len(have):  # the inner layer: as the outer point next to it
        for v in np.nonzero(far > 1)[0]:
            far[v] = far[have[((points[have] - points[v]) ** 2).sum(1).argmin()]]
    for i, lines in enumerate(meta["lines"]):
        if not lines:
            far[sorted({v for f, w in zip(x[1], meta["face"], strict=False) if w == i for v in f})] = 0
    return np.where(far > 1, 0, far)


def strips(x):
    """The four-sided faces between the lines of every lock: [(lock, column, corners)]."""
    out = []
    for i, lines in enumerate(x[5]["lines"]):
        for c in range(len(lines) - 1):
            for r in range(len(lines[0]) - 1):
                q = (lines[c][r], lines[c + 1][r], lines[c + 1][r + 1], lines[c][r + 1])
                if min(q) >= 0 and len(set(q)) == 4:
                    out.append((i, c, q))
    return out


def twist(points, quads):
    """How far the corners of each face leave its middle plane, the plane's normal, and the worst angle in degrees."""
    q = points[quads]
    normal = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    size = np.linalg.norm(normal, axis=1)
    normal = normal / (size[:, None] + 1e-12)
    off = ((q[:, 0] - q[:, 1] + q[:, 2] - q[:, 3]) * normal).sum(1) / 4
    angle = np.zeros(len(q))
    for a, b, c in ((0, 1, 2), (0, 2, 3), (1, 2, 3), (0, 1, 3)):
        m = np.cross(q[:, b] - q[:, a], q[:, c] - q[:, a])
        length = np.linalg.norm(m, axis=1)
        lean = np.degrees(np.arccos(np.clip(np.abs((m * normal).sum(1)) / (length + 1e-9), 0, 1)))
        angle = np.maximum(angle, np.where(length > 1e-7, lean, 0))
    return off, normal, np.where(size < 2e-3, 0, angle)


def _by(owner, count):
    """Where every number from 0 to `count` stands in `owner`."""
    return np.split(np.argsort(owner, kind="stable"), np.cumsum(np.bincount(owner, minlength=count))[:-1])


def _filled(x):
    """The hair without the locks somebody deleted all faces of: their names stay behind on the mesh."""
    meta, there = x[5], sorted(set(x[5]["face"]))
    if len(there) == len(meta["name"]):
        return x
    new = {w: i for i, w in enumerate(there)}
    less = {k: [meta[k][w] for w in there] for k in ("name", "split", "lines", "groups") if meta.get(k)}
    return (*x[:5], {**meta, **less, "face": [new[w] for w in meta["face"]]})


class Whole:
    """All hair meshes as one list of cage points, and one list of fine points after subdivision."""

    def __init__(self, meshes, layers=None):
        self.meshes = meshes = {k: _filled(x) for k, x in meshes.items() if len(x[1])}
        self.layers = LAYER if layers is None else dict(layers)
        self.first = {}
        self.names, self.group, self.parts, self.axis = [], [], [], []
        self.usual, self.spans = (
            set(),
            {},
        )  # pairs told for a span of heights, and how they lie everywhere else
        self.piece = []  # what was sewn on is still a sheet of its own when it comes to who lies over whom
        rows, cols, weights, edges, bend, across, quads = [], [], [], [], [], [], []
        n = m = 0
        for key, x in meshes.items():
            self.first[key] = n
            r, c, w, fine = stencil(x)
            rows.append(r + m)
            cols.append(c + n)
            weights.append(w)
            size = [len(f) for f in x[1]]
            mine = _by(np.repeat(x[5]["face"], size), len(x[5]["name"]))
            groups = x[5].get("groups") or [x[5]["group"]] * len(x[5]["name"])
            for i, name in enumerate(x[5]["name"]):
                faces = fine[mine[i]]
                ids, local = np.unique(faces, return_inverse=True)
                self.parts.append((ids + m, local.reshape(-1, 4)))
                self.names.append(name)
                self.group.append(groups[i])
                self.piece.append((key, (x[5].get("pieces") or {}).get(lock_of(name), 0)))
                self.axis.append(x[5].get("axis"))
            a = np.concatenate([np.asarray(f, int) for f in x[1]])
            b = np.concatenate([(*f[1:], f[0]) for f in x[1]])
            edges.append(np.unique(np.sort(np.stack([a, b], 1), 1), axis=0) + n)
            for lines in x[5]["lines"]:
                for line in lines:
                    line = [v + n for j, v in enumerate(line) if v >= 0 and (j == 0 or v != line[j - 1])]
                    bend += zip(line, line[1:], line[2:], strict=False)
                if lines:
                    across += [
                        (q[0] + n, q[-1] + n)
                        for q in zip(*lines, strict=False)
                        if min(q) >= 0 and q[0] != q[-1]
                    ]
            quads += [[v + n for v in q] for _, _, q in strips(x)]
            n += len(x[0])
            m += int(r.max()) + 1
        self.count, self.fine = n, m
        self.start = np.concatenate([np.asarray(x[0], float) for x in meshes.values()])
        self.rows, self.cols, self.weights = map(np.concatenate, (rows, cols, weights))
        self.quads = np.array(quads, int).reshape(-1, 4)
        self.bend = np.array(bend, int).reshape(-1, 3)
        ring = np.concatenate([np.asarray(x[5]["at"])[:, 2] for x in meshes.values()])
        edges = np.concatenate(edges)
        length = np.linalg.norm(self.start[edges[:, 0]] - self.start[edges[:, 1]], axis=1)
        # a ring keeps its shape, a tip even more so
        stiff = np.where(length < TIP, 30.0, np.where(ring[edges[:, 0]] == ring[edges[:, 1]], 10.0, 1.0))
        self.stiff = np.concatenate([stiff, np.full(len(across), 10.0)])
        self.edges = np.concatenate([edges, np.array(across, int).reshape(-1, 2)])
        self.down = np.concatenate([along(x) for x in meshes.values()])
        self.keep = np.where(self.down < 0.03, 20.0, 0.03)
        # how deep down its lock every fine face lies, lock by lock: the mean of the cage face it was cut from
        self.face_down = []
        for key, x in meshes.items():
            many = np.array([len(f) for f in x[1]])
            at = np.concatenate([np.asarray(f, int) for f in x[1]]) + self.first[key]
            depth = np.add.reduceat(self.down[at], np.cumsum(many) - many) / many
            depth, owner = np.repeat(depth, many), np.repeat(x[5]["face"], many)
            self.face_down += [depth[q] for q in _by(owner, len(x[5]["name"]))]
        self.fine_down = self.up(self.down[:, None])[: self.fine, 0]
        hangs = np.zeros((len(self.parts), n), bool)
        order = np.argsort(self.rows, kind="stable")
        begin = np.searchsorted(self.rows, np.arange(m + 1), sorter=order)
        for i, (ids, _) in enumerate(self.parts):
            many = begin[ids + 1] - begin[ids]
            at = np.repeat(begin[ids] - np.cumsum(many) + many, many) + np.arange(many.sum())
            hangs[i, self.cols[order[at]]] = True
        self.hangs = hangs

    def ranged(self, u, v):
        return (u, v) in self.spans or (v, u) in self.spans

    def holds(self, u, v, z, edge=0.02):
        """At which of these heights does `u` lie over `v`? Where the two change places neither does: they pass there."""
        z = np.asarray(z, float)
        if not self.ranged(u, v):
            return np.ones(z.shape, bool)

        def over(z):
            on = np.full(z.shape, (u, v) in self.usual)
            for pair, value in (((v, u), False), ((u, v), True)):
                for low, high in self.spans.get(pair, ()):
                    on[(z >= low) & (z <= high)] = value
            return on

        return over(z) & over(z - edge) & over(z + edge) if edge else over(z)

    def up(self, moves):
        """Cage moves -> the moves of all fine points, then the cage points again (the twist rows sit on these)."""
        fine = [
            np.bincount(self.rows, self.weights * moves[self.cols, c], self.fine)
            for c in range(moves.shape[1])
        ]
        return np.concatenate([np.stack(fine, 1), moves])

    def back(self, pull, weights=None):
        """The transpose of `up`."""
        w = self.weights if weights is None else weights
        out = [np.bincount(self.cols, w * pull[self.rows, c], self.count) for c in range(pull.shape[1])]
        return np.stack(out, 1) + pull[self.fine :]

    def cut(self, points):
        """Give every mesh its share of the cage points."""
        return {k: points[o : o + len(self.meshes[k][0])] for k, o in self.first.items()}


class Rims:
    """The edges of all locks that are a closed body are thin walls, an outer and an inner point a row. The solver sees no
    walls: both points move as one, and the wall stays square to the edge it runs along, so that it never folds over."""

    def __init__(self, whole, thin=0.08):
        found = {}
        for key, o in whole.first.items():
            x = whole.meshes[key]
            ring = np.asarray(x[5]["at"])[:, 2]
            seen = {v for lines in x[5]["lines"] for line in lines for v in line}
            beside: dict = {}
            for f in x[1]:
                for a, b in zip(f, (*f[1:], f[0]), strict=True):
                    if ring[a] == ring[b] and (a in seen) != (b in seen):
                        beside.setdefault(a if a in seen else b, set()).add(b if a in seen else a)
            for lines in x[5]["lines"]:
                for line in (lines[0], lines[-1]) if lines else ():
                    line = [v for v in line if v >= 0]
                    for r, v in enumerate(line):
                        if v not in x[4] and len(beside.get(v, ())) == 1:
                            near = line[max(r - 1, 0)], line[min(r + 1, len(line) - 1)]
                            found[v + o] = (next(iter(beside[v])) + o, near[0] + o, near[1] + o)
        inner = Counter(q[0] for q in found.values())
        rows = [(v, *q) for v, q in found.items() if inner[q[0]] == 1]
        rows = np.array(rows, int).reshape(-1, 4)
        self.wall = whole.start[rows[:, 1]] - whole.start[rows[:, 0]]
        self.size = np.linalg.norm(self.wall, axis=1, keepdims=True)
        near = self.size[:, 0] < thin
        self.rows, self.wall, self.size, self.start = (
            rows[near],
            self.wall[near],
            self.size[near],
            whole.start,
        )

    def hold(self, points):
        a, b, before, after = self.rows.T
        shift = (points[a] - self.start[a] + points[b] - self.start[b]) / 2
        middle = (self.start[a] + self.start[b]) / 2 + shift
        way = unit(points[after] - points[before])
        lean = (self.wall * way).sum(1, keepdims=True)
        flat = unit(self.wall - way * lean)
        lean = np.clip(lean, -0.3 * self.size, 0.3 * self.size)
        wall = flat * np.sqrt(self.size**2 - lean**2) + way * lean
        points[a], points[b] = middle - wall / 2, middle + wall / 2


class Part:
    """One lock as it is now: its fine points, a tree to shoot at, and the way out at every point."""

    def __init__(self, whole, i, fine, middle):
        self.ids, self.faces = whole.parts[i]
        self.points = fine[self.ids]
        self.tree = BVHTree.FromPolygons(self.points.tolist(), self.faces.tolist())
        self.low, self.high = self.points.min(0), self.points.max(0)
        self.group, axis = whole.group[i], whole.axis[i]
        self.out = way_out(self.points, middle)
        self.own = self.out if axis is None else way_from(self.points, axis)
        self.down = whole.fine_down[self.ids]

    def way(self, other):
        """The way out for this pair: the locks of one tail lie round the middle of the tail, all others round the head."""
        return self.own if self.group == other.group else self.out

    def beside(self, other, mine, faces):
        """Do they meet on the same side of the tail? Locks on opposite sides are near each other and never on top."""
        if self.own is self.out or self.group != other.group:
            return np.ones(len(mine), bool)
        return (self.own[mine] * other.own[other.faces[faces]].mean(1)).sum(1) > 0

    def near(self, other, room):
        return np.nonzero(((self.points > other.low - room) & (self.points < other.high + room)).all(1))[0]


def cast(tree, origins, ways, reach):
    """[index, face, distance] and hit points of all rays that hit."""
    hit, where = [], []
    shoot = tree.ray_cast
    for i, (p, w) in enumerate(zip(origins.tolist(), ways.tolist(), strict=False)):
        g = shoot(p, w, reach)
        if g[0] is not None:
            hit.append((i, g[2], g[3]))
            where.append(g[0][:])
    return np.array(hit).reshape(-1, 3), np.array(where).reshape(-1, 3)


def _in_skin(parts, trees):
    """Is any fine point under the skin? Only so deep as `contacts` looks: hair further in was put in the wrong place, and
    pushing every point to the skin nearest to it would tear it up. `check.inspect` tells of it."""
    for part in parts:
        for tree in trees:
            for p in part.points.tolist():
                c, normal, _, _ = tree.find_nearest(p, 0.4)
                if c is not None and sum((a - b) * n for a, b, n in zip(p, c, normal, strict=True)) < 0:
                    return True
    return False


def told(whole, over, guess=True):
    """{(outer, inner)} by number, from names: the name of a lock stands for all its points. Hair of several groups sewn
    into one net has no sheets left to order by, so there the groups themselves say who lies over whom."""
    at = {}
    for i, name in enumerate(whole.names):
        for key in {name, lock_of(name)}:
            at.setdefault(key, []).append(i)
    out, whole.spans, whole.usual = set(), {}, set()
    level = [whole.layers.get(g, 2) for g in whole.group]
    net = np.repeat(range(len(whole.meshes)), [len(x[5]["name"]) for x in whole.meshes.values()])
    for i, a in enumerate(level) if guess else ():
        out |= {(i, j) for j, b in enumerate(level) if net[i] == net[j] and a > b > 0}
    for a, b, *span in sorted(over, key=len):
        for i in at.get(a, ()):
            for j in at.get(b, ()):
                if span:
                    whole.spans.setdefault((i, j), []).append(span)
                    out |= set() if guess else {(i, j)}
                    continue
                out.discard((j, i))
                out.add((i, j))
                whole.usual.discard((j, i))
                whole.usual.add((i, j))
    return out


def order(whole, parts, settings):
    """[(outer, inner)] for all pairs that lie over each other."""
    n = len(parts)
    layers = dict(settings.layers)
    share = (whole.hangs.astype(np.float32) @ whole.hangs.T.astype(np.float32)) > 0
    share &= np.array([[p == q for q in whole.piece] for p in whole.piece]).reshape(n, n)
    lies = {}
    for a in range(n):
        for b in range(a):
            if ((parts[a].low > parts[b].high + 0.02) | (parts[b].low > parts[a].high + 0.02)).any():
                continue
            total = 0.0
            for u, v, sign in ((a, b, 1), (b, a, -1)):
                me, other = parts[u], parts[v]
                pick = me.near(other, 0.05)[::2]
                if share[a, b]:
                    common = np.isin(
                        me.ids[pick],
                        whole.rows[np.isin(whole.cols, np.nonzero(whole.hangs[a] & whole.hangs[b])[0])],
                    )
                    pick = pick[~common]
                if not len(pick):
                    continue
                span = me.high[2] - me.low[2] + 1e-6
                # the hanging part says more than the root
                heavy = 0.2 + (me.high[2] - me.points[pick, 2]) / span
                done = np.zeros(len(pick), bool)
                for way in (1, -1):
                    hit, _ = cast(other.tree, me.points[pick], me.way(other)[pick] * way, REACH)
                    hit = hit[me.beside(other, pick[hit[:, 0].astype(int)], hit[:, 1].astype(int))]
                    i = hit[:, 0].astype(int)
                    new = ~done[i]
                    total += (-way * sign * np.minimum(hit[:, 2], 0.1) * heavy[i])[new].sum()
                    done[i] = True
            lies[a, b] = total
    sheet = list(range(n))
    for a, b in lies:
        if share[a, b]:
            x, y = sheet[a], sheet[b]
            sheet = [x if q == y else q for q in sheet]
    score: dict = {}
    for (a, b), v in lies.items():
        if sheet[a] != sheet[b]:
            score[sheet[a], sheet[b]] = score.get((sheet[a], sheet[b]), 0) + v
            score[sheet[b], sheet[a]] = score.get((sheet[b], sheet[a]), 0) - v
    for a, b in whole.told:
        if sheet[a] != sheet[b] and ((a, b) in lies or (b, a) in lies):
            score[sheet[a], sheet[b]] = score.get((sheet[a], sheet[b]), 0) + 1
            score[sheet[b], sheet[a]] = score.get((sheet[b], sheet[a]), 0) - 1
    bare = {sheet[i] for i in range(n) if whole.plate[i]}
    level = {q: (layers.get(whole.group[q], 2), q not in bare) for q in set(sheet)}
    rank: dict = {}
    for low in sorted(set(level.values())):
        rest = sorted(q for q in level if level[q] == low)
        at = {q: i for i, q in enumerate(rest)}
        above = np.zeros((len(rest), len(rest)))
        for (q, r), v in score.items():
            if q in at and r in at:
                above[at[q], at[r]] = max(v, 0)
        most = above.sum(1)
        for _ in rest:  # from the inside: next is the sheet that lies over the fewest of those left
            i = int(most.argmin())
            rank[rest[i]] = len(rank)
            touched = above[:, i] > 0
            above[:, i] = 0
            most[touched] = np.where(np.isinf(most[touched]), np.inf, above[touched].sum(1))
            most[i] = np.inf
    out = []
    for (a, b), v in lies.items():
        over = rank[sheet[a]] > rank[sheet[b]] if sheet[a] != sheet[b] else v > 0
        if (a, b) in whole.told or (b, a) in whole.told:
            over = (a, b) in whole.told
        out.append((a, b) if over else (b, a))
        if (a, b) in whole.spans or (b, a) in whole.spans:  # the other way round at some heights
            whole.usual.add(out[-1])
            out.append(out[-1][::-1])
    return out, share


class Rows:
    """What has to give way: point `at` against a mix of up to four points, along `way`, by `need`."""

    def __init__(self):
        self.blocks = []

    def add(self, at, against, mix, way, need, kind):
        if len(at):
            self.blocks.append((at, against, mix, way, need, np.full(len(at), kind)))

    def live(self):
        if not self.blocks:
            return None
        at, against, mix, way, need, kind = (np.concatenate(b) for b in zip(*self.blocks, strict=False))
        on = need > 0
        return at[on], against[on], mix[on], way[on], need[on], kind[on]


CONTACT, SKIN, TWIST = 0, 1, 2


def apart_by_layer(whole, u, v):
    if (u, v) in whole.told or whole.ranged(u, v):
        return True
    x, y = (whole.layers.get(whole.group[q], 2) for q in (u, v))
    return x != y and min(x, y) > 0


def contacts(whole, parts, pairs, share, close, under, boost, tight, bodies, settings, through=()):
    """`through`: pairs whose faces really cross. Locks of one sheet lie side by side, so only those among them are parted:
    the ray from one to the other would take the thickness of the sheet for a depth and crumple a form that is fine."""
    rows = Rows()
    for u, v in pairs:
        if (u, v) not in close:
            continue
        same = share[u, v]
        said = (u, v) in whole.told or whole.ranged(u, v)
        if same and not said and (u, v) not in through and (v, u) not in through:
            continue
        fork = whole.now[whole.hangs[u] & whole.hangs[v]] if same else None
        worst = -1.0
        for me, other, side in ((u, v, 1), (v, u, -1)):
            a, b = parts[me], parts[other]
            i = a.near(b, 0.06)
            if not len(i):
                continue
            gap = np.full(len(i), settings.gap)
            if same:  # grown out of one piece, side by side: touching is right, crossing is not
                # as far down as they are one surface there is nothing to part: the ray would only find its thickness
                low = a.down[[int(((a.points - f) ** 2).sum(1).argmin()) for f in fork]].max(initial=0)
                i = i[a.down[i] > low + 0.01]
                if not len(i):
                    continue
                gap = gap[: len(i)]
                gap = np.minimum(
                    0.004, 0.1 * np.sqrt(((a.points[i][:, None] - fork[None]) ** 2).sum(2).min(1))
                )
                i, gap = i[gap >= 0.0005], gap[gap >= 0.0005]
                if not len(i):
                    continue
            gap = gap + boost[a.ids[i]]
            out = a.way(b)[i] * side
            hit, where = cast(b.tree, a.points[i] + out * REACH, -out, REACH + float(gap.max()))
            j = hit[:, 0].astype(int)
            hidden = np.zeros(len(j), bool)
            if side == 1 and not same:  # a root that began under the other lock stays under it
                known = under.setdefault((u, v), np.full(len(a.points), -1, np.int8))
                root = a.down[i] < 0.04
                lies = np.zeros(len(i), np.int8)
                lies[j[hit[:, 2] < REACH]] = 1
                new = root & (known[i] < 0)
                known[i[new]] = lies[new]
                hidden = root[j] & (known[i[j]] == 1)
            fine = (hit[:, 2] <= REACH + gap[j]) & a.beside(b, i[j], hit[:, 1].astype(int))
            fine &= whole.holds(u, v, a.points[i[j], 2])
            hit, where, j, hidden = hit[fine], where[fine], j[fine], hidden[fine]
            if not len(j):
                continue
            corner = b.faces[hit[:, 1].astype(int)]
            mix = 1 / (np.linalg.norm(b.points[corner] - where[:, None], axis=2) + 0.005)
            mix /= mix.sum(1, keepdims=True)
            depth = np.minimum(a.down[i[j]], b.down[corner].mean(1))
            if apart_by_layer(whole, u, v):  # only the root of the outer one may lie under the other
                depth = a.down[i[j]] if side == 1 else b.down[corner].mean(1)
            deep = np.clip(1 - depth / ROOT, 0, None)
            need = np.where(hidden, 0.008 - REACH + hit[:, 2], REACH - hit[:, 2] + gap[j] - 0.25 * deep)
            if (
                same
            ):  # still out of the same piece: it rises from the fork on, and nothing lifts the piece itself
                near = np.sqrt(((a.points[i[j]][:, None] - fork[None]) ** 2).sum(2).min(1))
                need = np.minimum(need, 0.5 * near)
            rows.add(
                a.ids[i[j]], b.ids[corner], mix, np.where(hidden[:, None], -out[j], out[j]), need, CONTACT
            )
            worst = max(worst, float(need.max()))
        if worst < -0.04:
            close.discard((u, v))  # far from each other: look again some rounds later
    for a in parts:
        for tree in bodies:
            i, way, need = [], [], []
            room = (settings.skin + tight[a.ids]).tolist()
            for j, p in enumerate(a.points.tolist()):
                c, normal, _, far = tree.find_nearest(p, 0.4)
                if c is None or (
                    far > room[j]
                    and (p[0] - c[0]) * normal[0] + (p[1] - c[1]) * normal[1] + (p[2] - c[2]) * normal[2] > 0
                ):
                    continue
                s = (p[0] - c[0]) * normal[0] + (p[1] - c[1]) * normal[1] + (p[2] - c[2]) * normal[2]
                if s < room[j]:
                    i.append(j)
                    way.append(normal[:])
                    need.append(room[j] - s)
            if i:
                rows.add(
                    a.ids[i],
                    np.zeros((len(i), 4), int),
                    np.zeros((len(i), 4)),
                    np.array(way),
                    np.array(need),
                    SKIN,
                )
    return rows


def apart(whole, parts, pairs, crossed, fine, rows, more):
    """Faces that cross edge against edge: no point of the one looks at the other, so the faces themselves are told to part."""
    order_of = set(pairs)
    for i, j, mine, theirs in crossed:
        if whole.ranged(i, j):
            first = whole.holds(i, j, fine[mine][..., 2].mean(1), edge=0)
            for (upper, under, a, b), on in zip(
                ((i, j, mine, theirs), (j, i, theirs, mine)), (first, ~first), strict=True
            ):
                if on.any():
                    _part(parts, whole, fine, rows, upper, under, a[on], b[on], more)
            continue
        upper, under, a, b = (i, j, mine, theirs) if (i, j) in order_of else (j, i, theirs, mine)
        _part(parts, whole, fine, rows, upper, under, a, b, more)


def _part(parts, whole, fine, rows, upper, under, a, b, more):
    from .check import _through

    way = np.zeros((whole.fine, 3))
    way[parts[upper].ids] = parts[upper].way(parts[under])
    way = way[a].mean(1)
    way /= np.linalg.norm(way, axis=1, keepdims=True) + 1e-12
    need = _through(fine[a], fine[b]) + more
    rows.add(
        a.ravel(),
        np.repeat(b, 4, 0),
        np.full((4 * len(b), 4), 0.25),
        np.repeat(way, 4, 0),
        np.repeat(need, 4),
        CONTACT,
    )


def press(whole, points, watch, rows, settings):
    """Twisted faces: the corners go back towards their middle plane. `watch` keeps a face in once it was found."""
    off, normal, angle = twist(points, whole.quads)
    watch |= (np.abs(off) > settings.flat) & (angle > 15)
    i = np.nonzero(watch & (np.abs(off) > settings.flat))[0]
    if len(i):
        q = whole.quads[i] + whole.fine
        side = -np.sign(off[i])[:, None]
        # off = (a - b + c - d) / 4: written as a against the mix b - c + d
        mix = np.tile([1.0, -1.0, 1.0, 0.0], (len(i), 1))
        rows.add(
            q[:, 0], q[:, [1, 2, 3, 3]], mix, normal[i] * side, 4 * (np.abs(off[i]) - settings.flat), TWIST
        )


def _give_way(whole, live, smooth, base, back, steps, push=30.0):
    """One linear solve: the move that clears the rows and bends the hair as little as it can."""
    at, against, mix, way, need, _ = live
    total = whole.fine + whole.count
    # only the points that touch something matter here: what lies between them and the cage, once for all steps
    used = np.zeros(total, bool)
    used[at] = used[against.ravel()] = True
    own = np.nonzero(used)[0]
    place = np.cumsum(used) - 1
    mine = used[whole.rows]
    caged = own[own >= whole.fine]
    rows = np.r_[place[whole.rows[mine]], place[caged]]
    cols = np.r_[whole.cols[mine], caged - whole.fine]
    share = np.r_[whole.weights[mine], np.ones(len(caged))]
    here, there, few = place[at], place[against], len(own)

    def reach(moves):
        q = np.stack([np.bincount(rows, share * moves[cols, c], few) for c in range(3)], 1)
        return ((q[here] - (q[there] * mix[:, :, None]).sum(1)) * way).sum(1)

    def pull(r):
        f = r[:, None] * way
        out = np.empty((whole.count, 3))
        for c in range(3):
            on = np.bincount(here, f[:, c], few) - np.bincount(
                there.ravel(), (f[:, c, None] * mix).ravel(), few
            )
            out[:, c] = np.bincount(cols, share * on[rows], whole.count)
        return out

    # points, not rows, get the weight: many corners of one face pushing the same way count once
    size = np.bincount(at, minlength=total) + np.bincount(against.ravel(), np.abs(mix).ravel(), total)
    load = whole.up(whole.back(size[:, None]))[:, 0]
    heavy = push / np.maximum(1, (load[at] + (load[against] * np.abs(mix)).sum(1)) / 2)
    square = np.bincount(at, heavy, total) + np.bincount(
        against.ravel(), (heavy[:, None] * mix**2).ravel(), total
    )
    diag = (base + whole.back(square[:, None], whole.weights**2)[:, 0] / 3)[:, None]
    x = np.zeros((whole.count, 3))
    r = pull(heavy * np.minimum(need, 0.06)) - back
    z = r / diag
    p = z.copy()
    rz = (r * z).sum()
    for _ in range(steps):
        q = smooth(p) + pull(heavy * reach(p))
        a = rz / ((p * q).sum() + 1e-20)
        x += a * p
        r -= a * q
        z = r / diag
        new = (r * z).sum()
        p = z + new / (rz + 1e-20) * p
        rz = new
        if new < 1e-10:
            break
    return x


def pierced(whole, fine, trees):
    """Fine faces a body goes through although every point of theirs is outside: its curve comes out in their middle."""
    out = []
    for i, (ids, faces) in enumerate(whole.parts):
        if whole.plate[i]:
            continue
        tree = BVHTree.FromPolygons(fine[ids].tolist(), faces.tolist())
        hit = {a for body in trees for a, _ in tree.overlap(body)}
        if hit:
            out.append(ids[faces[sorted(hit)]])
    return out


def _tip_rings(whole):
    """A tip stays the ring it was and is only moved: which points go together."""
    out = []
    for key, o in whole.first.items():
        begin = np.asarray(whole.meshes[key][0], float)
        todo = set(whole.meshes[key][4])
        while todo:
            v = todo.pop()
            ring = [v] + [q for q in todo if np.linalg.norm(begin[q] - begin[v]) < TIP]
            todo -= set(ring)
            out.append(np.array(ring) + o)
    return out


def solve(meshes, bodies, settings=None, say=None, only_twist=False):
    """meshes: {name: (V, F, .., meta)}; bodies: [(V, F)] the hair must stay out of. Gives {name: V} and a report."""
    from .check import ANGLE, WARP, crossings

    s = settings or Settings()
    say = say or (lambda text: None)
    empty = {k: np.array(x[0], float) for k, x in meshes.items() if not len(x[1])}
    if len(empty) == len(meshes):
        return empty, {"moved": 0, "median": 0.0, "most": 0.0, "left": 0, "crossed": 0}
    whole = Whole(meshes, s.layers)
    whole.told = told(whole, s.over)
    whole.plate = [not lines for x in whole.meshes.values() for lines in x[5]["lines"]]
    points = whole.start.copy()
    trees = [tree_of(*body) for body in bodies]
    pairs, share, under, close = None, None, {}, set()
    watch = np.zeros(len(whole.quads), bool)
    e, b = whole.edges, whole.bend
    n = whole.count
    bend_by = 1.5
    left = 0
    boost, tight = np.zeros(whole.fine), np.zeros(whole.fine)
    crossed, through = [], set()
    best = None
    tips, walls = _tip_rings(whole), Rims(whole)

    def smooth(moves):
        r = whole.keep[:, None] * moves
        d = (moves[e[:, 0]] - moves[e[:, 1]]) * whole.stiff[:, None]
        q = (moves[b[:, 0]] - 2 * moves[b[:, 1]] + moves[b[:, 2]]) * bend_by
        for c in range(3):
            r[:, c] += np.bincount(e[:, 0], d[:, c], n) - np.bincount(e[:, 1], d[:, c], n)
            r[:, c] += np.bincount(b[:, 0], q[:, c], n) - 2 * np.bincount(b[:, 1], q[:, c], n)
            r[:, c] += np.bincount(b[:, 2], q[:, c], n)
        return r

    base = whole.keep + np.bincount(e.ravel(), np.repeat(whole.stiff, 2), n)
    for c, f in ((0, 1), (1, 4), (2, 1)):
        base = base + np.bincount(b[:, c], minlength=n) * bend_by * f
    rounds = s.rounds  # from here on every round is looked at face by face
    for turn in range(s.rounds if only_twist else s.rounds + s.finish):
        whole.now = points
        rows = Rows()
        if not only_twist:
            fine = whole.up(points)[: whole.fine]
            parts = [Part(whole, i, fine, s.middle) for i in range(len(whole.parts))]
            if pairs is None:
                pairs, share = order(whole, parts, s)
                say(f"{len(parts)} 束，{len(pairs)} 对叠在一起")
            if turn == 0 or turn >= rounds:
                # the rows only see points against faces; what still crosses edge against edge gets more room
                crossed = crossings(whole, fine, ROOT - 0.02)  # how far down is measured anew afterwards
                off, _, angle = twist(points, whole.quads)
                poked = pierced(whole, fine, trees)
                bad = (
                    sum(len(c[2]) for c in crossed) + sum(map(len, poked)),
                    int(((np.abs(off) > WARP) & (angle > ANGLE)).sum()),
                )
                # hair that is clean already is left as it is, as long as it is out of the skin too
                if (best is None and turn) or (best is not None and bad < best[0]):
                    best = bad, points, turn
                if bad == (0, 0) and (turn or not _in_skin(parts, trees)):
                    best = bad, points, turn
                    break
                if best is not None and turn - best[2] > s.patience:
                    break
                if turn:
                    for _, _, mine, theirs in crossed:
                        boost[np.unique(np.concatenate([mine.ravel(), theirs.ravel()]))] += s.more
                    for faces in poked:
                        tight[np.unique(faces)] += s.more
                    close |= {p for p in pairs if {p, p[::-1]} & {(i, j) for i, j, *_ in crossed}}
            if turn % 6 == 0:
                close = set(pairs)
            through |= {(i, j) for i, j, *_ in crossed}
            rows = contacts(whole, parts, pairs, share, close, under, boost, tight, trees, s, through)
            if turn >= rounds:
                apart(whole, parts, pairs, crossed, fine, rows, 0.004)
                say(f"第 {turn} 轮：还交叉 {bad[0]} 对，拧面 {bad[1]}")
        press(whole, points, watch, rows, s)
        live = rows.live()
        left = 0 if live is None else len(live[0])
        if not left:
            if only_twist or turn >= rounds:
                break
            rounds = (
                turn + 1
            )  # no point is wrong any more, but the faces between them have not been looked at
            continue
        need, kind = live[4:]
        deep = [need[kind == k].max(initial=0) for k in (CONTACT, SKIN, TWIST)]
        if turn % 5 == 0:
            say(
                f"第 {turn} 轮：{left} 处要让，头发 {deep[0]:.3f}，身体 {deep[1]:.3f}，拧面 {deep[2] / 4:.3f}"
            )
        if turn < rounds and max(deep[0], deep[1]) < s.gap * 0.3 and deep[2] / 4 < 0.001:
            if only_twist:
                break
            rounds = turn + 1
            continue
        # every round also lets the lock spring part of the way back
        spring = 0.35 * max(0.0, 1 - turn / max(1, s.rounds - 4))
        points = points + _give_way(whole, live, smooth, base, spring * smooth(points - whole.start), s.steps)
        walls.hold(points)
        for ring in tips:
            points[ring] = whole.start[ring] + (points[ring] - whole.start[ring]).mean(0)
    if best is not None:
        points = best[1]
    far = np.linalg.norm(points - whole.start, axis=1)
    report = {
        "moved": int((far > 0.001).sum()),
        "median": float(np.median(far)),
        "most": float(far.max()),
        "left": left,
        "crossed": best[0][0] if best else 0,
    }
    say(f"共挪了 {report['moved']} 个点，中位 {report['median']:.3f}，最多 {report['most']:.3f}")
    return empty | whole.cut(points), report
