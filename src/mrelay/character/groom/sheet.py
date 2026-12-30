# SPDX-License-Identifier: GPL-3.0-only
"""Locks that are one sheet above and part below: the way kensyouen_Y models hair, from strokes on a guide.

A sheet is bent over the head, cut open from below, its teeth drawn out to points, and thickened last. So
  - neighbours share their edge from the root to the cut; how wide a lock is there follows from where its neighbours are;
  - below the cut the edges run into the middle line in one go, no edge ever turns back on itself;
  - an end may fork again into a few points of unequal width and length, and curl into a hook;
  - above the cut the outside is one smooth dome, the grooves between the locks only deepen towards the cut;
  - it is a closed body: outside, inside, and a wall wherever it has been cut.
Every point of an end is a lock of its own for the tools that follow (solver, operators, checks): `name·尖2`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .guide import catmull, unit
from .store import MARK
from .store import ease as _smooth
from .store import lock_of as lock_of
from .strand import SMALL, _frames, _places, stroke, width_at

EDGE = 0.16  # how thick the rim of a lock is, measured by its middle
APART = 100  # degrees between two locks that can not be neighbours any more
START = 0.05  # locks that all begin in one place leave a hole this wide there, under the skin
SPOKES = 3  # rows round the whorl that run out like spokes
ABOVE, GAP = (
    0.5,
    0.02,
)  # how far over a lock hair that lies under it is looked for, and the room between the two


def wanted(hair):
    return hair["join"] > 0 or round(hair["tips"]) > 1 or hair["hook"] or hair["hook_side"]


@dataclass
class Side:
    """One edge of a lock: along `across` and `out` of its middle line, down to row `row`, and who shares it."""

    row: int
    wide: np.ndarray
    drop: np.ndarray
    seam: tuple | None = None


class Line:
    """The middle line of one stroke with its frame, by length."""

    def __init__(self, guide, name, points, hair, under=None):
        self.name, self.hair = name, hair
        line, place, far = stroke(guide, points, hair)
        line, place, far = _aside(guide, line, place, far, hair)
        if under is not None:
            line, place, far = _over(guide, line, place, far, hair, under)
        s = np.linspace(0, far[-1], 241)
        at = np.stack([np.interp(s, far, line[:, k]) for k in range(3)], 1)
        place = np.stack([np.interp(s, far, place[:, k]) for k in range(3)], 1)
        out = guide.out(at[:, :2])
        place, out = _hooked(place, out, s / s[-1], hair)
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(place, axis=0), axis=1))]
        self.long = float(self.s[-1])
        self.lift = at[:, 2]
        self.place = place
        _, self.n, left = _frames(place, out)
        self.across = -left  # the way the angle round the head grows
        half = at[len(at) // 2]
        self.angle = float(np.degrees(np.arctan2(half[0], -half[1])))
        self.width = hair["width"] * hair["width_ratio"]

    def _at(self, table, s):
        if table.ndim == 1:
            return np.interp(s, self.s, table)
        return np.stack([np.interp(s, self.s, table[:, k]) for k in range(3)], -1)

    def middle(self, s):
        return self._at(self.place, s)

    def frame(self, s):
        return unit(self._at(self.across, s)), unit(self._at(self.n, s))

    def own(self, s):
        """Half the width the stroke itself asks for."""
        return 0.5 * self.width * width_at(self.hair, s, self.long)


def _hooked(place, out, t, hair):
    """The last part of the line turns by `hook` degrees away from the head, minus: towards it."""
    if not hair["hook"]:
        return place, out
    begin = 1 - hair["hook_long"]
    v = np.clip((t - begin) / max(1 - begin, 1e-6), 0, 1)
    turn = np.radians(hair["hook"] * v * v * (1.5 - 0.5 * v))[:, None]
    way = unit(np.gradient(place, axis=0))
    up = unit(out - way * (out * way).sum(1)[:, None])
    side = np.cross(way, up)

    def turned(x):
        lean = side * (side * x).sum(1)[:, None]
        return x * np.cos(turn) + np.cross(side, x) * np.sin(turn) + lean * (1 - np.cos(turn))

    step = np.diff(place, axis=0)
    step = turned(np.vstack([step, step[-1:]]))[:-1]
    return np.vstack([place[:1], place[:1] + np.cumsum(step, axis=0)]), turned(up)


def _aside(guide, line, place, far, hair):
    """The last part of the line turns by `hook_side` degrees to one side and stays on the net."""
    if not hair["hook_side"]:
        return line, place, far
    begin, many = 1 - hair["hook_long"], 24
    at = np.linspace(begin, 1, many + 1) * far[-1]
    old = np.stack([np.interp(at, far, place[:, k]) for k in range(3)], 1)
    lift = np.interp(at, far, line[:, 2])
    turn = np.radians(hair["hook_side"]) * ((np.arange(many) + 0.5) / many) ** 1.5
    p, out, new = old[0], [], []
    for k in range(many):
        q, over, up = guide.locate(p[None])
        out.append(np.r_[q[0], lift[k]])
        new.append(p)
        step = old[k + 1] - old[k]
        p = p + step * np.cos(turn[k]) + np.cross(up[0], step) * np.sin(turn[k])
        _, over, up = guide.locate(p[None])
        p = p + up[0] * (lift[k + 1] - over[0])
    out.append(np.r_[guide.locate(p[None])[0][0], lift[-1]])
    keep = far < at[0]
    line = np.vstack([line[keep], catmull(np.array(out), np.linspace(0, 1, 8 * many + 1))])
    place = np.vstack([place[keep], catmull(np.array([*new, p]), np.linspace(0, 1, 8 * many + 1))])
    return line, place, np.r_[0, np.cumsum(np.linalg.norm(np.diff(place, axis=0), axis=1))]


def _over(guide, line, place, far, hair, under):
    """Hair that is already there lies under this lock: it is laid over it from the start, softly, and not pushed out later."""
    at = np.linspace(0, far[-1], 25)
    q = np.stack([np.interp(at, far, line[:, k]) for k in range(3)], 1)
    p = guide.put(q[:, :2], q[:, 2])
    out = guide.out(q[:, :2])
    side = unit(np.cross(np.gradient(p, axis=0), out))
    wide = 0.5 * hair["width"] * hair["width_ratio"] * width_at(hair, at, far[-1])
    inside = _full(hair) * (1 - hair["ridge"])
    need = np.zeros(len(at))
    for x in (-0.8, -0.4, 0, 0.4, 0.8):
        for i, (o, w) in enumerate(zip(p + side * (x * wide)[:, None], out, strict=True)):
            hit = under.ray_cast((o + w * ABOVE).tolist(), (-w).tolist(), ABOVE + inside + GAP)
            if hit[0] is not None:
                need[i] = max(need[i], ABOVE - hit[3] + GAP + inside * (1 - x * x))
    need = np.pad(need, 3, mode="edge")
    need = np.stack([need[k : len(need) - 6 + k] for k in range(1, 6)]).max(0)
    need = np.convolve(np.pad(need, 3, mode="edge"), np.array([1, 3, 5, 6, 5, 3, 1]) / 24, "valid")
    rise = np.interp(far, at, need) * _smooth(far / (0.25 * far[-1]))
    line = np.c_[line[:, :2], line[:, 2] + rise]
    place = guide.put(line[:, :2], line[:, 2])
    return line, place, np.r_[0, np.cumsum(np.linalg.norm(np.diff(place, axis=0), axis=1))]


def _shares(hair):
    """Where the points of an end meet, -1..1 across the lock, and how long each is. The first is the biggest and longest."""
    n = round(hair["tips"])
    rank = np.arange(n)
    size = (1 - 0.62 * hair["tip_uneven"]) ** rank
    long = 1 - hair["stagger"] * rank / max(n - 1, 1)
    # the big one in the middle of three, else on the side the end sweeps to; `tip_side` says it for an end that does not
    order = np.argsort([(-1) ** k * (k + 1) // 2 for k in range(n)]) if n > 2 else rank
    if (hair["sweep"] or hair["tip_side"]) < 0:
        order = order[::-1]
    size, long = size[order], long[order]
    return np.r_[-1, 2 * np.cumsum(size / size.sum()) - 1], long


def _neighbours(lines, step):
    """[(left lock, right lock, rows they share)], the locks taken round the head, and that order."""
    order = sorted(range(len(lines)), key=lambda i: lines[i].angle)
    if len(order) < 2:
        return [], order
    gap = [
        (lines[order[(k + 1) % len(order)]].angle - lines[order[k]].angle) % 360 for k in range(len(order))
    ]
    first = (int(np.argmax(gap)) + 1) % len(order)  # begin behind the widest gap
    order, gap = order[first:] + order[:first], gap[first:] + gap[:first]
    out = []
    for k, space in enumerate(gap):
        a, b = order[k], order[(k + 1) % len(order)]
        x, y = lines[a], lines[b]
        share = min(x.hair["join"], y.hair["join"])
        if not share or space > APART or (k == len(gap) - 1 and len(order) < 3):
            continue
        short = min(x.long, y.long)
        if x.hair["open"] and y.hair["open"]:
            share = min(share, _opens(x, y, short) / short)
        row = int(np.clip(round((share * short - START) / step), 1, max(1, (0.85 * short - START) // step)))
        s = START + row * step
        if np.linalg.norm(x.middle(s) - y.middle(s)) >= 3 * (x.own(s) + y.own(s)):
            continue  # drawn too far apart to be one piece
        out.append((a, b, row))
    return out, order


def _opens(x, y, short):
    """How far down two locks still touch when each is as wide as it was drawn: there the sheet is cut open."""
    s = np.linspace(0.15, 0.95, 60) * short
    way, n = y.middle(s) - x.middle(s), unit(x.frame(s)[1] + y.frame(s)[1])
    way = way - n * (way * n).sum(1)[:, None]  # one a little before the other is no gap
    apart = np.linalg.norm(way, axis=1) > 1.2 * (x.own(s) + y.own(s))
    # apart from there on for good: near the root the width of a drawn line says little
    last = np.nonzero(~apart)[0]
    return s[last[-1]] if len(last) else s[0]


def _seam(guide, x, y, row, step):
    """The edge two neighbours share: between their middle lines, as far from the one as it is wide, laid on the net."""
    s = START + step * np.arange(row + 1)
    a, b = x.middle(s), y.middle(s)
    share = x.width / (x.width + y.width)
    if x.hair["open"] and y.hair["open"]:  # drawn: as wide as they are drawn, row by row
        wide = x.own(s) / np.maximum(x.own(s) + y.own(s), 1e-6)
        share = np.clip(share + (wide - share) * _smooth(s / (0.4 * s[-1])), 0.2, 0.8)[:, None]
    q = a + (b - a) * share
    _, lift, way = guide.locate(q)
    share = np.ravel(share)
    want = x._at(x.lift, s) * (1 - share) + y._at(y.lift, s) * share
    return q + way * (want - lift)[:, None], way


def _whorl(guide, edges, spokes):
    """A hood all the way round begins on a small circle. So near the middle there is no room for what was drawn: the
    edges run out from the circle like spokes, on the net, to where they lie well beside each other."""
    many = min(spokes, min(len(e) for e in edges) - 1)
    root, on = np.array([e[0] for e in edges]), np.array([e[many] for e in edges])
    middle = root.mean(0)
    up = unit(np.linalg.svd(root - middle)[2][2])
    way = on - middle
    way = unit(way - (way @ up)[:, None] * up)
    size = np.linalg.norm(root - middle, axis=1).mean()
    for e, w in zip(edges, way, strict=True):
        e[0] = middle + w * size
        if many > 1:
            t = np.arange(1, many)[:, None] / many
            _, lift, _ = guide.locate(e[[0, many]])
            p = e[0] * (1 - t) + e[many] * t
            _, now, out = guide.locate(p)
            e[1:many] = p + out * (lift[0] * (1 - t[:, 0]) + lift[1] * t[:, 0] - now)[:, None]


def _dome(hair, s, cut):
    """How high the grooves above the cut are filled, 1 at the root to nothing at the cut."""
    return (1 - hair["groove"]) * (1 - _smooth((s / cut - 0.45) / 0.55))


def _full(hair):
    return hair["thickness"] * hair["thickness_ratio"]


def _thick(line, s):
    hair = line.hair
    full = _full(hair) * (0.08 + 0.92 * _smooth(s / 0.4))
    return full * hair["ridge"], full * (1 - hair["ridge"])


def _sides(guide, lines, seams, step):
    """Both edges of every lock, as far as they are not yet running to the point."""
    out = {}
    for i, line in enumerate(lines):
        two: list = [None, None]
        for key, (a, b, row, edge, _) in seams.items():
            for which, me in ((1, a), (0, b)):
                if me != i:
                    continue
                s = START + step * np.arange(row + 1)
                across, n = line.frame(s)
                off = edge - line.middle(s)
                sign = 1 if which else -1
                two[which] = Side(
                    row, np.maximum(sign * (off * across).sum(1), 1e-4), (off * n).sum(1), (key, row)
                )
        both = [q for q in two if q]
        rows = max((q.row for q in both), default=0)
        if not both:
            end = min(0.95, line.hair["fork"]) * line.long
            rows = max(1, round((end - START) / step))
        s = START + step * np.arange(rows + 1)
        for which in (0, 1):
            if two[which]:
                continue
            other = two[1 - which]
            if other:  # the rim of the sheet: as wide as on the side that hangs together
                two[which] = Side(other.row, other.wide, other.drop)
                continue
            wide = line.own(s)
            across, n = line.frame(s)
            p = line.middle(s)
            q = p + across * (wide * (1 if which else -1))[:, None]
            _, lift, way = guide.locate(q)
            move = np.clip(line._at(line.lift, s) - lift, -1.2 * wide, 1.2 * wide) * line.hair["wrap"]
            two[which] = Side(rows, wide, ((q + way * move[:, None] - p) * n).sum(1))
        out[i] = two
    return out


class Net:
    """Points and faces while they are made; what two locks share is only made once."""

    def __init__(self):
        self.points, self.at, self.known = [], [], {}

    def add(self, p, at, key=None):
        if key is not None and key in self.known:
            return self.known[key]
        self.points.append(p)
        self.at.append(at)
        if key is not None:
            self.known[key] = len(self.points) - 1
        return len(self.points) - 1


def mesh(guide, locks, group, under=None):
    """locks: [(name, stroke, hair)], `under`: a tree of the hair they lie over -> the tuple all hair tools work on: (points, faces, None, creases, tips, meta)."""
    lines = [Line(guide, *k, under) for k in locks]
    if min(q.long for q in lines) < 3 * START:
        raise ValueError("这一笔太短")
    # one step for all, so that the rows of neighbours meet
    step = max(q.long / max(4, round(q.hair["smoothness"])) for q in lines)
    # what is drawn lock by lock has short locks beside long ones: the short ones need enough rows for their form
    drawn = all(q.hair["open"] for q in lines)
    step = min(step, min(q.long for q in lines) / (8 if drawn else 5))
    pairs, order = _neighbours(lines, step)
    seams = {}
    for key, (a, b, row) in enumerate(pairs):
        seams[key] = (a, b, row, *_seam(guide, lines[a], lines[b], row, step))
    if len(seams) == len(lines) > 4:
        _whorl(guide, [q[3] for q in seams.values()], SPOKES if drawn else 1)
    sides = _sides(guide, lines, seams, step)
    net, faces, owner, tips, meta = Net(), [], [], [], {"name": [], "split": [], "lines": []}
    for turn, i in enumerate(order):
        line, hair, (left, right) = lines[i], lines[i].hair, sides[i]
        borders, longs = _shares(hair)
        together = max(left.row, right.row)
        cut = START + together * step
        fork = cut
        rows = START + step * np.arange(together + 1)
        if len(longs) > 1:
            fork = float(np.clip(hair["fork"] * line.long, cut + step, max(cut + step, line.long - 4 * step)))
            rows = np.r_[rows, np.linspace(cut, fork, max(1, round((fork - cut) / step)) + 1)[1:]]
        free = len(rows) - 1  # the last row all points of this end share
        wide_end = left.wide[-1] + right.wide[-1]
        for j, share in enumerate(longs):
            end = max(fork + 0.35 * (line.long - fork), fork + (line.long - fork) * share)
            if len(longs) > 1:
                end = max(end, line.long * share)
            many = max(4, round((end - fork) / step))
            fine = np.linspace(fork, end, 64)
            t = _places(line.middle(fine), fine - fork, many)
            s = np.r_[rows, fork + (end - fork) * t[1:]]
            lock = len(meta["name"])
            meta["name"].append(line.name + (f"{MARK}{j + 1}" if j else ""))
            first, last = j == 0, j == len(longs) - 1
            meta["split"].append((left.row if first else free, right.row if last else free))
            starts = (START + left.row * step if first else fork, START + right.row * step if last else fork)
            blade = _blade(line, s, (left, right), borders[j : j + 2], starts, fork, end, turn, step)
            wide = wide_end * (borders[j + 1] - borders[j]) / 2
            columns = np.linspace(-1, 1, 5 if wide > 0.3 else 3)
            outer, inner = blade.rows(columns, np.array([1.0, 0.0, -1.0]))
            if left.seam and right.seam:
                # round the whorl a lock is narrower than it is thick: there its points are simply shared out in order
                share_of = (borders[j] + (borders[j + 1] - borders[j]) * (columns + 1) / 2 + 1) / 2
                for ring, at, back in (
                    (outer, share_of, False),
                    (inner, share_of[[-1, len(columns) // 2, 0]], True),
                ):
                    for r in range(min(left.row, right.row) if drawn else 1):
                        a, b = (_edge(seams[q.seam[0]], lines, r, step, back) for q in (left, right))
                        narrow = 1 - _smooth((np.linalg.norm(b - a) / max(_full(hair), 0.03) - 1) / 1.5)
                        narrow = max(
                            narrow, 1 - r / (SPOKES + 1)
                        )  # the edges were laid anew there, the middle was not
                        if not narrow:
                            break
                        ring[r] += (a + (b - a) * at[:, None] - ring[r]) * narrow
            grid = np.empty((len(s), len(columns) + 3), int)
            for r in range(len(s)):
                keys = [None, None]  # who else has the left and the right edge of this row
                for which, side in ((0, left if first else None), (1, right if last else None)):
                    if side is None:
                        if r <= free:
                            keys[which] = ("fork", i, j + which, r)
                    elif side.seam and r <= side.seam[1]:
                        keys[which] = ("seam", side.seam[0], r)
                ring = np.concatenate([outer[r], inner[r]])
                if r == len(s) - 1:
                    ring = small([np.concatenate([a, b]) for a, b in zip(outer, inner, strict=True)])
                for c, p in enumerate(ring):
                    which = {
                        0: 0,
                        len(columns) - 1: 1,
                        len(columns): 1,
                        len(columns) + 2: 0,
                    }.get(c)
                    key = None if which is None or keys[which] is None else (*keys[which], c >= len(columns))
                    if key and key[0] == "seam":
                        p = _edge(seams[key[1]], lines, r, step, key[-1])
                    grid[r, c] = net.add(p, (lock, c, r), key)
            shared = [
                (side.seam[1] if side is not None and side.seam else 0) if outside else free
                for side, outside in ((left, first), (right, last))
            ]
            n = grid.shape[1]
            for r in range(len(s) - 1):
                for c in range(n):
                    if (c == len(columns) - 1 and r < shared[1]) or (c == n - 1 and r < shared[0]):
                        continue  # no wall inside the sheet
                    d = (c + 1) % n
                    faces.append((grid[r, c], grid[r + 1, c], grid[r + 1, d], grid[r, d]))
                    owner.append(lock)
            tips += grid[-1].tolist()
            meta["lines"].append(grid[:, : len(columns)].T.tolist())
    meta |= {"group": group, "face": owner, "at": np.array(net.at, int)}
    if guide.axis is not None:
        meta["axis"] = guide.axis
    return np.array(net.points), [tuple(map(int, f)) for f in faces], None, {}, tips, meta


def small(rows):
    """The last ring of a lock, scaled down but never to nothing: what was drawn may end in no width at all, and a cloth with
    one edge of no length does not move. Then it has the shape of the ring above."""
    middle = rows[-1].mean(0)
    for ring in reversed(rows):
        way = ring - ring.mean(0)
        size = np.linalg.norm(way, axis=1).max()
        if size > SMALL and _apart(way) > 0.02 * size:
            return middle + way * (SMALL / size)
    raise ValueError("这一束从头到尾都没有宽度")


def _apart(ring):
    """How near two points next to each other in a ring come."""
    return np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1).min()


def _edge(seam, lines, r, step, inside):
    """A point on the edge two locks share: outside it rises to the dome, inside it goes in with the thickness."""
    a, b, row, edge, way = seam
    s, cut = START + r * step, START + row * step
    size = np.mean([_thick(lines[k], s) for k in (a, b)], 0)
    high = max(EDGE, np.mean([_dome(lines[k].hair, s, cut) for k in (a, b)]))
    return edge[r] + way[r] * (-size[1] if inside else size[0]) * high


@dataclass
class Blade:
    middle: np.ndarray
    across: np.ndarray
    n: np.ndarray
    wide: tuple
    drop: tuple
    x: tuple  # left, middle and right of the blade, across the lock
    size: tuple  # how thick outside and inside
    whole: np.ndarray  # 1 where the lock is still one, 0 where the blade is on its own
    dome: np.ndarray
    slim: np.ndarray

    def rows(self, outer, inner):
        return self._sheet(outer, 1), self._sheet(inner, -1)

    def _sheet(self, columns, way):
        out = np.empty((len(self.middle), len(columns), 3))
        a, m, b = self.x
        for c, y in enumerate(columns):
            x = m + (b - m) * y if y > 0 else m + (m - a) * y
            right = x > 0
            wide, drop = np.where(right, self.wide[1], self.wide[0]), np.where(right, *self.drop[::-1])
            p = self.middle + self.across * (x * wide)[:, None] + self.n * (drop * x * x)[:, None]
            tilt = unit(self.n - self.across * (2 * drop * x / np.maximum(wide, 1e-3))[:, None])
            high = np.maximum(EDGE, self.dome + (1 - self.dome) * (1 - np.clip(x, -1, 1) ** 2))
            alone = self.slim * (EDGE + (1 - EDGE) * (1 - y * y))
            high = high * self.whole + alone * (1 - self.whole)
            out[:, c] = p + tilt * (way * high * self.size[0 if way > 0 else 1])[:, None]
        return out


def _blade(line, s, sides, border, starts, fork, end, turn, step):
    """One point of an end from the root on: where its edges and its middle run, as shares of the lock's width."""
    hair = line.hair
    across, n = line.frame(s)
    wide, drop = [], []
    for side in sides:
        at = START + step * np.arange(side.row + 1)
        size = np.interp(s, at, side.wide)
        if hair["open"]:  # below the cut nobody takes any of its width: it gets as wide as it was drawn
            goal = line.own(np.minimum(s, fork) if border[1] - border[0] < 1.99 else s)
            size += (goal - size) * _smooth((s - at[-1]) / (0.25 * line.long))
        wide.append(size)
        drop.append(np.interp(s, at, side.drop))
    v = np.clip((s - fork) / (end - fork), 0, 1)
    middle0 = border.mean()
    aside = hair["spread"] * middle0 + hair["sweep"]
    middle = middle0 + aside * v**2

    def run(edge, start):
        if hair["open"]:  # its width is as drawn, only one point of several gets narrow by itself
            alone = border[1] - border[0] > 1.99
            return middle + (edge - middle0) * (1 if alone else 1 - v ** hair["taper"])
        u = np.clip((s - start) / (end - start), 0, 1)
        return middle + (edge - middle0) * (1 - u ** hair["taper"]) * (1 + hair["swell"] * np.sin(np.pi * u))

    x = run(border[0], starts[0]), middle, run(border[1], starts[1])
    cut = max(starts) if len(np.unique(border)) < 2 else min(max(starts), fork)
    whole = 1 - _smooth((s - cut) / max(0.6 * (end - cut), 1e-6))
    part = (border[1] - border[0]) / 2
    slim = (part**0.4) * np.maximum(1 - v ** (hair["taper"] + 0.6), 0) ** 0.6
    place = line.middle(s)
    if turn % 2 and hair["layer"]:  # every other lock comes to lie on top once it is free
        place = (
            place
            + n * (hair["layer"] * _smooth((s - min(starts)) / max(0.4 * (end - min(starts)), 1e-6)))[:, None]
        )
    return Blade(
        place, across, n, tuple(wide), tuple(drop), x, _thick(line, s), whole, _dome(hair, s, cut), slim
    )
