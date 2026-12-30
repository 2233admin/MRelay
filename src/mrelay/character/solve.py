# SPDX-License-Identifier: GPL-3.0-only
"""The numbers of all blades of a sheet at once, from what is drawn: least squares over the sides, points and notches in
every view together. Nothing is rendered and no number is tried by hand."""

from itertools import pairwise

import numpy as np

from . import blade, strokes
from .blade import HIGH, KEYS, LOW, USUAL

TIP, NOTCH, SIDE, SEAM = 3.0, 2.0, 1.0, 0.5  # what a miss of one pixel weighs
LINE = 0.2  # and of the stroke itself, which only says roughly where the middle runs: it counts where no side is drawn
LAP, LIFT = (
    0.15,
    0.2,
)  # and for neighbours of one sheet above their notch: lying over each other, standing apart in depth
CLEAR = (
    2.0,
    5.0,
)  # and for hair inside the head: under other hair it gives way, but the last quarter lies on the face
ROUNDS = 40  # at most
APART = 0.06  # twins whose points are drawn farther apart than this get one each
OPEN = 1e3  # how much room there is where nothing lies over the hair; not infinite, or the table cannot be read between cells
UNDER = 5  # pixels a lock goes on under the one that lies on it
ORDER = 3.0  # what a pixel weighs by which it comes through that lock
FOLD = 0.7  # and a pixel by which the skin goes in where two locks of a sheet meet
HANG = 0.6  # and a pixel by which a point that is drawn over the face stays off it: hair falls, it is no brim of a cap
HUG = 0.5  # and one by which the edge at the back of a sheet stands off the head: one would see in under it
INSIDE = 0.6  # and one by which hair stands out over the outline of the figure, in whichever view
BARE = 1.0  # what a pixel of bare skin between the two weighs
ROUGH = 4.0  # pixels: a larger miss counts by its size, no longer by its square, so a stray line pulls nobody away
# What is usual, and how far from it costs as much as one pixel: the drawing decides, this only fills in what it hides.
PRIOR = {"tilt": (0, 25), "peak": (0.45, 0.1), "taper": (0.62, 0.06), "sweep": (0, 0.2)}
EVEN = 6.0  # degrees: how far one stretch of the bend may be from the middle of its neighbours for the same price


STEP = {"bend": 1.5, "roll": 3, "tilt": 3, "wide": 0.02, "peak": 0.03, "taper": 0.03, "sweep": 0.05}
EACH = 3 + sum(KEYS.values())  # numbers of one blade: its point, then KEYS
FOCUS = {"front": 1.0, "right": 0.7, "left": 0.7}  # where views contradict each other the front is right


class View:
    """Where a point in space is on the sheet, for one figure of it."""

    def __init__(self, name, sheet, turn=0.0):
        self.name, self.unit, self.ground = name, sheet["unit"], sheet["ground"]
        self.middle = sheet["views"][name]
        by = np.radians(turn)
        self.across = {
            "front": np.array([1.0, 0, 0]),
            "right": np.array([np.sin(by), np.cos(by), 0]),
            "left": np.array([np.sin(by), -np.cos(by), 0]),
        }[name]

    def to(self, p):
        p = np.asarray(p, float)
        return np.stack([self.middle + p @ self.across / self.unit, self.ground - p[..., 2] / self.unit], -1)

    def row(self, spot):
        """The two equations a drawn point says about the point in space: (matrix, right side), in units."""
        return np.stack([self.across, [0, 0, 1]]), np.array(
            [(spot[0] - self.middle) * self.unit, (self.ground - spot[1]) * self.unit]
        )


def spot(views, seen, guess=None, pull=0.02):
    """The point in space that is drawn at `seen` {view: [x, y]}; what no view tells comes from `guess`."""
    rows, right = [np.eye(3) * pull], [np.asarray(guess if guess is not None else (0, 0, 0), float) * pull]
    for name, p in seen.items():
        a, b = views[name].row(p)
        rows.append(a)
        right.append(b)
    return np.linalg.lstsq(np.vstack(rows), np.concatenate(right), rcond=None)[0]


def touch(view, seen, skull, off):
    """The point of the ground nearest to the viewer that is drawn at `seen` in this view, `off` above it."""
    (a, b) = view.row(seen)
    at = np.linalg.lstsq(a, b, rcond=None)[0]
    p = at + np.linspace(3, -3, 601)[:, None] * np.cross(a[0], a[1])  # which is toward the viewer
    inside = np.flatnonzero(skull.clear(p) < off)
    return p[inside[0]] if len(inside) else at


class Skull:
    """How far the head reaches in every direction from its middle, as a smooth table, and whatever hair was laid on it
    since. `reach(directions)` gives the distance, 0 where there is no head."""

    def __init__(self, reach, center, fine=(90, 180)):
        self.center, self.fine = np.asarray(center, float), fine
        far = np.asarray(reach(self.ways().reshape(-1, 3)), float).reshape(fine)
        hole = np.isnan(far)
        far[hole] = 0
        for _ in range(200 if hole.any() else 0):  # an ear was cut off here: close it evenly from the rim
            wide = np.pad(
                np.pad(np.where(hole & (far == 0), np.nan, far), ((0, 0), (1, 1)), mode="wrap"),
                ((1, 1), (0, 0)),
                mode="edge",
            )
            round_ = np.stack([wide[:-2, 1:-1], wide[2:, 1:-1], wide[1:-1, :-2], wide[1:-1, 2:]])
            count = (~np.isnan(round_)).sum(0)
            far = np.where(hole & (count > 0), np.nansum(round_, 0) / np.maximum(count, 1), far)
        for _ in range(2):  # eyelids and lips are no ground for hair
            wide = np.pad(np.pad(far, ((0, 0), (1, 1)), mode="wrap"), ((1, 1), (0, 0)), mode="edge")
            far = np.maximum(
                far,
                sum(
                    wide[1 + i : fine[0] + 1 + i, 1 + j : fine[1] + 1 + j]
                    for i in (-1, 0, 1)
                    for j in (-1, 0, 1)
                )
                / 9,
            )
        self.far, self.top, self.shade = far, np.full(fine, OPEN), None

    def ways(self):
        """The direction of every cell of the table."""
        up = np.pi * (np.arange(self.fine[0]) + 0.5) / self.fine[0]
        a, b = np.meshgrid(up, 2 * np.pi * np.arange(self.fine[1]) / self.fine[1], indexing="ij")
        return np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1)

    def _cell(self, p):
        off = np.asarray(p, float) - self.center
        size = np.linalg.norm(off, axis=-1)
        a = np.arccos(np.clip(off[..., 2] / np.maximum(size, 1e-9), -1, 1)) / np.pi * self.fine[0] - 0.5
        b = np.arctan2(off[..., 1], off[..., 0]) / (2 * np.pi) * self.fine[1]
        return size, a, b

    def clear(self, p):
        """How far these points stand off the ground; negative inside."""
        return self._over(self.far, p)

    def room(self, p):
        """How far these points stay under the lock that lies over them; OPEN and more in the open."""
        return -self._over(self.top, p)

    def _over(self, table, p):
        size, a, b = self._cell(p)
        a = np.clip(a, 0, self.fine[0] - 1.001)
        i, j = np.floor(a).astype(int), np.floor(b).astype(int)
        s, t = a - i, b - j
        h, w = self.fine
        get = lambda di, dj: table[np.minimum(i + di, h - 1), (j + dj) % w]  # noqa: E731
        return size - (
            (1 - s) * ((1 - t) * get(0, 0) + t * get(0, 1)) + s * ((1 - t) * get(1, 0) + t * get(1, 1))
        )

    def raise_(self, points):
        """Whatever comes next lies on these as well."""
        size, a, b = self._cell(points)
        i = np.clip(np.rint(a).astype(int), 0, self.fine[0] - 1)
        np.maximum.at(self.far, (i, np.rint(b).astype(int) % self.fine[1]), size)

    def lower(self, points):
        """Whatever comes next lies under these."""
        size, a, b = self._cell(points)
        i = np.clip(np.rint(a).astype(int), 0, self.fine[0] - 1)
        np.minimum.at(self.top, (i, np.rint(b).astype(int) % self.fine[1]), size)

    def cover(self):
        """Work out how far every direction is from what lies over the hair: `under` reads it."""
        hidden = (self.top < OPEN).ravel()
        if not hidden.any():
            self.shade = None
            return
        ways = self.ways().reshape(-1, 3)
        near = lambda a, b: np.concatenate(  # noqa: E731
            [np.arccos(np.clip(q @ b.T, -1, 1)).min(1) for q in np.array_split(a, 1 + len(a) // 2000)]
        )
        far = np.zeros(len(ways))
        far[~hidden], far[hidden] = near(ways[~hidden], ways[hidden]), -near(ways[hidden], ways[~hidden])
        self.shade = (far * np.median(self.far[self.far > 0])).reshape(self.fine)

    def under(self, p):
        """How far these points are beside whatever lies over the hair; negative beneath it."""
        return np.linalg.norm(np.asarray(p, float) - self.center, axis=-1) - self._over(self.shade, p)

    def give(self, points, off, skin, most=0.12, wide=0.3, near=0.12):
        """Take the head in where the drawings put hair inside it: `points` need `off` of room. It gives way softly, `wide`
        radians around, at most by `most`, and not where `skin`, points of bare skin, is to be seen. Returns by how much
        it gave in every direction, as a share of its reach."""
        ways = self.ways().reshape(-1, 3)
        to = lambda p: (  # noqa: E731
            (np.asarray(p, float) - self.center)
            / np.linalg.norm(np.asarray(p, float) - self.center, axis=-1, keepdims=True)
        )
        apart = lambda a, b: np.arccos(np.clip(a @ b.T, -1, 1))  # noqa: E731
        free = lambda d: (  # noqa: E731
            1 - np.exp(-(apart(d, to(skin)).min(1) ** 2) / (2 * near**2)) if len(skin) else np.ones(len(d))
        )
        at, want = to(points), np.clip(off - self.clear(points), 0, most)
        given, soft = np.zeros(len(at)), np.exp(-(apart(at, at) ** 2) / (2 * wide**2))
        size = np.zeros(len(at))
        for _ in range(200):
            k = (want - given).argmax()
            if want[k] - given[k] < 0.004:
                break
            size[k] += 0.5 * (want[k] - given[k])
            given = soft @ size
        whole = np.exp(-(apart(ways, at) ** 2) / (2 * wide**2)) @ size
        far = self.far.ravel()
        share = np.where(
            far > 0, np.minimum(whole, most) * free(ways) / np.maximum(far, most * 4), 0
        ).reshape(self.fine)
        self.far = self.far * (1 - share)
        return share


def drawn_in(views, seen, across=("left", "right")):
    """The points in space where the side of a lock is drawn in the front view and in one from the side."""
    out = []
    for told in seen.values():
        for v in views:
            if v == "front" or v not in told or "front" not in told:
                continue
            for k in across:
                p, q = told["front"][k], told[v][k]
                if len(p) < 2 or len(q) < 2:
                    continue
                q = q[np.argsort(q[:, 1])]
                for r in p[(p[:, 1] >= q[0, 1]) & (p[:, 1] <= q[-1, 1])]:
                    out.append(spot(views, {"front": r, v: [np.interp(r[1], q[:, 1], q[:, 0]), r[1]]}))
    return np.array(out).reshape(-1, 3)


def _flat(told):
    """The numbers of KEYS one after the other, as often as each is needed."""
    return [float(x) for key, count in KEYS.items() for x in np.broadcast_to(told[key], count)]


def flip(p, axis=0.0):
    """The same place on the other side; hair is even about a parting of its own, `axis`, not quite the middle of a face."""
    return np.asarray(p) * [-1, 1, 1] + [2 * axis, 0, 0]


def _beside(line, points):
    """How far each point lies to the right of a line, seen going along it, in pixels (rows count down)."""
    a, d = line[:-1], np.diff(line, axis=0)
    off = points[:, None] - a[None]
    s = np.clip((off * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9), 0, 1)
    miss = off - s[..., None] * d[None]
    far = (miss**2).sum(-1)
    k = far.argmin(1)
    i = np.arange(len(points))
    turn = d[k, 0] * off[i, k, 1] - d[k, 1] * off[i, k, 0]
    return -np.sign(turn) * np.sqrt(far[i, k])


def _read(table, p):
    """The values of a table of pixels at these places, evenly between their middles."""
    x, y = (np.clip(p[..., k] - 0.5, 0, table.shape[1 - k] - 1.001) for k in (0, 1))
    i, j = y.astype(int), x.astype(int)
    s, t = y - i, x - j
    return (1 - s) * ((1 - t) * table[i, j] + t * table[i, j + 1]) + s * (
        (1 - t) * table[i + 1, j] + t * table[i + 1, j + 1]
    )


def swerve(line, center, share):
    """By how many degrees the side of a lock turns back after it has turned the other way, below this share of it. The
    middle line cannot do so, but a broad lock that ends in a thin point has sides that do, and they are what one sees."""
    p = line[int(np.ceil(share * (len(line) - 1))) :: 3]
    if len(p) < 4:
        return 0.0
    way = blade._unit(np.diff(p, axis=0))
    out = blade.outward(p[1:-1], center)
    turn = np.degrees(np.arcsin(np.clip((np.cross(way[:-1], way[1:]) * out).sum(1), -1, 1)))
    return float(min(turn[turn > 0].sum(), -turn[turn < 0].sum()))


class Sheet:
    """What is known about one sheet: its blades from left to right, where they grow from, and how far off the ground it
    lies. `hidden`: the root lies under another lock, so it is only a guess and is worked out with the rest; any other
    stays where it is."""

    def __init__(self, name, names, root, off, hidden=False):
        self.name, self.names, self.root, self.off = name, list(names), np.asarray(root, float), off
        self.hidden = hidden


class Problem:
    """`seen` {lock: {view: {"tip", "left", "right", "left_under", "right_under"}}}, `notch` {(lock, lock): {view: spot}},
    `twins` {lock: lock}. Locks whose twin is in the problem as well share their numbers, mirrored; one in `apart` has a
    point of its own, because the drawing clearly puts it elsewhere."""

    def __init__(self, sheets, seen, notch, twins, views, skull, rims=None, axis=0.0, paper=None):
        self.sheets, self.seen, self.notch, self.views, self.skull = sheets, seen, notch, views, skull
        self.rims, self.axis, self.paper = rims or {}, axis, paper or {}
        names = [n for s in sheets for n in s.names]
        self.own = {}  # name -> (whose numbers, mirrored?)
        for n in names:
            other = twins.get(n)
            self.own[n] = (other, True) if other in self.own and not self.own[other][1] else (n, False)
        self.free, self.apart = [n for n in names if not self.own[n][1]], []
        self.cuts = []  # one number per seam; twin seams share it
        for s in sheets:
            for a, b in zip(s.names, s.names[1:], strict=False):
                key = frozenset((self.own[a][0], self.own[b][0]))
                if key not in self.cuts:
                    self.cuts.append(key)
        self.memory, self.roots = {}, {}  # sheet -> (which root, mirrored?): twins grow from the same place
        for s in sheets:
            whose = next(
                o.name
                for o in sheets
                if {self.own[n][0] for n in o.names} == {self.own[n][0] for n in s.names}
            )
            self.roots[s.name] = whose, whose != s.name
        self.grown = [s for s in sheets if not self.roots[s.name][1] and s.hidden]

    def start(self):
        """Numbers to begin with, straight from the strokes."""
        x = []
        for n in self.free:
            sheet = next(s for s in self.sheets if n in s.names)
            other = next((m for m, (o, turned) in self.own.items() if o == n and turned), None)
            spots = []
            for m, turned in ((n, False), (other, True)):
                if m is None or m not in self.seen:
                    continue
                tips = {v: told["tip"] for v, told in self.seen[m].items() if "tip" in told}
                if "front" in tips and len(tips) == 1:  # as far out as the head is there
                    x0, z0 = (
                        (tips["front"][0] - self.views["front"].middle) * self.views["front"].unit,
                        self.views["front"].row(tips["front"])[1][1],
                    )
                    guess = self._ground(x0, z0, sheet.off)
                else:
                    below = np.add(sheet.root, (0, 0, -1))
                    guess = flip(below) if turned else below
                    if "front" in self.seen[m]:  # hidden there: go on from where it was lost
                        guess = guess * [0, 1, 1] + [
                            (self.seen[m]["front"]["line"][-1][0] - self.views["front"].middle)
                            * self.views["front"].unit,
                            0,
                            0,
                        ]
                p = spot(self.views, tips, guess)
                spots.append(flip(p) if turned else p)
            tip = np.mean(spots, 0)
            x += [*tip, *_flat(USUAL | self._broad((n, other)) | self._bow(n, other, sheet.root, tip))]
        x += [1.0] * len(self.cuts)
        x += [q for n in self.apart for q in x[EACH * self.free.index(self.own[n][0]) :][:3]]
        for s in self.grown:
            x += list(s.root)
        return np.array([*x, self.axis], float)

    def differ(self, x):
        """Twins whose points the drawing puts clearly apart, once one side is mirrored: they get one of their own.
        Returns the numbers to go on from, or None when all pairs are even enough."""
        axis, front = float(x[-1]), self.views["front"]
        for n, (o, turned) in self.own.items():
            one, two = (self.seen.get(m, {}).get("front", {}).get("tip") for m in (n, o))
            if turned and one is not None and two is not None:
                even = 2 * (front.middle + axis / front.unit) - one[0]
                if np.hypot(even - two[0], one[1] - two[1]) * front.unit > APART:
                    self.apart.append(n)
        if not self.apart:
            return None
        at = EACH * len(self.free) + len(self.cuts)
        own = [x[EACH * self.free.index(self.own[n][0]) :][:3] for n in self.apart]
        return np.concatenate([x[:at], *own, x[at:]])

    def _broad(self, names):
        """How wide the lock is drawn where both its sides show; a thin strand must not start as a broad one."""
        found = []
        for told in (t for n in names for t in self.seen.get(n, {}).values()):
            left, right = (
                np.concatenate([told.get(k, []), told.get(f"{k}_under", [])]).reshape(-1, 2)
                for k in ("left", "right")
            )
            if len(left) and len(right):
                far = np.linalg.norm(left[:, None] - right[None], axis=2)
                found.append(max(np.quantile(far.min(1), 0.8), np.quantile(far.min(0), 0.8)))
        unit = next(iter(self.views.values())).unit
        return {"wide": float(np.clip(1.1 * np.median(found) * unit, 0.06, 1.0))} if found else {}

    def _bow(self, name, other, root, tip):
        """Which way the lock bows and how far, from the middle of its strokes."""
        found = []
        for m, turned in ((name, False), (other, True)):
            told = self.seen.get(m, {})
            if "front" not in told or len(told) < 2:
                continue
            start, end = (flip(root), flip(tip)) if turned else (root, tip)
            for v in [v for v in told if v != "front"]:
                a, b = (told[k]["line"] for k in ("front", v))
                rows = np.linspace(max(a[:, 1].min(), b[:, 1].min()), min(a[:, 1].max(), b[:, 1].max()), 9)[
                    1:-1
                ]
                at = [
                    [np.interp(y, q[np.argsort(q[:, 1]), 1], q[np.argsort(q[:, 1]), 0]) for y in rows]
                    for q in (a, b)
                ]
                p = np.array(
                    [
                        spot(self.views, {"front": [i, y], v: [j, y]})
                        for i, j, y in zip(*at, rows, strict=True)
                    ]
                )
                ahead = blade._unit(end - start)
                off = p - start - ((p - start) @ ahead)[:, None] * ahead
                out = blade.outward((start + end) / 2, self.skull.center)
                out = blade._unit(out - (out @ ahead) * ahead)
                side = np.cross(out, ahead)
                far = off[np.linalg.norm(off, axis=1).argmax()]
                bow = np.array([far @ out, far @ side * (-1 if turned else 1)]) / np.linalg.norm(end - start)
                found.append(bow)
        if not found:
            return {}
        bow = np.mean(found, 0)
        whole = np.degrees(8 * np.clip(np.linalg.norm(bow), 0.02, 0.35))
        return {
            "roll": float(np.degrees(np.arctan2(bow[1], bow[0]))),
            "bend": [whole / blade.BENDS] * blade.BENDS,
        }

    def _ground(self, x, z, off):
        """The point of the face in front at this place of the front view."""
        deep = np.linspace(self.skull.center[1] - 3, self.skull.center[1], 200)
        p = np.stack([np.full(200, x), deep, np.full(200, z)], 1)
        inside = np.flatnonzero(self.skull.clear(p) < off)
        return p[inside[0]] if len(inside) else p[-1]

    def bounds(self):
        low = (
            [-9, -9, -9, *_flat(LOW)] * len(self.free)
            + [0.1] * len(self.cuts)
            + [-9] * 3 * (len(self.apart) + len(self.grown))
            + [self.axis]
        )
        high = (
            [9, 9, 9, *_flat(HIGH)] * len(self.free)
            + [6.0] * len(self.cuts)
            + [9] * 3 * (len(self.apart) + len(self.grown))
            + [self.axis]
        )
        return np.array(low, float), np.array(high, float)

    def scale(self):
        return np.array(
            ([0.02] * 3 + _flat(STEP)) * len(self.free)
            + [0.03] * len(self.cuts)
            + [0.02] * 3 * (len(self.apart) + len(self.grown))
            + [0.02]
        )

    def blades(self, x):
        out = {}
        for k, n in enumerate(self.free):
            q = x[EACH * k : EACH * k + EACH]
            out[n], i = {"name": n, "tip": q[:3].tolist()}, 3
            for key, count in KEYS.items():
                out[n][key] = q[i : i + count].tolist() if count > 1 else float(q[i])
                i += count
        return out

    def _leaf(self, name, told, root, axis):
        """Sides, middle and skin of a lock in its place; remembered while its numbers stay."""
        key = (name, str(told), root.tobytes(), axis)
        if key not in self.memory:
            if len(self.memory) > 4000:
                self.memory.clear()
            leaf = blade.Leaf(root, told, [axis, *self.skull.center[1:]])
            t = np.linspace(0, 1, 17)
            skin = np.stack([leaf.at(np.full(17, u), t) for u in (-1.0, -0.5, 0.0, 0.5, 1.0)])
            self.memory[key] = {
                "left": leaf.edge(-1),
                "right": leaf.edge(1),
                "length": leaf.length,
                "skin": skin,
                "leaf": leaf,
                "line": leaf.line,
                "sweep": told["sweep"],
            }
        return self.memory[key]

    def place(self, x, known=None, only=None):
        """{name: geometry} of every lock, twins mirrored, and {(left, right): distance of their notch from the root}.
        With `known`, an earlier answer, only what belongs to `only` is worked out again."""
        blades, out = self.blades(x), {}
        far = dict(zip(self.cuts, x[EACH * len(self.free) :], strict=False))
        first, axis = len(x) - 1 - 3 * len(self.grown), float(x[-1])
        roots = {s.name: s.root for s in self.sheets if not s.hidden}
        roots |= {s.name: x[first + 3 * i : first + 3 * i + 3] for i, s in enumerate(self.grown)}
        tip = {n: x[first + 3 * (i - len(self.apart)) :][:3].tolist() for i, n in enumerate(self.apart)}
        cuts = {}
        for s in self.sheets:
            whose, over = self.roots[s.name]
            here = flip(roots[whose], axis) if over else roots[whose]
            for n in s.names:
                own, turned = self.own[n]
                if known is not None and only not in (own, ("tip", n), ("root", whose), "axis"):
                    out[n] = known[1][n]
                    continue
                root = flip(here, axis) if turned else here
                told = blades[own] | ({"tip": tip[n]} if n in tip else {})
                g = self._leaf(own, told, root, axis)
                if turned:
                    g = {
                        "left": flip(g["right"], axis),
                        "right": flip(g["left"], axis),
                        "length": g["length"],
                        "skin": flip(g["skin"][::-1], axis),
                        "line": flip(g["line"], axis),
                        "sweep": -g["sweep"],
                    }
                out[n] = g
            for a, b in zip(s.names, s.names[1:], strict=False):
                cuts[a, b] = far[frozenset((self.own[a][0], self.own[b][0]))]
        self.axis, self.tips = axis, {n: flip(p, axis) for n, p in tip.items()}
        self.at_root = {
            s.name: flip(roots[w], axis) if over else roots[w]
            for s in self.sheets
            for w, over in [self.roots[s.name]]
        }
        return blades, out, cuts

    def _blocks(self):
        """What is measured, one block for each lock, seam and outline: {key: which blades and seams move it}."""
        out = {}
        for s in self.sheets:
            root = ("root", self.roots[s.name][0])
            if s in self.grown:
                out["root", s.name, ""] = {root}
            for n in s.names:
                k = s.names.index(n)
                near = s.names[max(k - 1, 0) : k + 2]  # the sides it shares move with its neighbours
                out["lock", s.name, n] = {root, *(self.own[m][0] for m in near), *(("tip", m) for m in near)}
                out["lock", s.name, n] |= {
                    frozenset((self.own[a][0], self.own[b][0])) for a, b in pairwise(near)
                }
            for a, b in zip(s.names, s.names[1:], strict=False):
                both = self.own[a][0], self.own[b][0]
                out["seam", s.name, (a, b)] = {root, *both, frozenset(both), ("tip", a), ("tip", b)}
            if len(s.names) > 1:
                own = [self.own[n][0] for n in s.names]
                out["sheet", s.name, ""] = {root, *own, *(("tip", n) for n in s.names)}
                out["sheet", s.name, ""] |= {frozenset(pair) for pair in pairwise(own)}
            for v in self.rims.get(s.name, {}):
                out["rim", s.name, v] = {
                    root,
                    *(self.own[n][0] for n in s.names),
                    *(("tip", n) for n in s.names),
                }
        return {key: {"axis", *moved} for key, moved in out.items()}

    def _sides(self, sheet, name, at, cuts):
        """The sides of a lock as `blade.build` makes them: half way to its neighbour down to the notch, then its own."""
        g, k, out = at[name], sheet.names.index(name), {}
        for side, other, m in (("left", "right", k - 1), ("right", "left", k + 1)):
            out[side] = own = g[side]
            if not 0 <= m < len(sheet.names):
                continue
            near = at[sheet.names[m]]
            cut = cuts[(sheet.names[m], name) if side == "left" else (name, sheet.names[m])]
            cut = min(cut, blade.APART * min(g["length"], near["length"]))
            far, share = np.linspace(0, g["length"], len(own)), np.linspace(0, cut, len(blade.SEAM))
            on = lambda e, one: blade._along(e, share / one["length"])  # noqa: B023, E731
            seam = blade.plain(
                (on(own, g) + on(near[other], near)) / 2, on(g["line"], g), on(near["line"], near)
            )
            hollow = g["sweep"] * (1 if side == "right" else -1)
            free = blade.tooth(g["line"], cut / g["length"], seam[-1], far / g["length"], hollow)
            out[side] = np.where((far <= cut)[:, None], blade._along(seam, np.minimum(far / cut, 1)), free)
        return out

    def _back(self, sheet, at, least=0.15):
        """Which outer side of a sheet is the one at the back, or None if it lies across the face."""
        if len(sheet.names) < 2 or sheet.hidden:
            return None
        left, right = (at[sheet.names[k]][side][4:28, 1].mean() for k, side in ((0, "left"), (-1, "right")))
        return None if abs(left - right) < least else "left" if left > right else "right"

    def _folds(self, sheet, at, cuts, rows=8):
        """How far every seam lies below the straight line between any two others of its sheet, row by row. A sheet is
        one skin that is only cut open farther down: it bends round the head and is nowhere folded in."""
        names = sheet.names
        cut = np.array([cuts[pair] for pair in pairwise(names)])
        far = np.linspace(0.2, 1, rows) * cut.max()
        on = lambda n, side: blade._along(at[n][side], np.minimum(far / at[n]["length"], 1))  # noqa: E731
        p = [(on(a, "right") + on(b, "left")) / 2 for a, b in pairwise(names)]
        p = np.stack([on(names[0], "left"), *p, on(names[-1], "right")])
        out = blade.outward(p.mean(0), self.skull.center)
        over = p[-1] - p[0]
        over = blade._unit(over - (over * out).sum(1, keepdims=True) * out)
        x, high = (p * over).sum(2), (p * out).sum(2)
        deep = np.zeros((len(cut), rows))
        for k in range(1, len(p) - 1):
            for i in range(k):
                for j in range(k + 1, len(p)):
                    share = (x[k] - x[i]) / np.where(x[j] - x[i] > 1e-6, x[j] - x[i], np.inf)
                    line = high[i] + share * (high[j] - high[i])
                    deep[k - 1] = np.maximum(
                        deep[k - 1], np.where((share > 0) & (share < 1), line - high[k], 0)
                    )
        return deep * (far <= cut[:, None] + 1e-9)

    def _miss(self, key, blades, at, cuts):
        """The misses of one block, in pixels times their weight, and which of them may be large (True) now and then."""
        kind, name, what = key
        s = next(s for s in self.sheets if s.name == name)
        unit = next(iter(self.views.values())).unit
        out = []
        add = lambda r, soft=False: out.append((np.atleast_1d(r).ravel(), soft))  # noqa: E731
        if kind == "root":
            add(2.0 * (self.at_root[name] - s.root) / unit)
            add(2 * min(float(self.skull.clear(self.at_root[name][None])[0]) - 0.6 * s.off, 0) / unit)
            if any(
                self.own[n][1] and self.own[n][0] in s.names for n in s.names
            ):  # twins in one sheet: it grows from the axis
                add(5 * (self.at_root[name][0] - self.axis) / unit)
        elif kind == "lock":
            g = at[what]
            sides = self._sides(s, what, at, cuts)
            for v, told in self.seen.get(what, {}).items():
                to, much = self.views[v].to, FOCUS[v]
                if "tip" in told:
                    add(
                        much * TIP * (to(g["left"][-1]) - told["tip"]), v != "front"
                    )  # views from the side disagree on them
                elif "lost" in told:  # it goes on behind something, but hardly far to the side
                    add(0.3 * (to(g["left"][-1]) - told["lost"])[0])
                add(
                    much
                    * (SIDE if told.get("across") else LINE)
                    * _beside(to((g["left"] + g["right"]) / 2), told["line"][1:-1]),
                    True,
                )
                for side, sign in (("left", 1), ("right", -1)):
                    line = to(sides[side])
                    if len(told.get(side, ())):
                        add(much * SIDE * _beside(line, told[side]), True)
                    if len(told.get(f"{side}_under", ())):  # the lock above hides the side: it goes on below
                        add(0.4 * much * (sign * _beside(line, told[f"{side}_under"]) - UNDER), True)
            for v, (table, box) in self.paper.items():
                add(INSIDE * np.maximum(_read(table, self.views[v].to(g["skin"][:, 1:]) - box[:2]) - 1, 0))
            if self.skull.shade is not None and (not self.own[what][1] or what in self.apart):
                # Where the drawing runs a side in under a lock above, no skin may show between the two.
                for side, last in (("left", s.names[0]), ("right", s.names[-1])):
                    below = [
                        told[f"{side}_under"][:, 1].max()
                        for v, told in self.seen.get(what, {}).items()
                        if v == "front" and len(told.get(f"{side}_under", ()))
                    ]
                    if what == last and below:
                        edge = sides[side][2::2]
                        drawn = self.views["front"].to(edge)[:, 1] < below[0]
                        lap = np.minimum(
                            UNDER * unit, 0.3 * np.linalg.norm(edge - self.at_root[name], axis=1)
                        )
                        add(BARE * drawn * np.maximum(self.skull.under(edge) + lap, 0) / unit)
                told = self.seen.get(what, {}).get("front", {})
                if told.get("lies"):
                    add(
                        HANG
                        * max(float(self.skull.clear(g["left"][-1:])[0]) - s.off - blade.THICK / 2, 0)
                        / unit
                    )
                if (side := self._back(s, at)) and what == s.names[0 if side == "left" else -1]:
                    edge = sides[side][2:24:2]
                    add(HUG * np.maximum(self.skull.clear(edge) - s.off, 0) / unit)
            if what in self.apart:
                add(0.1 * (self.tips[what] - flip(blades[self.own[what][0]]["tip"], self.axis)) / unit)
            if not self.own[what][1] or what in self.apart:
                clear = self.skull.clear(g["skin"][:, 1:]) / unit
                # Beneath another lock nobody sees the head: there it gives way, and the order of the two is what counts.
                bare = (
                    1
                    if self.skull.shade is None
                    else np.clip(1 + self.skull.under(g["skin"][:, 1:]) / (2 * UNDER * unit), 0.05, 1)
                )
                add(
                    bare
                    * np.where(np.arange(clear.shape[1]) < 12, *CLEAR)
                    * np.minimum(clear - s.off / unit, 0)
                )
                add(
                    ORDER
                    * np.minimum((self.skull.room(g["skin"][:, 2:]) - blade.THICK - s.off / 2) / unit, 0)
                )  # it is that deep
                # What hangs free in a view from the side is hardly drawn to the head, and neighbours hold each other. A lock by
                # itself that no such view shows lies on what is there.
                free = len(s.names) > 1 or any(
                    v != "front" and not told.get("across") for v, told in self.seen.get(what, {}).items()
                )
                add((0.05 if free else 1.0) * np.minimum(clear[2, : 10 if free else None] - s.off / unit, 30))
            if not self.own[what][1]:
                told = blades[what]
                add(np.concatenate([(np.atleast_1d(told[k]) - m) / w for k, (m, w) in PRIOR.items()]))
                add(np.convolve(told["bend"], [1, -2, 1], "valid") / 2 / EVEN)
        elif kind == "seam":
            a, b = what
            cut, one, two = cuts[a, b], at[a], at[b]
            share = np.linspace(0.1, 1, 10) * cut
            line = lambda e, size: np.stack(  # noqa: E731
                [
                    np.interp(np.minimum(share / size, 1), np.linspace(0, 1, len(e)), e[:, c])
                    for c in range(3)
                ],
                1,
            )
            p, q = line(one["right"], one["length"]), line(two["left"], two["length"])
            gap = (q - p) / unit
            # Above the notch neighbours may lie over each other, as they are drawn; only a slit between them is wrong.
            side = blade._unit(p - line(one["left"], one["length"]))
            along = (gap * side).sum(1)
            add(np.where(along > 0, SEAM, LAP)[:-1] * along[:-1])
            add(LIFT * (gap - along[:, None] * side)[:-1])
            add(3 * SEAM * gap[-1])
            for v, want in self.notch.get((a, b), {}).items():
                add(FOCUS[v] * NOTCH * (self.views[v].to((p[-1] + q[-1]) / 2) - want), True)
            add(max(cut - 0.93 * min(one["length"], two["length"]), 0) / unit)
        elif kind == "sheet":
            add(FOLD * self._folds(s, at, cuts) / unit)
        else:
            points, ways = self.rims[name][what]
            # What is built: a leaf reaches on beyond the seams, but that part of it is cut away.
            built = [(at[n]["line"], *self._sides(s, n, at, cuts).values()) for n in s.names]
            skins = self.views[what].to(np.concatenate([q for lines in built for q in lines]))
            add(FOCUS[what] * SIDE * ((points * ways).sum(1) - (skins @ ways.T).max(0)), True)
        return np.concatenate([r for r, _ in out]), np.concatenate([np.full(len(r), soft) for r, soft in out])

    def solve(self, x=None, rounds=ROUNDS):
        """Levenberg and Marquardt; large misses of drawn sides count less and less."""
        low, high = self.bounds()
        x = np.clip(self.start() if x is None else x, low, high)
        step, push = self.scale(), 1e-2
        blocks = self._blocks()
        moves = [n for n in self.free for _ in range(EACH)] + self.cuts  # what every number belongs to
        moves += [("tip", n) for n in self.apart for _ in range(3)]
        moves += [("root", s.name) for s in self.grown for _ in range(3)] + ["axis"]

        def weighed(x):
            placed = self.place(x)
            parts = {key: self._miss(key, *placed) for key in blocks}
            r = np.concatenate([p[0] for p in parts.values()])
            soft = np.concatenate([p[1] for p in parts.values()])
            big = np.maximum(np.abs(r) / ROUGH, 1)
            cost = np.where(soft & (big > 1), ROUGH * (2 * np.abs(r) - ROUGH), r * r).sum()
            return r, np.where(soft, 1 / np.sqrt(big), 1.0), cost, parts

        r, w, cost, parts = weighed(x)
        ends = np.cumsum([len(p[0]) for p in parts.values()])
        rows = {key: slice(e - len(p[0]), e) for e, (key, p) in zip(ends, parts.items(), strict=True)}
        for _ in range(rounds):
            at_x = self.place(x)
            jacobian = np.zeros((len(r), len(x)))
            for i, whose in enumerate(moves):
                by = 0.05 * step[i] * (1 if x[i] + 0.05 * step[i] <= high[i] else -1)
                y = x.copy()
                y[i] += by
                placed = self.place(y, at_x, whose)
                for key, touched in blocks.items():
                    if whose in touched:
                        jacobian[rows[key], i] = (self._miss(key, *placed)[0] - parts[key][0]) / by * step[i]
            a, b = jacobian * w[:, None], r * w
            down = a.T @ b
            held = ((x <= low + 1e-9) & (down > 0)) | (
                (x >= high - 1e-9) & (down < 0)
            )  # at its limit and pushed on
            free = np.flatnonzero(~held)
            square = a[:, free].T @ a[:, free]
            better = False
            for _ in range(8):
                go = np.zeros(len(x))
                go[free] = _solved(square + push * np.diag(np.diag(square) + 1e-3), -down[free])
                new = np.clip(x + np.clip(go, -12, 12) * step, low, high)
                told = weighed(new)
                if told[2] < cost:
                    better = cost - told[2] > 1e-3 * cost
                    x, (r, w, cost, parts), push = new, told, max(push / 4, 1e-6)
                    break
                push *= 4
            if not better:
                break
        self.cost, self.parts = cost, {k: round(float((p[0] ** 2).sum()), 1) for k, p in parts.items()}
        return x


def _solved(a, b):
    """a x = b for a small matrix like A.T A. Plain elimination: LAPACK spreads so small a one over all cores and takes a
    hundred times as long when they are busy."""
    a = np.column_stack([a, b])
    n = len(b)
    for k in range(n - 1):
        a[k + 1 :, k:] -= np.outer(a[k + 1 :, k] / a[k, k], a[k, k:])
    x = np.zeros(n)
    for k in range(n - 1, -1, -1):
        x[k] = (a[k, n] - a[k, k + 1 : n] @ x[k + 1 :]) / a[k, k]
    return x


def samples(points, most=14):
    """So many of the points of a side, spread evenly."""
    p = np.asarray(points, float)
    return p if len(p) <= most else p[np.linspace(0, len(p) - 1, most).round().astype(int)]


def observe(cut, told, box, above):
    """What one view shows of every lock: {lock: {"tip", "left", "right", "left_under", "right_under"}}, and the notches
    {(left, right): spot}. `cut` from `strokes.part`, `told` {name: strokes}, `above`: names from the top layer down."""
    names = cut["names"]
    rank = {
        n: next((i for i, a in enumerate(above) if n == a or strokes.group(n) == a), len(above))
        for n in names
    }
    out = {}
    for k, n in enumerate(names):
        if n.startswith("-") or len(strokes.many(told[n])) != 1:
            continue
        line = strokes.many(told[n])[0]
        over = [i for i, m in enumerate(names) if rank[m] < rank[n] and strokes.group(m) != strokes.group(n)]
        no_hair = [i for i, m in enumerate(names) if m.startswith("-")]  # what a flower hides nobody knows
        left, right, tip = strokes.rim(cut, k, line, box, above=over + no_hair)
        all_left, all_right, _ = strokes.rim(cut, k, line, box, only=over)
        out[n] = {
            "tip": tip,
            "bare": strokes.bare(cut, line, box),
            "line": strokes.even(line, 10),
            "left": samples(left),
            "right": samples(right),
            "left_under": samples(all_left, 8),
            "right_under": samples(all_right, 8),
        }
    return out
