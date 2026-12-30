# SPDX-License-Identifier: GPL-3.0-only
"""A lock of hair as a surface that can take any form but an ugly one.

What makes hair look broken is left out of what the numbers can say, instead of being searched for afterwards. The middle
line lies in one plane and turns as much as it likes wherever it likes, but only ever one way: every number of `bend` is
at least 0, so from every side the line is a plain arc and never an S. The width grows to one place and only shrinks
after it, in the end straight down to the point. A sheet is several locks from one root; two neighbours share their side
down to the notch between them. Below it each is a tooth cut from the sheet: what lies between its side and its middle
line shrinks evenly to nothing, so its sides turn as the middle line does and cannot make an S either.

    where  tip      [x, y, z] of the point
    bend   bend     BENDS numbers, 0 or more: how many degrees the line turns in each stretch from the root to the point
           roll     to which side it bows, in degrees: 0 straight away from the head, 90 to the right as one sees
                    it, 180 toward the head, as a strand that hangs free may
    lean   tilt     [at the root, at the point], how far the leaf is turned about its line, in degrees: 0 lies flat on the
                    head, more turns its right side away from the head
    width  wide     at the widest place
           peak     where that is, 0.3 to 0.6 of the length
           taper    0.5 to 0.8 of the length: from there on it narrows in a straight line, before that it rounds off
    point  sweep    -0.4 to 0.4: a point cut from the sheet swings to the left or to the right like a sabre, one side
                    hollow and the other round; 0 is a straight wedge
"""

import numpy as np

from .cage import POINT, _bend, _close, shading, tip_ends, together, wiring

BENDS = 7
KEYS = {
    "bend": BENDS,
    "roll": 1,
    "tilt": 2,
    "wide": 1,
    "peak": 1,
    "taper": 1,
    "sweep": 1,
}  # and how many numbers each has
# Near the root a lock may turn hard, to come over the parting; from the middle on it only swings: more would be a curl.
SWING = [90, 90, 60, 35, 35, 35, 35]
LEAN = [35, 20]  # a lock lies flat: leaning more at its point it would cut through the one beside it
LOW = {
    "bend": 0,
    "roll": -270,
    "tilt": [-LEAN[0], -LEAN[1]],
    "wide": 0.03,
    "peak": 0.3,
    "taper": 0.5,
    "sweep": -0.4,
}
HIGH = {"bend": SWING, "roll": 270, "tilt": LEAN, "wide": 2.5, "peak": 0.6, "taper": 0.8, "sweep": 0.4}
USUAL = {
    "bend": [12.0] * BENDS,
    "roll": 0.0,
    "tilt": [0.0, 0.0],
    "wide": 0.4,
    "peak": 0.45,
    "taper": 0.62,
    "sweep": 0.0,
}
ROUND = 0.14  # how far the sides lie behind the middle, as a share of the width: a flat leaf, neither paper nor a roof
BROAD = 0.17  # from about this width on a lock no longer rises higher: a broad one is a piece of the sheet, not a melon slice
APART = 0.87  # neighbours go their own way after this share of the shorter one at the latest
GIVES = (
    0.01  # a middle line that bows by this share of its length the other way takes all sweep out of a point
)
STEPS = 48  # of the line that the arc is added up over
SPARE = 0.3  # of its width a lock keeps at least where its neighbours lie over it
EVEN = 0.3  # of the way from the root, so far neighbours rise off the head together
LEAF = 0.85  # by so much it is thinner at its sides
THICK = 0.05  # a lock is this deep, less where it is narrow


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def outward(points, center):
    """Which way is out of the head: from its middle above it, level below it."""
    p = np.asarray(points, float)
    base = np.stack(
        [
            np.full(p.shape[:-1], center[0]),
            np.full(p.shape[:-1], center[1]),
            np.minimum(p[..., 2], center[2]),
        ],
        -1,
    )
    return _unit(p - base)


def middle(root, blade, center):
    """The middle line: STEPS + 1 points at even steps from the root to the point."""
    start, end = np.asarray(root, float), np.asarray(blade["tip"], float)
    s = (np.arange(STEPS) + 0.5) / STEPS
    # How fast it turns runs evenly from the middle of one stretch to the next, and is nowhere below 0.
    pace = np.interp(s, (np.arange(BENDS) + 0.5) / BENDS, blade["bend"])
    way = np.radians(np.cumsum(pace) * BENDS / STEPS)
    flat = np.vstack([[0, 0], np.cumsum(np.stack([np.cos(way), np.sin(way)], 1), 0)])
    far = flat[-1]
    size = far @ far
    along, off = flat @ far / size, (flat[:, 1] * far[0] - flat[:, 0] * far[1]) / size
    chord = end - start
    ahead = _unit(chord)
    out = outward((start + end) / 2, center)
    out = _unit(out - (out @ ahead) * ahead)
    side = np.cross(out, ahead)  # to the right for someone who looks at the lock from outside
    roll = np.radians(blade["roll"])
    bow = np.cos(roll) * out + np.sin(roll) * side
    return start + along[:, None] * chord - off[:, None] * bow * np.linalg.norm(chord)


def width(blade, t):
    """How wide the lock is at these shares of its length."""
    t, peak = np.clip(np.asarray(t, float), 0, 1), blade["peak"]
    rise = np.sin(np.pi / 2 * np.minimum(t / peak, 1) ** 0.55)
    x, soft = np.clip((t - peak) / (1 - peak), 0, 1), max((blade["taper"] - peak) / (1 - peak), 0.1)
    fall = np.where(x < soft, 1 - x * x / soft / (2 - soft), (1 - x) / (1 - soft / 2))  # round, then straight
    return POINT + (blade["wide"] - POINT) * np.where(t < peak, rise, fall)


class Leaf:
    """The skin of one blade as a function: `at(u, t)` with u from -1, its left side, to 1, and t from root to point."""

    def __init__(self, root, blade, center):
        self.blade, self.line = blade, middle(root, blade, center)
        way = _unit(np.gradient(self.line, axis=0))
        out = outward(self.line, center)
        out = _unit(out - (out * way).sum(1, keepdims=True) * way)
        side, lean = np.cross(out, way), np.radians(np.linspace(*blade["tilt"], STEPS + 1))[:, None]
        self.side = side * np.cos(lean) + out * np.sin(lean)
        self.out = out * np.cos(lean) - side * np.sin(lean)
        self.length = float(np.linalg.norm(np.diff(self.line, axis=0), axis=1).sum())

    def _row(self, a, t):
        at = np.clip(np.asarray(t, float), 0, 1) * STEPS
        i = np.minimum(at.astype(int), STEPS - 1)
        k = (at - i)[..., None]
        return a[i] * (1 - k) + a[i + 1] * k

    def at(self, u, t):
        u = np.asarray(u, float)
        wide = width(self.blade, t)[..., None] if np.ndim(t) else width(self.blade, t)
        u = u[..., None] if np.ndim(t) else u
        side, out = self._row(self.side, t), self._row(self.out, t)
        return self._row(self.line, t) + side * wide * u / 2 - out * bulge(wide) * u * u

    def edge(self, sign, count=STEPS + 1):
        return self.at(np.full(count, float(sign)), np.linspace(0, 1, count))


def _step(a, t):
    """The points of a line at these shares of its length."""
    at = np.clip(np.asarray(t, float), 0, 1) * (len(a) - 1)
    i = np.minimum(at.astype(int), len(a) - 2)
    return a[i] + (at - i)[..., None] * (a[i + 1] - a[i])


def tooth(line, start, spot, t, hollow=0.0):
    """The side of a lock below its notch, which lies at `spot`, `start` of the way to the point, at the shares `t` of its
    middle `line`. What is between the two keeps its direction and shrinks evenly: so the side bends exactly as the
    middle line does, only ever one way. `hollow` draws it in (above 0) or rounds it (below 0), which bends it one way
    too; where the middle line bends the other way it gives in, or the two together would make an S."""
    off, low = spot - _step(line, start), np.linspace(start, 1, 3)
    ends = _step(line, low)
    bow = (
        ((ends[0] + ends[2]) / 2 - ends[1]) @ _unit(off) / max(float(np.linalg.norm(ends[2] - ends[0])), 1e-9)
    )
    hollow = hollow * min(max(1 + np.sign(hollow) * bow / GIVES, 0), 1)
    left = np.clip((1 - np.asarray(t, float)) / (1 - start), POINT, 1) ** (1 + hollow)
    return _step(line, t) + left[:, None] * off


def mirrored(blade, axis=0.0):
    """The same blade on the other side of the parting at x = `axis`."""
    x, y, z = blade["tip"]
    return blade | {
        "tip": [2 * axis - x, y, z],
        "roll": -blade["roll"],
        "tilt": [-x for x in blade["tilt"]],
        "sweep": -blade.get("sweep", 0.0),
    }


def read(sheet):
    """A sheet as it is written in a recipe, checked: {"root": [x, y, z], "blades": [{"name", "tip", ...}], "notches":
    [how far from the root two neighbours part], "axis"?: where left and right mirror, "mirror"?: true, "rename"?:
    [old, new], "but"?: {name: in what this side differs}}. Returns (root, blades, notches, axis)."""
    if not isinstance(sheet, dict) or set(sheet) - {
        "root",
        "blades",
        "notches",
        "axis",
        "mirror",
        "rename",
        "but",
    }:
        raise ValueError('一张 sheet 写 {"root": [x, y, z], "blades": [...], "notches": [...]}')
    axis = float(sheet.get("axis", 0.0))
    blades = [dict(b) for b in sheet["blades"]]
    own = {b.get("name"): b for b in blades if "twin" not in b}
    for k, b in enumerate(blades):  # a left one says only in what it differs from the right one
        if "twin" in b:
            if b["twin"] not in own:
                raise ValueError(f"twin 里没有叫 {b['twin']} 的刀，有 {sorted(map(str, own))}")
            other = {n: x for n, x in b.items() if n != "twin"}
            blades[k] = mirrored({k: USUAL[k] for k in ("roll", "tilt")} | own[b["twin"]], axis) | other
    notches = [float(x) for x in sheet.get("notches", [])]
    if not blades or len(notches) != len(blades) - 1 or any(x <= 0 for x in notches):
        raise ValueError(f"{len(blades)} 把刀之间要有 {max(len(blades) - 1, 0)} 个 notches，都大于 0")
    for b in blades:
        if extra := set(b) - {"name", "tip", *KEYS}:
            raise ValueError(f"刀里不认识的字段：{sorted(extra)}，可用 {['name', 'tip', *KEYS]}")
        if len(b.get("tip", ())) != 3:
            raise ValueError("每把刀要有 tip: [x, y, z]")
        for key, count in KEYS.items():
            told = np.array(b.get(key, USUAL[key]), float)
            if told.shape != (() if count == 1 else (count,)):
                raise ValueError(f"{b.get('name')} 的 {key} 要 {count} 个数")
            if (told < np.array(LOW[key]) - 1e-3).any() or (told > np.array(HIGH[key]) + 1e-3).any():
                raise ValueError(
                    f"{b.get('name')} 的 {key} 是 {told.tolist()}，只能在 {LOW[key]} 到 {HIGH[key]}"
                )
            b[key] = told.tolist()
    root = [float(x) for x in sheet["root"]]
    if sheet.get("mirror"):
        root = [2 * axis - root[0], *root[1:]]
        old, new = sheet.get("rename", ["", ""])
        blades = [
            mirrored(b, axis) | {"name": str(b.get("name", "")).replace(old, new, 1)} for b in blades[::-1]
        ]
        notches = notches[::-1]
        if but := sheet.get("but"):
            if lost := set(but) - {b["name"] for b in blades}:
                raise ValueError(f"but 里没有这些束：{sorted(lost)}")
            told = {
                "root": root,
                "blades": [b | but.get(b["name"], {}) for b in blades],
                "notches": notches,
                "axis": axis,
            }
            return read(told)
    return root, blades, notches, axis


def _paces(count, cuts, lengths, step):
    """For every blade the distance from the root of its left and its right side at every row: two arrays. A seam has the
    same rows on both sides, and its notch lies on one of them."""
    turns = [max(1, round(c / step)) for c in cuts]
    out = []
    for k in range(count):
        ends = [(cuts[j], turns[j]) if 0 <= j < len(cuts) else None for j in (k - 1, k)]
        known = [e for e in ends if e]
        least = max((r for _, r in known), default=0)
        far = max((c for c, _ in known), default=0)
        rows = max(least + max(2, round((lengths[k] - far) / step)), 3)
        sides = []
        for e in ends:
            at = np.arange(rows + 1, dtype=float)
            if e is None and known:
                e = known[0]  # the free side keeps pace with the other
            if e is None:
                sides.append(at / rows * lengths[k])
            else:
                sides.append(np.interp(at, [0, e[1], rows], [0, min(e[0], 0.97 * lengths[k]), lengths[k]]))
        out.append(sides)
    return out, turns


def _marks(rows, loops):
    """Where the rows of the finished mesh lie, counted in rows of the low one. The first and the last get closer rows:
    there a lock widens and closes so fast that a subdivision would otherwise round it off."""
    if loops == 1:
        return np.arange(rows + 1.0)
    ends = np.array([0.25, 0.5]) / loops
    return np.unique(np.r_[np.arange(rows * loops + 1) / loops, ends, rows - ends])


def _smooth(count):
    """The matrix that turns `count` points at even steps into the plain curve nearest to them, both ends kept: a third
    degree has no room for a wobble. What lies near the root counts little, there everything is crowded."""
    s = np.linspace(0, 1, count)
    chord = np.zeros((count, count))
    chord[:, 0], chord[:, -1] = 1 - s, s
    basis = (s * (1 - s))[:, None] * np.stack([1 - s, s], 1)
    return chord + basis @ np.linalg.pinv(basis * s[:, None]) @ np.diag(s) @ (np.eye(count) - chord)


SEAM = _smooth(33)  # a seam in even steps from the root to its notch


def plain(seam, one, two):
    """A seam without its wobbles. It runs beside the middle lines `one` and `two` of its locks at the same steps, and only
    how far beside is made even: a plain curve by itself would cut the corner where they rise from the root, and every
    seam would be a pleat there."""
    base = (one + two) / 2
    return base + SEAM @ (seam - base)


def _seams(leaves, cuts, turns, center):
    """Where neighbours meet: for every seam 33 points in even steps from the root to its notch, on one plain curve half
    way between its two sides. Where locks lie over each other so far that a seam would pass the next one, the skin would
    turn back on itself: there the seams give way to each other until every lock keeps SPARE of its width."""
    edge = lambda k, sign, d: leaves[k].at(np.full(len(d), float(sign)), np.minimum(d / leaves[k].length, 1))  # noqa: E731
    out = [
        (edge(j, 1, d) + edge(j + 1, -1, d)) / 2
        for j, d in enumerate(np.linspace(0, cut, 33) for cut in cuts)
    ]
    for _ in range(40):
        most, pushed = (
            0.0,
            [np.zeros_like(line) for line in out],
        )  # all at once, so that left and right come out the same
        for k, leaf in enumerate(leaves):
            near = [j for j in (k - 1, k) if 0 <= j < len(cuts)]
            if not near:
                continue
            rows = np.linspace(
                0, max(turns[j] for j in near), 65
            )  # a row of the lock ends on the same row of both seams
            known = {}
            for j, sign in ((k - 1, -1), (k, 1)):
                other = near[0] if j not in near else j
                share = np.minimum(rows / turns[other], 1)
                far = share * cuts[other]
                known[sign] = edge(k, sign, far) if j not in near else _along(out[j], share)
            t = np.mean([np.minimum(rows / turns[j], 1) * cuts[j] for j in near], 0) / leaf.length
            # Close to the root there is no room for all: the share of a lock grows with the way from there.
            side, least = (
                leaf._row(leaf.side, t),
                np.minimum(SPARE * width(leaf.blade, t), 0.08 * t * leaf.length),
            )
            lack = np.maximum(least - ((known[1] - known[-1]) * side).sum(1), 0)
            for j in near:
                here = np.linspace(0, turns[j], 33)
                push = np.interp(here, rows, lack)[:, None] * np.stack(
                    [np.interp(here, rows, side[:, c]) for c in range(3)], 1
                )
                pushed[j] += (1 if j == k else -1) * push / len(near)
            most = max(most, float(lack.max()))
        out = [line + push for line, push in zip(out, pushed, strict=True)]
        if most < 1e-4:
            break
    share = np.linspace(0, 1, 33)[:, None] * np.array(cuts)[None]
    out = [
        plain(
            line, *(_step(leaves[k].line, np.minimum(share[:, j] / leaves[k].length, 1)) for k in (j, j + 1))
        )
        for j, line in enumerate(out)
    ]
    # Near the whorl all of them run side by side: there they rise off the head as one, or every step shows as a line.
    far = [np.linspace(0, cut, 33) for cut in cuts]
    high = [np.linalg.norm(line - center, axis=1) for line in out]
    for _ in range(8 if len(cuts) > 2 else 0):
        old = [h.copy() for h in high]
        for j in range(1, len(cuts) - 1):
            near = (np.interp(far[j], far[j - 1], old[j - 1]) + np.interp(far[j], far[j + 1], old[j + 1])) / 2
            much = np.clip(1 - far[j] / (EVEN * leaves[j].length), 0, 1)
            high[j] = old[j] + 0.5 * much * (near - old[j])
    return [
        center + (line - center) * (h / np.linalg.norm(line - center, axis=1))[:, None]
        for line, h in zip(out, high, strict=True)
    ]


def _along(line, share):
    """Points of a line in even steps at these shares of it."""
    s = np.linspace(0, 1, len(line))
    return np.stack([np.interp(share, s, line[:, c]) for c in range(3)], 1)


def _along_far(line, far, count):
    """`count` points of a line in steps of the same length; `far` is how far its points are from its start."""
    at = np.linspace(0, far[-1], count)
    return np.stack([np.interp(at, far, line[:, c]) for c in range(3)], 1)


def bulge(wide):
    """How high a lock of this width rises over its sides: a narrow one is a leaf, a broad one lies as flat as the head."""
    return ROUND * wide / np.sqrt(1 + (wide / BROAD) ** 2)


def _laid(sheet, center, step=0.24, form=False):
    """What a sheet is built from: (blades, leaves, notches as they can be, paces, turns, seams)."""
    root, blades, notches, axis = read(sheet)
    center = np.array([axis, *center[1:]], float)  # so that twins come out the same
    leaves = [Leaf(root, b, center) for b in blades]
    lengths = [x.length for x in leaves]
    cuts = [
        min(c, APART * min(lengths[k], lengths[k + 1]))
        if not form
        else 0.95 * min(lengths[k], lengths[k + 1])
        for k, c in enumerate(notches)
    ]
    paces, turns = _paces(len(blades), cuts, lengths, step)
    return blades, leaves, cuts, paces, turns, _seams(leaves, cuts, turns, center)


def pleats(sheet, center, share=0.2):
    """{(lock, lock): how deep the seam between them lies under the straight line from one middle to the other}, in units,
    in this `share` of it from the root. A sheet bends round the head, so there every seam lies over that line or on it;
    farther down a lock may lie over the next one, and the seam under both."""
    blades, leaves, cuts, _, _, seams = _laid(sheet, center)
    out = {}
    for j, seam in enumerate(seams):
        far = np.linspace(0, cuts[j], len(seam))
        a, b = (_step(leaves[k].line, np.minimum(far / leaves[k].length, 1)) for k in (j, j + 1))
        over = b - a
        between = np.clip(((seam - a) * over).sum(1) / np.maximum((over * over).sum(1), 1e-9), 0, 1)
        up = outward((a + b) / 2, center)
        up = _unit(up - (up * _unit(over)).sum(1, keepdims=True) * _unit(over))
        deep = (((a + between[:, None] * over) - seam) * up).sum(1)[: int(share * len(seam)) + 1]
        out[str(blades[j].get("name", j + 1)), str(blades[j + 1].get("name", j + 2))] = float(deep.max())
    return out


def build(sheet, center, loops=1, step=0.24, form=False):
    """(verts, faces, creases, owner, measured, lines) of one sheet as a closed mesh, like `cage.build`. More `loops` put
    more points on the same surface: the form cannot change. `form` leaves out all notches: the large shape alone."""
    blades, leaves, cuts, paces, turns, seams = _laid(sheet, center, step, form)
    names = [str(b.get("name") or k + 1) for k, b in enumerate(blades)]
    front, ups, depth, faces, owner, grids, ends, lines, joined = [], [], [], [], [], [], [], [], {}
    across = 2 * loops
    u = np.linspace(-1, 1, across + 1)
    for k, leaf in enumerate(leaves):
        at = _marks(len(paces[k][0]) - 1, loops)
        rows = len(at) - 1
        left, right = (np.interp(at, np.arange(len(p)), p) for p in paces[k])
        t = (left[:, None] * (1 - u) / 2 + right[:, None] * (1 + u) / 2) / leaf.length
        skin = leaf.at(np.broadcast_to(u, t.shape), t)
        out = _unit(leaf._row(leaf.out, t[:, across // 2]))
        rim = {-1: skin[:, 0].copy(), 1: skin[:, -1].copy()}
        for j, sign, far in ((k - 1, -1, left), (k, 1, right)):
            if not 0 <= j < len(cuts):
                continue
            free = tooth(
                leaf.line, cuts[j] / leaf.length, seams[j][-1], far / leaf.length, sign * blades[k]["sweep"]
            )
            seam = np.where((at <= turns[j])[:, None], _along(seams[j], np.minimum(at / turns[j], 1)), free)
            miss = seam - rim[sign]
            rim[sign] += miss
            skin += miss[:, None] * ((1 + sign * u) / 2)[None, :, None]
        # The lock spans from side to side; it is as round as it is wide now, not as it was before its neighbours came.
        chord = rim[1] - rim[-1]
        wide, was = np.linalg.norm(chord, axis=1), width(blades[k], t[:, across // 2])
        over = _unit(out - (out * _unit(chord)).sum(1, keepdims=True) * _unit(chord))
        skin += (bulge(np.minimum(wide, was))[:, None] * over - bulge(was)[:, None] * out)[:, None] * (
            1 - u * u
        )[None, :, None]
        deep = np.minimum(THICK, 0.35 * width(blades[k], t[:, across // 2])) + 0.004
        grid = np.zeros((rows + 1, across + 1), int)
        for r in range(rows + 1):
            for c in range(across + 1):
                if c == 0 and k and at[r] <= turns[k - 1]:
                    grid[r, c] = grids[k - 1][r, -1]
                    ups[grid[r, c]] = _unit(ups[grid[r, c]] + out[r])
                    depth[grid[r, c]] = min(depth[grid[r, c]], deep[r] * (1 - LEAF))
                    continue
                grid[r, c] = len(front)
                front.append(skin[r, c])
                ups.append(out[r])
                depth.append(deep[r] * (1 - LEAF * u[c] ** 2))  # thin at the sides, or it looks like a board
        for r in range(rows):
            for c in range(across):
                faces.append((grid[r, c], grid[r + 1, c], grid[r + 1, c + 1], grid[r, c + 1]))
                owner.append(k)
        if k:
            joined[f"{names[k - 1]}|{names[k]}"] = [
                int(grid[r, 0]) for r in range(rows + 1) if at[r] <= turns[k - 1]
            ]
        grids.append(grid)
        ends.append((names[k], leaf.line))
        lines.append((skin[:, 0], skin[:, -1], leaf.line))
    faces = [tuple(int(i) for i in f) for f in faces]
    front = np.array(front)
    # The points of a tip all but coincide; what is no wider than POINT may stay so.
    verts, closed, creases = _close(front, faces, np.array(ups), np.array(depth))
    measured = {
        "clumps": len(blades),
        "groups": names,
        "faces": len(faces),
        "tips": len(ends),
        "together": together([(n, line[STEPS // 2 :]) for n, line in ends]),
        "ends": tip_ends(ends),
        "wiring": wiring(front, faces) | {"bend": round(max(_bend(line) for _, line in ends), 1)},
        "folds": {},
        "edges": shading(verts, closed, creases, joined, owner, names),
        "middles": {},
        "gaps": {},
        "roots": 0.0,
        "pole": sorted({int(i) for g in grids for i in g[0]}),
    }
    return verts, closed, creases, owner, measured, lines
