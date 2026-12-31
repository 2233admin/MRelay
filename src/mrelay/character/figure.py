# SPDX-License-Identifier: GPL-3.0-only
"""Build a body from numbers read off a drawing: joints, and how wide and deep it is there. No bpy.

It is no changed copy of another body. Half of it is one net of quads: the trunk is a column of rings, arm and leg
start from openings in it, four fingers and a thumb from the palm. The bones come from the same joints, so they lie
where the limbs are.

Metres; x to her left, y back, z up from the ground. A drawn figure stands in any pose: the arms go where its joints are."""

from __future__ import annotations

import itertools

import numpy as np

HALF = 8  # quads round half the trunk, front to back
ROUND = 16  # points round a limb
ARM = (2, 6)  # columns of the trunk the arm grows from; as many rows
JOINTS = ("neck", "shoulder", "elbow", "wrist", "tip", "hip", "knee", "ankle")

# How wide and deep a slim grown figure is, as shares of the height of its shoulders. A drawing overrides each of them.
TRUNK = {  # share of the way from the hip joint to the shoulder: half width, front, back
    -0.12: (0.116, 0.072, 0.092),
    0.02: (0.119, 0.070, 0.090),
    0.18: (0.107, 0.070, 0.074),
    0.36: (0.083, 0.062, 0.052),
    0.50: (0.079, 0.060, 0.050),
    0.62: (0.088, 0.068, 0.056),
    0.74: (0.098, 0.082, 0.062),
}
LIMBS = {  # name: at which share of the bones (0 its start, 1 the middle joint, 2 its end): half width, front, back
    "arm": {0.0: (0.036, 0.036, 0.036), 0.35: (0.031, 0.033, 0.033), 1.0: (0.024, 0.025, 0.025),
            1.25: (0.026, 0.026, 0.026), 2.0: (0.016, 0.019, 0.019)},
    "leg": {0.12: (0.062, 0.070, 0.074), 0.5: (0.051, 0.058, 0.055), 0.93: (0.038, 0.043, 0.038),
            1.08: (0.037, 0.038, 0.038), 1.32: (0.040, 0.034, 0.048), 1.7: (0.028, 0.027, 0.033),
            2.0: (0.023, 0.025, 0.030)},
}  # fmt: skip
NECK = (0.036, 0.036, 0.036)


class _Net:
    def __init__(self):
        self.points, self.faces = [], []

    def ring(self, points):
        start = len(self.points)
        self.points += [np.asarray(p, float) for p in points]
        return list(range(start, len(self.points)))

    def bridge(self, one, two, closed=True):
        n = len(one)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            self.faces.append([one[i], one[j], two[j], two[i]])

    def cap(self, rim, w, h, bulge):
        """Close a loop round w x h quads; `rim` starts at a corner and runs along the width first."""
        spots = _rim(w, h)
        at = dict(zip(spots, rim, strict=True))
        p = lambda *k: self.points[at[k]]  # noqa: E731
        for i in range(1, w):
            for j in range(1, h):
                u, v = i / w, j / h
                q = ((1 - u) * p(0, j) + u * p(w, j) + (1 - v) * p(i, 0) + v * p(i, h)) / 2
                at[i, j] = self.ring(
                    [q + np.asarray(bulge) * 4 * min(u, 1 - u, 0.25) * 4 * min(v, 1 - v, 0.25)]
                )[0]
        self.faces += [
            [at[i, j], at[i + 1, j], at[i + 1, j + 1], at[i, j + 1]] for i in range(w) for j in range(h)
        ]
        return at


def _rim(w, h):
    return (
        [(i, 0) for i in range(w)] + [(w, j) for j in range(h)]
        + [(i, h) for i in range(w, 0, -1)] + [(0, j) for j in range(h, 0, -1)]
    )  # fmt: skip


def _table(rows, at):
    keys = np.array(sorted(rows))
    values = np.array([rows[k] for k in keys], float)
    return np.stack([np.interp(at, keys, values[:, k]) for k in range(3)], -1)


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def _along(chain, t):
    """A place on a bent limb and its direction there, the bend rounded. t: 0 start, 1 middle joint, 2 end."""
    a, b, c = chain
    p = a + (b - a) * t if t <= 1 else b + (c - b) * (t - 1)
    k = np.clip((t - 0.75) / 0.5, 0, 1)
    return p, _unit(_unit(b - a) * (1 - k) + _unit(c - b) * k)


def read(told, unit, ground, middle, side=None):
    """Numbers in metres from what was read off a sheet in pixels.

    `told`: {"joints": {name: [column, row]}, "trunk"/"arm"/"leg": [[row or share, half width, front, back], ...]}; the
    three measures of a section are pixels, null keeps the usual one. `side` {joint: column} in a view that looks to the
    left of the picture tells how far forward a joint is; the first column of it, "axis", is where the body stands.
    `told["bow"]` [[share, pixels]]: how far the leg stands out sideways from the line through its joints."""
    joints = told.get("joints", {})
    if missing := [n for n in JOINTS if n not in joints]:
        raise ValueError(f"joints 还缺 {'、'.join(missing)}：每个写 [列, 行]，取她的左边（图的右边）")
    at = {}
    for name, (x, y) in joints.items():
        deep = (side[name] - side["axis"]) * unit if side and name in side else 0.0
        at[name] = np.array([abs(x - middle) * unit, deep, (ground - y) * unit])
    at["neck"][0] = 0
    if not at["ankle"][2] < at["knee"][2] < at["hip"][2] < at["shoulder"][2] < at["neck"][2]:
        raise ValueError("joints 的高低不对：从上往下要是 neck、shoulder、hip、knee、ankle")
    tall = at["shoulder"][2]
    out = {"joints": {k: v.tolist() for k, v in at.items()}}
    rise = tall - at["hip"][2]

    def table(base, rows, share):
        base = {k: tuple(v * tall for v in row) for k, row in base.items()}
        given = {}
        for key, *measures in rows or ():
            usual = _table(base, share(key))
            given[share(key)] = tuple(
                float(u if m is None else m * unit) for m, u in zip(measures, usual, strict=True)
            )
        if not given:
            return base
        # What lies between and beyond the read sections keeps its form and takes their size.
        keys = sorted(given)
        grow = np.array([np.array(given[k]) / _table(base, k) for k in keys])
        near = lambda k: [np.interp(k, keys, grow[:, c]) for c in range(3)]  # noqa: E731
        whole = {k: tuple(float(a * b) for a, b in zip(row, near(k), strict=True)) for k, row in base.items()}
        whole = {k: v for k, v in whole.items() if min(abs(k - g) for g in keys) > 0.05}
        return whole | given

    out["trunk"] = table(TRUNK, told.get("trunk"), lambda row: ((ground - row) * unit - at["hip"][2]) / rise)
    out["arm"] = table(LIMBS["arm"], told.get("arm"), float)
    out["leg"] = table(LIMBS["leg"], told.get("leg"), float)
    if told.get("bow"):
        out["bow"] = [[float(k), float(v) * unit] for k, v in sorted(told["bow"])]
    neck = told.get("neck") or [None] * 3
    # The hips are at least as wide as the legs that come out of them.
    for share in [k for k in out["trunk"] if k < 0.1]:
        wide, *deep = out["trunk"][share]
        out["trunk"][share] = (max(wide, at["hip"][0] + 0.97 * float(_table(out["leg"], 0.25)[0])), *deep)
    out["neck"] = [float(n * tall if m is None else m * unit) for m, n in zip(neck, NECK, strict=True)]
    out["heel"] = max(float(told.get("heel") or 0) * unit, 0.0)
    if told.get("foot"):
        out["foot"] = float(told["foot"]) * unit
    return out


def _section(size, turn, power=0.9):
    """(sideways, back) of a rounded section; `turn` 0 is the front, half a turn the back."""
    wide, front, back = size
    s, c = np.sin(turn), np.cos(turn)
    side = np.sign(s) * np.abs(s) ** power * wide
    deep = np.where(c > 0, -(np.abs(c) ** power) * front, np.abs(c) ** power * back)
    return side, deep


def build(n):
    """(points, quads, marks) of half a body; `marks`: the rim of the neck, the finger tips."""
    at = {k: np.array(v, float) for k, v in n["joints"].items()}
    net, marks = _Net(), {}
    trunk = {float(k): tuple(v) for k, v in n["trunk"].items()}
    rise = at["shoulder"][2] - at["hip"][2]
    turn = np.linspace(0, np.pi, HALF + 1)
    arm = _table({float(k): tuple(v) for k, v in n["arm"].items()}, 0.0)
    pit, top = at["shoulder"][2] - 1.35 * arm[0], at["shoulder"][2] + 0.95 * arm[0]
    neck_low = at["neck"][2]
    lean = lambda z: float(np.interp(z, [at["hip"][2], neck_low], [at["hip"][1], at["neck"][1]]))  # noqa: E731

    # The trunk from below upwards.
    low = at["hip"][2] - 0.10 * rise
    crotch = at["hip"][2] - 0.20 * rise
    rows, rings = np.r_[np.linspace(low, pit, 9), np.linspace(pit, top, 5)[1:]], []
    last_low = _table(trunk, (pit - at["hip"][2]) / rise)
    inner = max(at["shoulder"][0] - 0.35 * arm[0], 0.6 * at["shoulder"][0])
    for z in rows:
        size = np.array(_table(trunk, (z - at["hip"][2]) / rise))
        if z > pit:
            t = (z - pit) / (top - pit)
            size[0] = last_low[0] * (1 - t) + inner * t
            size[1:] = last_low[1:] * (1 - 0.42 * t**1.5)
        x, y = _section(size, turn)
        up = (
            0.035 * rise * np.sin(turn) * (z == rows[0])
        )  # the crease between leg and belly climbs to the side
        rings.append(net.ring(np.stack([x, y + lean(z), z + up], 1)))
    a, b = ARM
    first = len(rows) - 5
    for k, (one, two) in enumerate(itertools.pairwise(rings)):
        if k < first:
            net.bridge(one, two, closed=False)
        else:
            net.bridge(one[: a + 1], two[: a + 1], closed=False)
            net.bridge(one[b:], two[b:], closed=False)
    size = np.array([inner, *(last_low[1:] * 0.58)])
    ring = rings[-1]
    neck = np.array(n["neck"])
    end = at.get("head", at["neck"] + [0, 0, 0.35 * rise])
    for t in (0.35, 0.7, 1.0):
        z = top + (neck_low - top) * t
        now = size * (1 - t) ** 1.3 + neck * (1 - (1 - t) ** 1.3)
        x, y = _section(now, turn)
        new = net.ring(np.stack([x, y + lean(z), np.full(HALF + 1, z)], 1))
        net.bridge(ring, new, closed=False)
        ring = new
    for t in (0.5, 1.0):
        spot = at["neck"] + (end - at["neck"]) * t
        x, y = _section(neck, turn)
        up = np.full(HALF + 1, spot[2])
        if t == 1.0 and "rim" in n:  # the head begins higher behind than under the chin
            up = np.interp(y + spot[1], *np.array(n["rim"], float).T)
        new = net.ring(np.stack([x, y + spot[1], up], 1))
        net.bridge(ring, new, closed=False)
        ring = new
    marks["neck"] = ring

    # The arm: its rim starts at the lower front corner of the opening and runs back along the lower edge.
    grid = _rim(b - a, 4)
    rim = [rings[first + j][a + i] for i, j in grid]
    around = np.array([np.arctan2(j - 2, i - 2) for i, j in grid])  # sideways is back, upwards is up
    chain = [at["shoulder"], at["elbow"], at["wrist"]]
    table = {float(k): tuple(v) for k, v in n["arm"].items()}

    def frame(way):
        back = _unit(np.array([0, 1.0, 0]) - way * way[1])
        return back, np.cross(way, back) * (1 if np.cross(way, back)[2] >= 0 else -1)

    last = rim
    for t in (0.12, 0.3, 0.55, 0.85, 1.0, 1.15, 1.4, 1.7, 1.93):
        p, way = _along(chain, t)
        back, up = frame(way)
        wide, front, behind = _table(table, t)
        deep = np.where(np.cos(around) < 0, front, behind)
        new = net.ring(p + np.outer(np.cos(around) * deep, back) + np.outer(np.sin(around) * wide, up))
        net.bridge(last, new)
        last = new
    marks["fingers"] = _hand(net, last, grid, at["wrist"], at["tip"], _table(table, 2.0), frame)

    # The leg: the outer half of its rim is the lower edge of the trunk, the inner half lies on the middle.
    front, back = net.points[rings[0][0]], net.points[rings[0][-1]]
    t = np.linspace(0, np.pi, ROUND - HALF + 1)[1:-1]
    seam = np.stack(
        [
            0 * t,
            (front[1] + back[1]) / 2 + (back[1] - front[1]) / 2 * np.cos(t),
            low - (low - crotch) * np.sin(t),
        ],
        1,
    )
    last = [*rings[0], *net.ring(seam)]
    chain = [at["hip"], at["knee"], at["ankle"]]
    table = {float(k): tuple(v) for k, v in n["leg"].items()}
    even = np.linspace(0, 2 * np.pi, ROUND, endpoint=False)
    start = np.clip((at["hip"][2] - crotch) / (at["hip"][2] - at["knee"][2]) + 0.05, 0.1, 0.6)
    for t in (*np.linspace(start, 0.82, 5), 0.93, 1.0, 1.08, 1.2, 1.35, 1.52, 1.72, 1.9, 2.0):
        p, _ = _along(chain, t)
        if n.get("bow"):
            p[0] += np.interp(t, *np.array(n["bow"], float).T)
        x, y = _section(_table(table, t), even, 1.0)
        spots = np.stack([p[0] + x, p[1] + y, np.full(ROUND, p[2])], 1)
        spots[:, 0] = np.maximum(spots[:, 0], 0.004 * at["hip"][2])  # legs touch, they do not cross
        new = net.ring(spots)
        net.bridge(last[::-1], new[::-1])
        last = new
    _foot(
        net,
        last,
        at["ankle"],
        _table(table, 2.0),
        n.get("foot") or 0.185 * at["shoulder"][2],
        n.get("heel", 0.0),
    )
    faces = np.array(net.faces)
    used, faces = np.unique(faces, return_inverse=True)  # the points inside the openings go
    p = np.array(net.points)[used]
    p[np.abs(p[:, 0]) < 1e-7, 0] = 0
    marks = {k: np.searchsorted(used, v).tolist() for k, v in marks.items()}
    return p, faces.reshape(-1, 4), marks


def _hand(net, last, grid, wrist, tip, size, frame):
    """Palm, four fingers and a thumb. Column i of the rim is a place across the palm, row j one through it."""
    long, way = np.linalg.norm(tip - wrist), _unit(tip - wrist)
    back, up = frame(way)
    wide, thick = 0.215 * long, min(0.085 * long, size[0])
    u, v = np.array([(i / 2 - 1, j / 2 - 1) for i, j in grid]).T
    square = np.maximum(np.abs(u), np.abs(v))
    flat = np.hypot(u, v)
    rings = [last]
    for t, w, h in ((0.12, 0.8, 1.0), (0.24, 0.95, 1.0), (0.37, 1.0, 0.95), (0.5, 0.98, 0.8)):
        k = square / flat * (1 - 0.35 * t) + 0.35 * t  # from round to the shape of a palm
        spot = wrist + way * long * t
        rings.append(net.ring(spot + np.outer(u * k * wide * w, back) + np.outer(v * k * thick * h, up)))
    place = {q: k for k, q in enumerate(grid)}
    gap = [place[0, 1], place[0, 2], place[0, 3]]  # the front edge of the palm, where the thumb grows
    for r, (one, two) in enumerate(itertools.pairwise(rings)):
        for i in range(ROUND):
            j = (i + 1) % ROUND
            if r in (1, 2) and {i, j} <= set(gap):
                continue
            net.faces.append([one[i], one[j], two[j], two[i]])
    hole = [
        *(rings[1][k] for k in gap), rings[2][gap[2]], *(rings[3][k] for k in gap[::-1]), rings[2][gap[0]],
    ]  # fmt: skip
    hole = [hole[0], *hole[:0:-1]]  # the way round that turns the thumb's outside out
    p = np.array([net.points[k] for k in hole])
    middle, aim = p.mean(0), _unit(way * 0.78 - back * 0.62 - up * 0.12)
    a, b = _unit(way - aim * (way @ aim)), np.cross(aim, _unit(way - aim * (way @ aim)))
    off = p - middle
    angle = np.arctan2(off @ b, off @ a)
    ring = hole
    for t, r in ((0.09, 0.062), (0.2, 0.05), (0.31, 0.046), (0.375, 0.034)):
        new = net.ring(
            middle + aim * long * t + long * r * (np.outer(np.cos(angle), a) + np.outer(np.sin(angle), b))
        )
        net.bridge(ring, new)
        ring = new
    net.cap(ring, 2, 2, aim * long * 0.012)
    tips = [ring[0]]

    # The end of the palm is a net of 4 x 4 quads without faces: every column of it becomes a finger.
    start = len(net.faces)
    spots = net.cap(rings[-1], 4, 4, way * long * 0.012)
    del net.faces[start:]
    cross = _rim(1, 4)
    for i, (reach, turn) in enumerate(((0.9, -0.09), (1.0, -0.02), (0.95, 0.04), (0.76, 0.12))):
        ring = [spots[i + a, b] for a, b in cross]
        root = np.mean([net.points[k] for k in ring], axis=0)
        aim = _unit(way + back * turn)
        side = _unit(back - aim * (back @ aim))
        angle = np.array(
            [np.arctan2((b - 2) / 2, (2 * a - 1) * (1 - 0.35 * abs(b - 2) / 2)) for a, b in cross]
        )
        full = reach * long * 0.5
        for t, r in ((0.1, 0.05), (0.42, 0.046), (0.52, 0.047), (0.78, 0.042), (0.94, 0.031)):
            new = net.ring(
                root
                + aim * full * t
                + long * r * (np.outer(np.cos(angle), side) + np.outer(np.sin(angle), up))
            )
            net.bridge(ring, new)
            ring = new
        at = dict(zip(cross, ring, strict=True))
        net.faces += [[at[0, j], at[1, j], at[1, j + 1], at[0, j + 1]] for j in range(4)]
        tips.append(ring[0])
    return tips


def _foot(net, last, ankle, size, long, heel):
    """A closed foot without toes: the rings turn from lying flat to facing forward, over a heel if she wears one."""
    wide, _front, back = size
    high = ankle[2]
    heel = min(heel, 0.75 * high)
    behind = ankle[1] + back
    turn = np.linspace(0, 2 * np.pi, ROUND, endpoint=False)
    sole = lambda s: heel * np.clip(1 - (s - 0.25) / 0.45, 0, 1)  # noqa: E731  how high the sole is, heel to toe
    body = high - heel
    rows = (  # top (share of the length from the heel, height), bottom, half width
        ((0.36, heel + 0.80 * body), (0.015, heel + 0.55 * body), 1.02),
        ((0.44, heel * 0.86 + 0.66 * body), (0.02, heel + 0.16 * body), 1.08),
        ((0.54, heel * 0.62 + 0.52 * body), (0.16, sole(0.16)), 1.15),
        ((0.65, heel * 0.36 + 0.42 * body), (0.42, sole(0.42) + 0.05 * body), 1.3),
        ((0.76, heel * 0.14 + 0.34 * body), (0.68, sole(0.68)), 1.55),
        ((0.88, 0.27 * body), (0.86, 0.0), 1.5),
        ((0.965, 0.19 * body), (0.965, 0.015 * body), 1.1),
    )
    for (ts, tz), (bs, bz), w in rows:
        top = np.array([behind - ts * long, tz])
        low = np.array([behind - bs * long, bz])
        middle, half = (top + low) / 2, (top - low) / 2
        c, s = np.cos(turn), np.sin(turn)
        spots = np.stack([ankle[0] + s * wide * w, middle[0] + c * half[0], middle[1] + c * half[1]], 1)
        new = net.ring(spots)
        net.bridge(last[::-1], new[::-1])
        last = new
    start = len(net.faces)
    net.cap(last, 4, 4, [0, -0.02 * long, 0])
    net.faces[start:] = [f[::-1] for f in net.faces[start:]]


def bones(n):
    """{name: (parent, head, tail)} as `garment.JOINTS` has them, in metres and where this body has its joints."""
    at = {k: np.array(v, float) for k, v in n["joints"].items()}
    hip, neck = at["hip"] * [0, 1, 1], at["neck"]
    rise = neck - hip
    head = at.get("head", [*neck, 0, 0, 0.12 * rise[2]])
    crown = at.get("crown", [*head, 0, 0, 0.45 * rise[2]])
    chest = hip + rise * 0.55
    toe = at["ankle"] * [1, 1, 0] + [0, -0.11 * at["shoulder"][2], 0.012 * at["shoulder"][2]]
    ends = {
        "hips": (None, hip + rise * 0.06, hip + rise * 0.24), "spine": ("hips", hip + rise * 0.24, chest),
        "chest": ("spine", chest, neck), "neck": ("chest", neck, head), "head": ("neck", head, crown),
        "shoulder.L": ("chest", at["shoulder"] * [0.2, 1, 1], at["shoulder"]),
        "upper_arm.L": ("shoulder.L", at["shoulder"], at["elbow"]),
        "forearm.L": ("upper_arm.L", at["elbow"], at["wrist"]), "hand.L": ("forearm.L", at["wrist"], at["tip"]),
        "thigh.L": ("hips", at["hip"], at["knee"]), "shin.L": ("thigh.L", at["knee"], at["ankle"]),
        "foot.L": ("shin.L", at["ankle"], toe),
    }  # fmt: skip
    return {k: (parent, a.tolist(), b.tolist()) for k, (parent, a, b) in ends.items()}
