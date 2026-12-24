# SPDX-License-Identifier: GPL-3.0-only
"""Does the body read as a human one? Shape numbers that survive any proportion: where a limb is thickest, which way it
bows, whether bone shows. Read off the smooth surface. Where to look (`at`) and what is human (`range`) are in anatomy.json.

Doll units, facing -y, arms out, palms down. Along a bone 0 is its head and 1 its tail.
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

DATA = json.loads((Path(__file__).parent / "anatomy.json").read_text(encoding="utf-8"))
ROWS = DATA["rows"]
HAND = DATA["hand"]


def joints(points, home, skeleton):
    """The skeleton of the shipped doll moved onto this body: each joint goes with the skin round it."""

    def moved(joint):
        near = np.argsort(np.linalg.norm(home - joint, axis=1))[: DATA["skin_round_joint"]]
        return joint + points[near].mean(0) - home[near].mean(0)

    return {name: tuple(moved(np.array(j, float)) for j in (head, tail)) for name, _, head, tail in skeleton}


class Body:
    """`points`, `faces`: smooth surface. `cage`, `home`: the control points now and as shipped, matched."""

    def __init__(self, points, faces, cage, home, pairs, skeleton):
        self.points, self.cage, self.home, self.links = points, cage, home, pairs
        self.bones = joints(cage, home, skeleton)
        loops = np.array(faces)
        self.pairs = np.unique(
            np.sort(np.stack([loops, np.roll(loops, -1, 1)], 2).reshape(-1, 2), axis=1), axis=0
        )
        self.tree = BVHTree.FromPolygons([tuple(p) for p in points], [tuple(f) for f in faces])
        self.sizes = {}

    def slice(self, centre, way, keep):
        """Points where a plane meets the skin."""
        d = (self.points - centre) @ way
        a, b = d[self.pairs[:, 0]], d[self.pairs[:, 1]]
        hit = (a < 0) != (b < 0)
        t = a[hit] / (a[hit] - b[hit])
        one, two = (self.points[self.pairs[hit, k]] for k in (0, 1))
        q = one + (two - one) * t[:, None]
        q = q[keep(q)]
        if len(q) < 4:
            raise ValueError("这里切不到截面")
        return q

    def cut(self, axis, at, keep):
        return self.slice(np.eye(3)[axis] * at, np.eye(3)[axis], keep)

    def along(self, bone, t):
        """A section across a limb: width, depth (front to back), its front and its back.

        Arms are cut upright with the palm down: `deep` runs front to back, `wide` is thickness.
        """
        if (bone, t) not in self.sizes:
            a, b = self.bones[bone]
            if bone in ("upper_arm.L", "forearm.L"):
                floor = a[2] - DATA["below_arm"]
                q, across = self.cut(0, a[0] + (b[0] - a[0]) * t, lambda q: q[:, 2] > floor), 2
            else:
                q, across = self.cut(2, a[2] + (b[2] - a[2]) * t, lambda q: q[:, 0] > 0), 0
            self.sizes[bone, t] = _size(q, across)
        return self.sizes[bone, t]

    def trunk(self, z):
        inner = self.bones["shoulder.L"][1][0]
        return _size(self.cut(2, z, lambda q: np.abs(q[:, 0]) < inner * DATA["trunk_reach"]), 0)

    def ray(self, start, way):
        hit, *_ = self.tree.ray_cast(Vector(start), Vector(way))
        if hit is None:
            raise ValueError("这里没有表面")
        return np.array(hit)

    @cached_property
    def fingers(self):
        """Index to little, then thumb: where it starts, which way it runs, how long it is, thickness along it."""
        out = []
        for box, count in ((HAND["fingers"], 4), (HAND["thumb"], 1)):
            low, high = np.array(box, float).T
            inside = ((self.home >= low) & (self.home <= high)).all(1)
            groups = _groups(inside, self.links)[:count]
            if len(groups) < count:
                raise ValueError("分不出手指")
            out += sorted(groups, key=lambda g: self.home[g, 1].mean())
        rows = []
        for g in out:
            p, h = self.cage[g], self.home[g]
            order = np.argsort(h[:, 0])
            few = max(4, len(g) // 5)
            root, tip = p[order[:few]].mean(0), p[order[-few:]].mean(0)
            way = (tip - root) / np.linalg.norm(tip - root)
            along = (p - root) @ way
            rows.append({"root": root, "way": way, "from": float(along.min()), "long": float(np.ptp(along))})
        across = [np.linalg.norm(np.cross(self.points - r["root"], r["way"]), axis=1) for r in rows]
        for k, r in enumerate(rows):
            others = [a for j, a in enumerate(across) if j != k and (k < 4) == (j < 4)]
            limit = HAND["reach"] * r["long"]
            near = across[k] < np.minimum(np.min(others, axis=0) if others else np.inf, limit)
            mine = self.points[near]
            far = float(((mine - r["root"]) @ r["way"]).max())
            r["long"] = far - r["from"]
            side = np.cross([0, 0, 1], r["way"])
            side /= np.linalg.norm(side)
            size = []
            for t in np.linspace(*HAND["along"], HAND["steps"]):
                centre = r["root"] + r["way"] * (r["from"] + t * r["long"])
                q = self.slice(
                    centre, r["way"], lambda q, c=centre, w=limit: np.linalg.norm(q - c, axis=1) < w
                )
                rivals = [
                    np.linalg.norm(np.cross(q - o["root"], o["way"]), axis=1) for o in rows[:4] if o is not r
                ]
                own = np.linalg.norm(np.cross(q - r["root"], r["way"]), axis=1)
                q = q[own <= np.min(rivals, axis=0)] if k < 4 else q
                size.append(float(np.ptp(q @ side)))
            r["size"] = np.array(size)
        return rows

    @property
    def web(self):
        """Where the four fingers part, and the wrist, along the arm."""
        roots = [r["root"] + r["way"] * r["from"] for r in self.fingers[:4]]
        a, b = self.bones["hand.L"]
        return float(np.mean(roots, axis=0)[0]), float(a[0] + HAND["crease"] * (b[0] - a[0]))


def _size(q, across):
    low, high = q.min(0), q.max(0)
    wide, deep = high[across] - low[across], high[1] - low[1]
    return {"wide": wide, "deep": deep, "front": low[1], "back": high[1], "mean": (wide * deep) ** 0.5}


def _groups(inside, pairs):
    """Connected groups of the marked points, largest first."""
    label = np.where(inside, np.arange(len(inside)), -1)
    mine = pairs[inside[pairs].all(1)]
    while True:
        low = np.minimum(label[mine[:, 0]], label[mine[:, 1]])
        new = label.copy()
        np.minimum.at(new, mine[:, 0], low)
        np.minimum.at(new, mine[:, 1], low)
        if (new == label).all():
            break
        label = new
    names, count = np.unique(label[inside], return_counts=True)
    return [np.flatnonzero(label == n) for n in names[np.argsort(-count)]]


def _stands_out(b, bone, side, at):
    """How far one side of a limb stands out from the straight line between two places either side, against its depth."""
    low, mid, high = (b.along(bone, t) for t in at)
    line = low[side] + (high[side] - low[side]) * (at[1] - at[0]) / (at[2] - at[0])
    return (line - mid[side] if side == "front" else mid[side] - line) / mid["deep"]


def _over_joint(b, upper, lower, side, up, down):
    """The same at a joint: `up` and `down` are shares of the bones above and below it."""
    one, mid, two = b.along(upper, 1 - up), b.along(lower, 0.0), b.along(lower, down)
    far = [abs(np.linalg.norm(b.bones[n][1] - b.bones[n][0])) * t for n, t in ((upper, up), (lower, down))]
    line = one[side] + (two[side] - one[side]) * far[0] / sum(far)
    return (line - mid[side] if side == "front" else mid[side] - line) / mid["deep"]


def _peak(b, bone, at):
    t = np.linspace(at[0], at[1], int(at[2]))
    return float(t[np.argmax([b.along(bone, float(x))["mean"] for x in t])])


def _ridge(b, at):
    """The collarbone: what is left of the front of the shoulder when its smooth curve is taken away."""
    a, c = b.bones["shoulder.L"]
    x = a[0] + (c[0] - a[0]) * at["across"]
    deep = b.trunk(a[2])["deep"]
    z = np.linspace(a[2] + at["low"] * deep, a[2] + at["high"] * deep, at["steps"])
    y = np.array([b.ray((x, -5, v), (0, 1, 0))[1] for v in z])
    t = np.linspace(-1, 1, len(z))
    left = np.polyval(np.polyfit(t, y, at["curve"]), t) - y
    return float(left[1:-1].max()) / deep


def _spine(b, at):
    a, c = b.bones[at["bone"]]
    z = a[2] + (c[2] - a[2]) * at["t"]
    trunk = b.trunk(z)
    middle, side = (b.ray((x * trunk["wide"], 5, z), (0, -1, 0))[1] for x in (0, at["side"]))
    return (side - middle) / trunk["deep"]


def _lumbar(b, at):
    low, high, waist = b.bones["thigh.L"][0][2], b.bones["chest"][0][2], b.bones["spine"][0][2]
    trunk = b.trunk(waist)
    back = [b.ray((at["side"] * trunk["wide"], 5, z), (0, -1, 0))[1] for z in (low, waist, high)]
    line = back[0] + (back[2] - back[0]) * (waist - low) / (high - low)
    return (line - back[1]) / trunk["deep"]


def _neck(b, at):
    """Middle of the column low and high; forward is -y."""
    a, c = b.bones["neck"]
    reach = at["reach"] * b.bones["upper_arm.L"][0][0]
    rows = [
        b.cut(2, a[2] + t * (c[2] - a[2]), lambda q: np.abs(q[:, 0]) < reach)[:, 1]
        for t in (at["low"], at["high"])
    ]
    middle = [(r.min() + r.max()) / 2 for r in rows]
    return (middle[0] - middle[1]) / np.ptp(rows[1])


def _foot(b):
    q = b.points[(b.points[:, 0] > 0) & (b.points[:, 2] < b.bones["foot.L"][0][2] * DATA["foot_below"])]
    return q.min(0), np.ptp(q, axis=0)


def _ball(b, at):
    low, long = _foot(b)
    top = b.bones["foot.L"][0][2] * DATA["foot_below"]
    wide = [
        np.ptp(b.cut(1, low[1] + t * long[1], lambda p: (p[:, 0] > 0) & (p[:, 2] < top))[:, 0])
        for t in (at["ball"], at["heel"])
    ]
    return wide[0] / wide[1]


def _arch(b, at):
    low, long = _foot(b)
    x = low[0] + at["inner"] * long[0]
    under = [
        b.ray((x, low[1] + t * long[1], low[2] - 1), (0, 0, 1))[2]
        for t in np.linspace(*at["along"], at["steps"])
    ]
    return (max(under) - low[2]) / long[1]


def _thenar(b, at):
    web, wrist = b.web
    x = wrist + at["along"] * (web - wrist)
    q = b.cut(0, x, lambda q: q[:, 2] > b.bones["forearm.L"][0][2] - DATA["below_arm"])
    low, wide, z = q[:, 1].min(), np.ptp(q[:, 1]), float(q[:, 2].mean())
    thick = [
        b.ray((x, low + t * wide, z + 5), (0, 0, -1))[2] - b.ray((x, low + t * wide, z - 5), (0, 0, 1))[2]
        for t in (at["thumb"], at["hollow"])
    ]
    return thick[0] / thick[1]


def _knuckles(b, at):
    """The least of the four: how much a finger's middle joint stands out from the bones either side of it."""
    t = np.linspace(*HAND["along"], HAND["steps"])
    best = []
    for r in b.fingers[:4]:
        low, joint, high = (np.interp(x, t, r["size"]) for x in at)
        best.append(joint / ((low + high) / 2) - 1)
    return min(best)


MEASURE = {
    "neck_lean": _neck,
    "clavicle": _ridge,
    "ribs": lambda b, at: (s := b.trunk(b.bones["chest"][0][2]))["deep"] / s["wide"],
    "spine_groove": _spine,
    "lumbar": _lumbar,
    "biceps": lambda b, at: b.along("upper_arm.L", at[0])["mean"] / b.along("upper_arm.L", at[1])["mean"],
    "olecranon": lambda b, at: _over_joint(b, "upper_arm.L", "forearm.L", "back", *at),
    "forearm_peak": lambda b, at: _peak(b, "forearm.L", at),
    "forearm_taper": lambda b, at: (
        b.along("forearm.L", _peak(b, "forearm.L", at[:3]))["mean"] / b.along("forearm.L", at[3])["mean"]
    ),
    "wrist_flat": lambda b, at: (s := b.along("forearm.L", at[0]))["deep"] / s["wide"],
    "palm_length": lambda b, at: (b.web[0] - b.web[1]) / b.fingers[1]["long"],
    "thenar": _thenar,
    "index": lambda b, at: b.fingers[0]["long"] / b.fingers[1]["long"],
    "ring": lambda b, at: b.fingers[2]["long"] / b.fingers[1]["long"],
    "little": lambda b, at: b.fingers[3]["long"] / b.fingers[1]["long"],
    "finger_taper": lambda b, at: float(
        np.mean(
            [
                np.interp(at[0], np.linspace(*HAND["along"], HAND["steps"]), r["size"])
                / np.interp(at[1], np.linspace(*HAND["along"], HAND["steps"]), r["size"])
                for r in b.fingers[:4]
            ]
        )
    ),
    "knuckles": _knuckles,
    "thigh_bow": lambda b, at: _stands_out(b, "thigh.L", "front", at),
    "kneecap": lambda b, at: _over_joint(b, "thigh.L", "shin.L", "front", *at),
    "calf_peak": lambda b, at: _peak(b, "shin.L", at),
    "calf_back": lambda b, at: _stands_out(b, "shin.L", "back", at),
    "ankle_deep": lambda b, at: (s := b.along("shin.L", at[0]))["deep"] / s["wide"],
    "foot_ball": _ball,
    "arch": _arch,
}


def check(body, part=""):
    """Rows of what was measured against the range a human body has."""
    out = []
    for row in ROWS:
        if part and row["part"] != part:
            continue
        low, high = row["range"]
        note = {}
        try:
            value = round(float(MEASURE[row["id"]](body, row.get("at"))), 3)
        except ValueError as problem:
            value, note = None, {"problem": str(problem)}
        good = value is not None and low <= value <= high
        out.append(
            {k: row[k] for k in ("id", "part", "what", "range")}
            | {"value": value, "ok": good}
            | ({} if good else {"fix": row["fix"]})
            | note
        )
    return out
