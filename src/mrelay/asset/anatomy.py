# SPDX-License-Identifier: GPL-3.0-only
"""Does the body read as a human one? Shape numbers that survive any proportion: where a limb is thickest, which way it
bows, whether bone shows. Read off the smooth surface; ranges are in anatomy.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROWS = json.loads((Path(__file__).parent / "anatomy.json").read_text(encoding="utf-8"))["rows"]


def joints(points, home, same, skeleton):
    """The skeleton of the shipped doll moved onto this body: each joint goes with the skin round it."""
    kin = {}
    for name, _, head, tail in skeleton:
        kin[name] = tuple(_moved(np.array(j, float), points, home, same) for j in (head, tail))
    return kin


def _moved(joint, points, home, same):
    near = np.argsort(np.linalg.norm(home - joint, axis=1))[:24]
    mine = np.isin(same, near)
    if not mine.any():
        return joint
    return joint + points[mine].mean(0) - home[same[mine]].mean(0)


class Body:
    """Smooth surface in doll units, facing -y, arms out."""

    def __init__(self, points, faces, bones):
        self.points, self.bones = points, bones
        self.pairs = np.unique(
            np.sort([(f[i], f[(i + 1) % len(f)]) for f in faces for i in range(len(f))], axis=1), axis=0
        )
        self.tree = BVHTree.FromPolygons([tuple(p) for p in points], [tuple(f) for f in faces])

    def cut(self, axis, at, keep):
        a, b = (self.points[self.pairs[:, k]] for k in (0, 1))
        da, db = a[:, axis] - at, b[:, axis] - at
        hit = (da < 0) != (db < 0)
        t = da[hit] / (da[hit] - db[hit])
        q = a[hit] + (b[hit] - a[hit]) * t[:, None]
        q = q[keep(q)]
        if len(q) < 4:
            raise ValueError("这里切不到截面")
        return q

    def leg(self, z):
        """A level section of the left leg: width, depth, front and back."""
        return self._size(self.cut(2, z, lambda q: q[:, 0] > 0), 0)

    def arm(self, x):
        """An upright section of the left arm. Palm down: width runs front to back, height is thickness."""
        return self._size(self.cut(0, x, lambda q: q[:, 2] > self.bones["forearm.L"][0][2] - 0.6), 2)

    @staticmethod
    def _size(q, across):
        low, high = q.min(0), q.max(0)
        wide, deep = high[across] - low[across], high[1] - low[1]
        return {"wide": wide, "deep": deep, "front": low[1], "back": high[1], "mean": (wide * deep) ** 0.5}

    def ray(self, start, way):
        hit, *_ = self.tree.ray_cast(Vector(start), Vector(way))
        if hit is None:
            raise ValueError("这里没有表面")
        return np.array(hit)

    def shin(self, t):
        a, b = self.bones["shin.L"]
        return self.leg(a[2] + (b[2] - a[2]) * t)

    def thigh(self, t):
        a, b = self.bones["thigh.L"]
        return self.leg(a[2] + (b[2] - a[2]) * t)

    def upper(self, t):
        a, b = self.bones["upper_arm.L"]
        return self.arm(a[0] + (b[0] - a[0]) * t)

    def fore(self, t):
        a, b = self.bones["forearm.L"]
        return self.arm(a[0] + (b[0] - a[0]) * t)

    def trunk(self, z):
        inner = self.bones["shoulder.L"][1][0]
        return self._size(self.cut(2, z, lambda q: np.abs(q[:, 0]) < inner * 1.5), 0)

    def fingers(self):
        """Per finger, index to little: length from the web, and thickness along it."""
        tip = self.points[:, 0].max()
        wrist = self.bones["forearm.L"][1][0]
        found = None
        for x in np.linspace(tip - 0.02 * (tip - wrist), wrist, 90):
            y = np.sort(self.cut(0, x, lambda q: np.ones(len(q), bool))[:, 1])
            gaps = np.flatnonzero(np.diff(y) > 0.012)
            groups = np.split(y, gaps + 1)
            if len(groups) >= 4:
                found = x, [(g[0] + g[-1]) / 2 for g in groups[-4:]]
            elif found:
                break
        if not found:
            raise ValueError("分不出四根手指")
        web, middle = found
        rows = []
        for y in middle:
            sizes, x, step = [], web + 1e-4, (tip - web) / 60
            while x < tip:
                q = self.cut(0, x, lambda q, y=y: np.abs(q[:, 1] - y) < 0.055) if x < tip - step else []
                if len(q) < 4:
                    break
                y = (q[:, 1].min() + q[:, 1].max()) / 2
                sizes.append(float(np.ptp(q[:, 1])))
                x += step
            rows.append((x - web, np.array(sizes)))
        return web, rows


def _between(f, a, b, at, side):
    """How far a section's edge stands out from the straight line between its neighbours, against its depth."""
    one, two, mid = f(a), f(b), f(at)
    line = one[side] + (two[side] - one[side]) * (at - a) / (b - a)
    out = line - mid[side] if side == "front" else mid[side] - line
    return out / mid["deep"]


def _peak(f):
    t = np.linspace(0.05, 0.95, 19)
    return float(t[np.argmax([f(x)["mean"] for x in t])])


def _joint_bump(b):
    knee, a, c = b.bones["shin.L"][0][2], b.bones["thigh.L"], b.bones["shin.L"]
    up, down = 0.25 * (a[0][2] - a[1][2]), 0.25 * (c[0][2] - c[1][2])
    one, two, mid = b.leg(knee + up), b.leg(knee - down), b.leg(knee)
    line = (one["front"] * down + two["front"] * up) / (up + down)
    return (line - mid["front"]) / mid["deep"]


def _olecranon(b):
    x, a, c = b.bones["forearm.L"][0][0], b.bones["upper_arm.L"], b.bones["forearm.L"]
    out, far = 0.3 * (a[1][0] - a[0][0]), 0.35 * (c[1][0] - c[0][0])
    one, two, mid = b.arm(x - out), b.arm(x + far), b.arm(x)
    line = (one["back"] * far + two["back"] * out) / (out + far)
    return (mid["back"] - line) / mid["deep"]


def _relief(b, x, z, step, back):
    """How far the skin at a point stands out from the skin above and below it."""
    far = 5 if back else -5
    y = [b.ray((x, far, z + d), (0, -1 if back else 1, 0))[1] for d in (-step, 0, step)]
    out = y[1] - (y[0] + y[2]) / 2
    return (out if back else -out) / b.trunk(z)["deep"]


def _clavicle(b):
    a, c = b.bones["shoulder.L"]
    x, half = (a[0] + c[0]) / 2, b.trunk(a[2])["deep"]
    return max(_relief(b, x, z, 0.12 * half, False) for z in np.linspace(a[2] - 0.1 * half, a[2] + 0.3 * half, 17))


def _spine(b):
    z = b.bones["spine"][1][2]
    side = 0.16 * b.trunk(z)["wide"]
    y = [b.ray((x, 5, z), (0, -1, 0))[1] for x in (0, side)]
    return (y[1] - y[0]) / b.trunk(z)["deep"]


def _lumbar(b):
    low, high, waist = b.bones["thigh.L"][0][2], b.bones["chest"][0][2], b.bones["spine"][0][2]
    back = lambda z: b.ray((0.12 * b.trunk(waist)["wide"], 5, z), (0, -1, 0))[1]  # noqa: E731
    line = back(low) + (back(high) - back(low)) * (waist - low) / (high - low)
    return (line - back(waist)) / b.trunk(waist)["deep"]


def _neck(b):
    a, c = b.bones["neck"]
    size = [b.cut(2, z, lambda q: np.abs(q[:, 0]) < 0.4 * b.bones["upper_arm.L"][0][0] * 2)[:, 1] for z in (a[2] + 0.35 * (c[2] - a[2]), c[2])]
    middle = [(s.min() + s.max()) / 2 for s in size]
    return (middle[0] - middle[1]) / np.ptp(size[1])


def _ball(b):
    q = b.points[(b.points[:, 0] > 0) & (b.points[:, 2] < b.bones["foot.L"][0][2] * 0.6)]
    low, long = q[:, 1].min(), np.ptp(q[:, 1])
    wide = lambda t: np.ptp(b.cut(1, low + t * long, lambda p: (p[:, 0] > 0) & (p[:, 2] < b.bones["foot.L"][0][2] * 0.6))[:, 0])  # noqa: E731
    return wide(0.3) / wide(0.85)


def _arch(b):
    q = b.points[(b.points[:, 0] > 0) & (b.points[:, 2] < b.bones["foot.L"][0][2] * 0.6)]
    low, long = q.min(0), np.ptp(q, axis=0)
    under = [b.ray((low[0] + 0.25 * long[0], low[1] + t * long[1], low[2] - 1), (0, 0, 1))[2] for t in np.linspace(0.45, 0.65, 9)]
    return (max(under) - low[2]) / long[1]


def _tips(b, k):
    _, rows = b.fingers()
    ends = [r[0] for r in rows]
    return ends[k] / ends[1]


def _palm(b):
    web, rows = b.fingers()
    return (web - b.bones["forearm.L"][1][0]) / rows[1][0]


def _knuckles(b):
    """The least of the four fingers: how much a joint swells over the bones either side of it."""
    _, rows = b.fingers()
    best = []
    for _, size in rows:
        n = len(size)
        swell = [size[i] / ((size[max(i - n // 6, 0)] + size[min(i + n // 6, n - 1)]) / 2) - 1 for i in range(n // 4, 3 * n // 4)]
        best.append(max(swell))
    return min(best)


def _thenar(b):
    a = b.bones["forearm.L"][1][0]
    web, _ = b.fingers()
    q = b.cut(0, a + 0.3 * (web - a), lambda q: np.ones(len(q), bool))
    low, high = q[:, 1].min(), q[:, 1].max()
    x = a + 0.3 * (web - a)
    thick = lambda t: b.ray((x, low + t * (high - low), 9), (0, 0, -1))[2] - b.ray((x, low + t * (high - low), 0), (0, 0, 1))[2]  # noqa: E731
    return thick(0.25) / thick(0.55)


MEASURE = {
    "neck_lean": _neck,
    "clavicle": _clavicle,
    "ribs": lambda b: b.trunk(b.bones["chest"][0][2])["deep"] / b.trunk(b.bones["chest"][0][2])["wide"],
    "spine_groove": _spine,
    "lumbar": _lumbar,
    "biceps": lambda b: b.upper(0.55)["mean"] / b.upper(0.92)["mean"],
    "olecranon": _olecranon,
    "forearm_peak": lambda b: _peak(b.fore),
    "forearm_taper": lambda b: max(b.fore(t)["mean"] for t in np.linspace(0, 0.5, 11)) / b.fore(0.97)["mean"],
    "wrist_flat": lambda b: b.fore(0.97)["deep"] / b.fore(0.97)["wide"],
    "palm_length": _palm,
    "thenar": _thenar,
    "index": lambda b: _tips(b, 0),
    "ring": lambda b: _tips(b, 2),
    "little": lambda b: _tips(b, 3),
    "knuckles": _knuckles,
    "thigh_bow": lambda b: _between(b.thigh, 0.15, 0.95, 0.5, "front"),
    "kneecap": _joint_bump,
    "calf_peak": lambda b: _peak(b.shin),
    "calf_back": lambda b: _between(b.shin, 0.0, 0.95, 0.33, "back"),
    "ankle_deep": lambda b: b.shin(0.88)["deep"] / b.shin(0.88)["wide"],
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
        try:
            value = float(MEASURE[row["id"]](body))
            note = {}
        except ValueError as problem:
            value, note = None, {"problem": str(problem)}
        good = value is not None and low <= value <= high
        out.append(
            {
                "id": row["id"], "part": row["part"], "what": row["what"], "ok": good,
                "value": value if value is None else round(value, 3), "range": row["range"],
                **({} if good else {"fix": row["fix"]}), **note,
            }
        )  # fmt: skip
    return out
