# SPDX-License-Identifier: GPL-3.0-only
"""A bow the way it is really sewn: a strip closed to a flat loop, folded small in the middle, a second strip
bound tightly round that, and tails that hang out of the knot. A strip pinched by a stitch is no bow.

"bows" of a pattern:

    "Bow": {"wide": 0.3, "high": 0.12 (0.4 of wide), "knot": 0.045 (how wide the band is), "tight": 0.35 (how
    high the middle still is, of "high"), "folds": 4, "on": "Waistband back" (what it is held on), "side":
    "back", "x", "y", "z": the middle of the knot, "tails": {"long": 0.8 of wide, "wide": 0.9 of high,
    "spread": 14 degrees, "foot": "slant" | "straight" | "fish", "over": true to start them
    lying on the skirt below} or false, "cloth",
    "tail cloth", "knot cloth", "mesh", "fused": true}

It is written out as the pieces "Bow", "Bow knot", "Bow tail L" and "Bow tail R". Proportions come from sewing
instructions, see norms.py. No bpy here.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

SKIN, APART = 0.004, 0.006  # how far the band stays off the loop, and the two layers off each other
KNOWN = {"wide", "high", "knot", "tight", "folds", "on", "side", "x", "y", "z", "tails", "cloth",
         "tail cloth", "knot cloth", "mesh", "fused", "thick"}  # fmt: skip
HIGH, KNOT, TIGHT, LONG = 0.4, 0.15, 0.35, 0.8  # what is usual, see norms.py
TAILS = {"long", "wide", "spread", "foot", "over"}


def _ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _zigzag(v, period):
    """Goes up and down at a slope of one: folds that take no cloth away."""
    t = np.mod(v / period + 0.25, 1.0)
    return period * np.where(t < 0.5, t - 0.25, 0.75 - t)


def middle(high, tight, folds):
    """(how deep, how high) the folded middle is, both layers together."""
    return 2 * high / (4 * folds) * math.sqrt(1 - tight**2) + APART, tight * high


def around(high, tight, folds):
    """The length of the band that goes round the middle, and how deep it stands."""
    deep, tall = middle(high, tight, folds)
    r = deep / 2 + SKIN
    return 2 * max(tall + 2 * SKIN - r, 0.002) + 2 * math.pi * r, 2 * r


def folded(uv, total, side, x, y, z, thick, tight, folds, reach=0.85):
    """The closed loop as it is held before the band goes on: (points, outward). No cloth is stretched for it:
    what the folds take in height goes into their depth, and the edges come nearer to the middle."""
    r, high = thick / 2, np.ptp(uv[:, 1])
    v = uv[:, 1] - uv[:, 1].min() - high / 2
    half = (total / 2 - math.pi * r + 0.004) / 2
    sign, a = np.where(uv[:, 0] < 0, -1.0, 1.0), np.abs(uv[:, 0])
    turn = np.clip((a - half) / r, 0, math.pi)
    back = np.maximum(a - half - math.pi * r, 0)
    flat = np.minimum(a, half) + r * np.sin(turn) - back  # how far from the middle, laid flat
    front = np.where(a < half, 1.0, np.where(back > 0, -1.0, np.cos(turn)))
    period = high / folds

    def shape(d):
        t = _ramp(d / (reach * half))
        c = tight + (1 - tight) * t
        fold = np.sqrt(1 - c * c) * _zigzag(v, period)
        return v * c, fold, APART / 2 + (r - APART / 2) * t

    steps = 80
    grid = flat[None] * np.linspace(0, 1, steps)[:, None]
    up, fold, off = shape(grid)
    d = np.diff(grid, axis=0)
    drift = np.diff(up, axis=0) ** 2 + (np.diff(fold, axis=0) + front * np.diff(off, axis=0)) ** 2
    out = np.sqrt(np.maximum(d * d - drift, 0)).sum(0)
    up, fold, off = shape(flat)
    way = 1 if side == "back" else -1
    points = np.c_[x + sign * out, y + way * (fold + front * off), z + up]
    return points, np.c_[sign * np.sin(turn), way * np.where(back > 0, -1.0, np.cos(turn)), 0 * a]


def band(uv, total, side, x, y, z, deep):
    """Upright round the middle of the loop, its ends behind."""
    r = deep / 2
    straight = max(total / 2 - math.pi * r, 0.0)  # of one side
    s, a = np.where(uv[:, 0] < 0, -1.0, 1.0), np.abs(uv[:, 0])
    a = a * (total / 2 - 0.0015) / (total / 2)  # the ends do not touch yet
    turn = np.clip((a - straight / 2) / r, 0, math.pi)
    up = np.minimum(a, straight / 2) + r * np.sin(turn) - np.maximum(a - straight / 2 - math.pi * r, 0)
    way = 1 if side == "back" else -1
    across = uv[:, 1] - uv[:, 1].min() - np.ptp(uv[:, 1]) / 2
    points = np.c_[x + way * across, y + way * r * np.cos(turn), z + s * up]
    return points, np.c_[0 * a, way * np.cos(turn), s * np.sin(turn)]


def _tail(name, f, wide, high, knot, side):
    t = f.get("tails")
    t = {} if t in (None, True) else dict(t)
    if set(t) - TAILS:
        raise ValueError(f"蝴蝶结 {name} 的 tails 不认识 {sorted(set(t) - TAILS)}；可用 {sorted(TAILS)}")
    long, foot = float(t.get("long", LONG * wide)), float(t.get("wide", 0.9 * high))
    top, kind = min(0.62 * foot, 1.8 * knot), t.get("foot", "slant")
    lean = math.radians(float(t.get("spread", 14)))
    ends = {"slant": [(0.0, -0.12 * foot)], "straight": [(0.0, 0.0)], "fish": [(0.5, 0.3 * foot), (0.0, 0.0)]}
    if kind not in ends:
        raise ValueError(f"蝴蝶结 {name} 的 foot 只能是 {', '.join(ends)}")
    a, b = (foot / 2, -long + ends[kind][-1][1]), (-foot / 2, -long)
    line = [b] + [(foot * (0.5 - s), -long + up) for s, up in ends[kind][:-1]] + [a]
    # the left one, seen from in front of it: its outer side is +x, and it leans that way
    c, s = math.cos(lean), math.sin(lean)

    def turned(p):
        return [float(p[0] * c - p[1] * s), float(p[0] * s + p[1] * c)]

    head = [(top / 2, 0.0), (-top / 2, 0.0)]
    feet = [[turned(p), turned(q)] for p, q in pairwise(line)]
    return {
        "top": [turned(p) for p in head],
        "inner": [turned(head[1]), turned(b)],
        "foot": feet if len(feet) > 1 else feet[0],
        "outer": [turned(a), turned(head[0])],
    }


def written(data):
    """The pattern with every bow written out as pieces, seams, tacks and stages."""
    if not data.get("bows"):
        return data
    data = {**data, "pieces": dict(data.get("pieces", {}))}
    data["seams"], data["tacks"] = list(data.get("seams", [])), list(data.get("tacks", []))
    stages = [list(s) for s in data.get("stages", [])] or [list(data["pieces"])]
    for name, f in data["bows"].items():
        if set(f) - KNOWN:
            raise ValueError(f"蝴蝶结 {name} 不认识的字段：{sorted(set(f) - KNOWN)}；可用 {sorted(KNOWN)}")
        if lost := [k for k in ("wide", "z") if k not in f]:
            raise ValueError(f"蝴蝶结 {name} 缺 {' 和 '.join(lost)}：wide 是总宽，z 是结的离地高度（米）")
        if name in data["pieces"]:
            raise ValueError(f"蝴蝶结 {name} 和板片重名")
        wide = float(f["wide"])
        high = float(f.get("high", HIGH * wide))
        knot, tight = float(f.get("knot", KNOT * wide)), float(f.get("tight", TIGHT))
        mesh = float(f.get("mesh", min(0.008, high / 14)))
        folds = int(f.get("folds", max(2, min(4, int(high / (4 * mesh))))))
        if not 0.2 <= tight <= 0.8 or folds < 1:
            raise ValueError(f"蝴蝶结 {name}：tight 要在 0.2 到 0.8 之间，folds 至少 1")
        thick = float(f.get("thick", 0.1 * wide))
        side = f.get("side", "back")
        at = {
            "side": side,
            "x": f.get("x", 0.0),
            "y": f.get("y", 0.2 if side == "back" else -0.16),
            "z": f["z"],
        }
        ring, deep = around(high, tight, folds)
        firm = {"fused": f.get("fused", True), "mesh": mesh}
        cloth = {"cloth": f["cloth"]} if "cloth" in f else {}
        data["pieces"][name] = {
            "shape": {"kind": "strip", "long": 2 * wide, "high": high}, **firm, **cloth,
            "place": {"kind": "bow", **at, "thick": thick, "tight": tight, "folds": folds},
        }  # fmt: skip
        bound = {"cloth": f["knot cloth"]} if "knot cloth" in f else cloth
        band_ = {
            "shape": {"kind": "strip", "long": ring, "high": knot}, **firm, **bound,
            "place": {"kind": "band", **at, "deep": deep},
        }  # fmt: skip
        data["pieces"][f"{name} knot"] = band_
        data["seams"] += [[f"{name}.end 1", f"{name}.end 2"], [f"{name} knot.end 1", f"{name} knot.end 2"]]
        last = [[name], [f"{name} knot"]]
        if f.get("tails") is not False:
            hem = {"cloth": f["tail cloth"]} if "tail cloth" in f else cloth
            band_["lines"] = {}
            way = 1 if side == "back" else -1
            for k, half in enumerate("LR"):
                low = -(ring / 2 - 0.012 - 0.006 * k)  # behind, near the lower end
                share = (
                    [-knot / 2, knot * 0.15]
                    if (half == "R") == (side == "back")
                    else [-knot * 0.15, knot / 2]
                )
                band_["lines"][f"tail {half}"] = [[low, share[0] + knot / 2], [low, share[1] + knot / 2]]
                edges = _tail(name, f, wide, high, knot, side)
                if half == "R":
                    edges = _mirrored(edges)
                place = {**at, "y": at["y"] - way * (deep / 2 + 0.004 + 0.006 * k)}
                place["x"] += (1 if half == "L" else -1) * 0.004
                place["z"] -= deep / 2 + ring / 4
                hang = "panel"
                if isinstance(f.get("tails"), dict) and f["tails"].get("over"):
                    hang, place["z"] = "flat", at["z"] - ring / 4 + 0.006 * k
                data["pieces"][f"{name} tail {half}"] = {
                    "shape": {"edges": edges}, **firm, **hem, "place": {"kind": hang, **place},
                }  # fmt: skip
                data["seams"].append([f"{name} tail {half}.top", f"{name} knot.tail {half}"])
            last = [[f"{name} tail L"], [f"{name} tail R"], *last]
        if "on" in f:
            back = ring / 2 - 0.006
            data["tacks"] += [[f"{name} knot", [s * back, knot / 2], f["on"]] for s in (-1, 1)]
        stages += last
    data["stages"] = stages
    return data


def _mirrored(edges):
    def flip(p):
        return [flip(q) for q in p][::-1] if isinstance(p[0], list) else [-p[0], p[1]]

    names = {"top": "top", "inner": "inner", "foot": "foot", "outer": "outer"}
    turned = {names[e]: flip(c) for e, c in edges.items()}
    return {e: turned[e] for e in ("top", "outer", "foot", "inner")}
