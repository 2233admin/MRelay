# SPDX-License-Identifier: GPL-3.0-only
"""A whole row of locks from a few sliders, to lay the ground before single locks are drawn or changed.

The sliders are those of procedural hair in VRoid Studio, as users of it describe them; the code is our own.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .guide import polar
from .store import ease
from .store import slider as _p

PARAMS = {
    "count": _p("几束", 1, 60, 6),
    "position": _p("第一束在哪，度；0 正前，90 角色左边，180 正后", -360, 360, 0),
    "interval": _p("从第一束到最后一束张开几度，360 是一整圈", 0, 360, 90),
    "length": _p("长度，1 到引导面的下沿", 0.05, 1.5, 1),
    "center_x": _p("发根从哪里散开：左右，1 是一个头高，和网多长无关", -1, 1, 0),
    "center_y": _p("发根从哪里散开：前后，1 是一个头高，负数往脸前", -1, 1, 0),
    "hairline": _p("发根离散开处多远，1 是一个头高", 0, 2, 0),
    "parting": _p("分缝长度，1 是一个头高，发根沿前后一条线排开", 0, 1, 0),
    "parting_side": _p("往两边分多少", -0.9, 0.9, 0),
    "arch": _p("发梢拱形，负数中间短，正数两边短", -1, 1, 0),
    "flow": _p("整排往一边绕，度", -360, 360, 0),
    "gather": _p("往发梢收拢，负数散开", -1, 1, 0),
    "bend": _p("往一边弯，度", -180, 180, 0),
    "bend_at": _p("从哪里开始弯", 0, 0.95, 0.5),
    "cover": _p("按间距自动定宽：1 刚好挨着，1.5 叠一半；0 用头发自己的宽", 0, 4, 1.4),
    "uneven": _p("粗细不齐的强度", 0, 1, 0),
    "uneven_width": _p("各束宽窄换一种", 0, 100, 1),
    "uneven_curve": _p("各束粗细曲线换一种，0 不变", 0, 100, 0),
    "uneven_length": _p("长短不齐", 0, 0.9, 0),
    "uneven_cut": _p("连成一片的头发，剪口深浅不齐", 0, 0.6, 0),
    "uneven_place": _p("左右不齐，1 是半个间距", 0, 1, 0),
    "stack": _p("隔一束垫高多少，叠着才不互穿", 0, 0.5, 0.05),
    "seed": _p("长短和左右换一种", 0, 100, 1),
    "reverse": _p("反着数（左右翻时用）", 0, 1, 0),
}
STEPS = 9


def settings(params):
    return {k: float((params or {}).get(k, p["start"])) for k, p in PARAMS.items()}


def widths(guide, rows, params):
    """How wide every lock has to be to cover the way to its neighbours, measured on the net of this very head."""
    f = settings(params)
    if not f["cover"] or len(rows) < 2:
        return None
    line = [guide.put(p[:, :2]) for p, _ in rows]  # they come in order round the head, see `row`
    step = [np.linalg.norm(a - b, axis=1)[2:-1].max() for a, b in pairwise(line)]
    if f["interval"] >= 359.9:
        step.append(np.linalg.norm(line[0] - line[-1], axis=1)[2:-1].max())
        near = [(step[i - 1] + step[i]) / 2 for i in range(len(line))]
    else:
        near = [(step[max(i - 1, 0)] + step[min(i, len(step) - 1)]) / 2 for i in range(len(line))]
    return np.array(near) * f["cover"]


def _luck(seed, n):
    return np.random.default_rng(int(seed)).uniform(-1, 1, n)


def row(params, head=1.0):
    """[(points on the guide, what differs from the hair of the group)] for every lock.

    `head`: the height of a head as a share of the way from crown to rim. Roots are placed by it, so that they stay where
    they are on the head when the net gets longer; tips are placed by the rim."""
    f = settings(params)
    for key in ("center_x", "center_y", "hairline", "parting"):
        f[key] *= head
    n = round(f["count"])
    u = np.zeros(1) if n == 1 else np.linspace(-1, 1, n)
    step = 0 if n == 1 else f["interval"] / (n - 1)
    if n > 1 and f["interval"] >= 359.9:  # a full turn: the last must not lie on the first
        step = 360 / n
    middle = f["position"] + step * (n - 1) / 2
    half = step * (n - 1) / 2
    side = f["parting_side"]
    spread = np.sign(u) * np.abs(u) ** ((1 - side) if side >= 0 else 1 / (1 + side))
    wide, long, place = _luck(f["uneven_width"], n), _luck(f["seed"], n), _luck(f["seed"] + 1000, n)
    order = np.arange(n)[:: -1 if f["reverse"] else 1]
    wide, long, place = wide[order], long[order], place[order] * (-1 if f["reverse"] else 1)
    cut = _luck(f["seed"] + 2000, n)[order]
    angle = middle + half * spread + place * f["uneven_place"] * step / 2
    length = f["length"] * (1 - max(f["arch"], 0) * 0.7 * u**2 - max(-f["arch"], 0) * 0.7 * (1 - u**2))
    length = np.maximum(length * (1 + long * f["uneven_length"] * 0.6), min(f["hairline"], 0.9) * 0.5 + 0.03)
    curve = np.random.default_rng(int(f["uneven_curve"])).uniform(-1, 1, (n, 5))[order]
    t = np.linspace(0, 1, STEPS)
    late = np.clip((t - f["bend_at"]) / (1 - f["bend_at"]), 0, 1)
    out = []
    for i in range(n):
        a = angle[i] + f["flow"] * t + f["bend"] * late**2 + (middle - angle[i]) * f["gather"] * ease(t)
        root = np.array([f["center_x"], f["center_y"] - f["parting"] / 2 * np.cos(np.radians(angle[i]))])
        begin = min(f["hairline"], length[i] * 0.9)
        # the shift of the root is gone by the tip, so that all of them end on the rim
        q = polar(a, begin + (length[i] - begin) * t) + root * (1 - t)[:, None] ** 1.5
        k = order[i]
        up = f["stack"] * (k % 2)
        if step and f["interval"] >= 359.9 and n % 2 and k == n - 1:
            up = 2 * f["stack"]  # an odd ring: the last one has a neighbour of its own kind
        points = np.c_[q, np.full(STEPS, up)]
        own = {}
        if f["uneven"]:
            own["width_ratio"] = float(1 + 0.6 * f["uneven"] * wide[i])
            if f["uneven_curve"]:
                own["curve_by"] = (1 + 0.5 * f["uneven"] * curve[i]).tolist()
        if f["uneven_cut"]:
            own["join_by"] = float(1 + f["uneven_cut"] * cut[i])
        out.append((points, own))
    return out
