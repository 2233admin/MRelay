# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""A hand in numbers that hold for any human hand, however big: how long each finger is, how deep the gaps between them
reach into the palm, where the thumb leaves, how round the wrist is. Everything is walked along the skin from the
wrist, so bent fingers measure the same as straight ones. NumPy only."""

import itertools

import numpy as np

from . import joints

NAMES = {"thumb": "大拇指", "index": "食指", "middle": "中指", "ring": "无名指", "pinky": "小指"}


def _gaps(high, edges, ends):
    """Going down from the fingertips: [(end, other end, height where the two grow together)]."""
    order = np.argsort(-high)
    place = np.empty(len(high), int)
    place[order] = np.arange(len(high))
    near = [[] for _ in high]
    for a, b in edges:
        near[a].append(b)
        near[b].append(a)
    of = np.arange(len(high))
    holds = {}

    def root(i):
        while of[i] != i:
            of[i] = of[of[i]]
            i = of[i]
        return i

    out = []
    for i in order:
        if not np.isfinite(high[i]):
            break
        holds[i] = [i] if i in ends else []
        for k in near[i]:
            if place[k] < place[i]:
                a, b = root(i), root(k)
                if a != b:
                    out += [(x, y, float(high[i])) for x in holds[a] for y in holds[b]]
                    of[b] = a
                    holds[a] += holds.pop(b)
    return out


def read(points, faces, found=None):
    """{ratio: value} of the left hand. Without five fingers only their number is told."""
    p = np.asarray(points, float)
    at = {k: np.asarray(v) for k, v in (found or joints.measure(p, faces)).items()}
    have = [f for f in joints.FINGERS if f"{f}_tip_l" in at]
    out = {"手指数": float(len(have))}
    if len(have) < 5:
        return out
    wrist, far = at["hand_l"], at["middle_tip_l"]
    way = (far - wrist) / np.linalg.norm(far - wrist)
    tri = np.asarray(faces)
    edges = np.unique(np.sort(np.vstack([tri[:, [i, i - 1]] for i in range(tri.shape[1])]), 1), axis=0)
    close = np.linalg.norm(p - wrist, axis=1) < 1.5 * np.linalg.norm(far - wrist)
    start = np.nonzero(close & (np.abs((p - wrist) @ way) < 0.05 * np.linalg.norm(far - wrist)))[0]
    beyond = close & ((p - wrist) @ way > -0.05 * np.linalg.norm(far - wrist))
    held = edges[beyond[edges].all(1)]
    high = np.where(beyond, np.inf, -np.inf)
    high[start] = 0
    size = np.linalg.norm(p[held[:, 0]] - p[held[:, 1]], axis=1)
    while True:
        before = high.copy()
        np.minimum.at(high, held[:, 0], high[held[:, 1]] + size)
        np.minimum.at(high, held[:, 1], high[held[:, 0]] + size)
        if np.array_equal(before, high):
            break
    high[~np.isfinite(high)] = -np.inf
    tips = {f: int(np.argmin(np.linalg.norm(p - at[f"{f}_tip_l"], axis=1))) for f in have}
    whole = max(high[t] for t in tips.values())
    meet = {frozenset((a, b)): h / whole for a, b, h in _gaps(high, held, set(tips.values()))}
    row = ("thumb", "index", "middle", "ring", "pinky")
    for f in ("index", "ring", "pinky", "thumb"):
        out[f"{NAMES[f]}尖到手腕 / 手长"] = float(high[tips[f]] / whole)
    for a, b in itertools.pairwise(row):
        out[f"{NAMES[a]}和{NAMES[b]}的指缝 / 手长"] = float(meet.get(frozenset((tips[a], tips[b])), 0.0))
    fore = at["lowerarm_l"] - wrist
    out["手长 / 前臂"] = float(whole / np.linalg.norm(fore))
    return out


# What the eight standard bodies of the repository measure, adults, short ones and men.
RANGES = {
    "手指数": (5, 5),
    "食指尖到手腕 / 手长": (0.93, 1.0),
    "无名指尖到手腕 / 手长": (0.86, 1.0),
    "小指尖到手腕 / 手长": (0.80, 0.93),
    "大拇指尖到手腕 / 手长": (0.64, 0.70),
    "大拇指和食指的指缝 / 手长": (0.41, 0.51),
    "食指和中指的指缝 / 手长": (0.56, 0.67),
    "中指和无名指的指缝 / 手长": (0.52, 0.64),
    "无名指和小指的指缝 / 手长": (0.52, 0.62),
}


def odd(ratios, slack=0.07):
    """{ratio: (value, low, high)} of those no standard hand has."""
    return {
        k: (ratios[k], *RANGES[k])
        for k in ratios
        if k in RANGES and not RANGES[k][0] - slack <= ratios[k] <= RANGES[k][1] + slack
    }
