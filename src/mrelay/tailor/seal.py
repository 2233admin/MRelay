# SPDX-License-Identifier: GPL-3.0-only
"""The last millimetres of a seam. Friction may hold two edges a little apart when the cloth has come to rest;
a tailor would simply sew on. Both edges go to the line between them and the cloth beside them gives way."""

from __future__ import annotations

import numpy as np

MOST = 0.015  # metres: wider than that the pattern is wrong, and it stays open for all to see
REACH = 0.05  # how far from the seam the cloth gives way


def _at(curve, shares):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    return np.c_[[np.interp(shares * d[-1], d, curve[:, k]) for k in range(3)]].T


def _shares(uv):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(uv, axis=0), axis=1))]
    return d / d[-1]


def closed(points, uv, seams, rounds=30):
    """How far every point moves: {piece: (n, 3)}. "points" and "uv" by piece, "seams" as (piece, run, piece,
    run). Where three seams meet, the rounds bring all of them together."""
    now = {n: np.array(p, float) for n, p in points.items()}
    near = []
    for a, ra, b, rb in seams:
        s, t = _shares(uv[a][ra]), _shares(uv[b][rb])
        gap = np.linalg.norm(now[a][ra] - _at(now[b][rb], s), axis=1).max()
        if gap <= MOST:
            near.append((a, ra, s, b, rb, t))
    for _ in range(rounds):
        push = {n: np.zeros_like(p) for n, p in now.items()}
        count = {n: np.zeros(len(p)) for n, p in now.items()}
        for a, ra, s, b, rb, t in near:
            for one, run, at, two, other in ((a, ra, s, b, rb), (b, rb, t, a, ra)):
                np.add.at(push[one], run, (_at(now[two][other], at) - now[one][run]) / 2)
                np.add.at(count[one], run, 1)
        for n, p in now.items():
            p += push[n] / np.maximum(count[n], 1)[:, None]
    out = {}
    for n, p in now.items():
        moved = p - points[n]
        line = sorted(
            {int(k) for a, ra, _, b, rb, _ in near for m, r in ((a, ra), (b, rb)) if m == n for k in r}
        )
        if not line:
            out[n] = moved
            continue
        far = np.linalg.norm(uv[n][:, None] - uv[n][line][None], axis=2)
        weight = 1 / (far + 1e-4) ** 2
        fade = np.clip(1 - far.min(1) / REACH, 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        out[n] = (weight @ moved[line] / weight.sum(1)[:, None]) * fade[:, None]
        out[n][line] = moved[line]
    return out
