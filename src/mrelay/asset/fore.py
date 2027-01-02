# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Moves that go to the front or the back only. What fits from the front stays as it is; seen from the side a model
whose front fits is often wrong: hair hangs too far out, an ornament floats in front of the cloth it is pinned to.
The front is -Y. numpy only."""

from __future__ import annotations

import numpy as np

from .place import _view

SOFT = 0.035  # metres of height over which a move may change
NEAR = 0.004  # metres that stay between two layers
FOLD = 0.03  # metres from one crest of the cloth to the next, at most
GONE = 0.04  # metres behind the rest of the cloth: not the same cloth any more


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _smooth(z, v, at, soft):
    w = np.exp(-0.5 * ((at[:, None] - z[None]) / soft) ** 2) + 1e-12
    return (w @ v) / w.sum(1)


def hang(points, edges, turn, side, low, high, room=None, soft=SOFT, axis=1):
    """How far along Y each of `points` goes, so that the outline of the strand lies on the drawn one.

    `edges`: `rim.drawn_edges` of the view from `turn`; `side` -1 its left edge, 1 its right. Only from `low` to `high`
    (metres over the floor) is the strand the outline; above it the move fades away, below it stays what it was there.
    `room`: how far each point may go to the front and to the back before it runs into something, two columns.
    `axis` 0: sideways along X instead, for what the front and the back drawing both put somewhere else;
    then it fades away below `low` too."""
    u = _view(points, turn)[:, 0]
    across = np.stack([np.zeros(3), np.eye(3)[axis]])
    slope = float(np.diff(_view(across, turn)[:, 0])[0])
    if abs(slope) < 0.2:
        raise ValueError(f"从 {turn:g} 度看不出{'左右' if axis == 0 else '前后'}")
    z, step = points[:, 2], soft / 4
    at = np.arange(low, high + step / 2, step)
    own, want, where = [], [], []
    for h in at:
        here = np.abs(z - h) < step
        if here.any():
            own.append((u[here] * side).max() * side)
            want.append(np.interp(h, edges[::-1, 0], edges[::-1, 1 if side < 0 else 2]))
            where.append(h)
    if not where:
        raise ValueError("这一段高度里没有这件的点")
    where, go = np.array(where), (np.array(want) - own) / slope
    if room is not None:
        for n, h in enumerate(where):
            here = np.abs(z - h) < soft
            go[n] = np.clip(go[n], -max(room[here, 0].min(), 0), max(room[here, 1].min(), 0))
    move = _smooth(where, go, np.clip(z, where[0], where[-1]), soft)
    if axis == 0:  # what hangs below is where the front drawing has it
        move = move * ease((z - low + 2 * soft) / (2 * soft))
    return move * ease((high + 2 * soft - z) / (2 * soft))


def _crests(p, y, reach):
    """Cloth lies on the crests of the folds under it, not in them: the foremost `y` near each point, evened out."""
    d = np.sqrt(((p[:, None, ::2] - p[None, :, ::2]) ** 2).sum(2))
    front = np.where(d < reach, y[None], np.inf).min(1)
    w = np.exp(-0.5 * (2 * d / reach) ** 2)
    return np.minimum((w @ front) / w.sum(1), y)


def lay(groups, surface, near=NEAR, deep=None):
    """{name: how far along Y each point goes}: the whole group is tilted until it lies on the cloth behind it.

    `groups` {name: points}, `surface` {name: Y of the cloth behind each point, nan where there is none}. One leaning
    round face is taken out of all the distances together, so the pieces keep their own relief and their order.
    `deep`: metres the group may stand off the cloth at most; what is deeper is pressed flatter, all by one share."""
    p = np.concatenate([*groups.values()])
    y = np.concatenate([surface[n] for n in groups])
    have = np.isfinite(y)
    if have.sum() < 3:
        raise ValueError("后面没有布，贴不上去")
    x, z = (p[:, ::2] - p[:, ::2].mean(0)).T
    flat = np.c_[np.ones(len(p)), x, z, x * x]  # a skirt leans, and it is round
    for _ in range(3):  # under the hem one looks at the far side of the skirt: that is no cloth to lie on
        k = np.linalg.lstsq(flat[have], y[have], rcond=None)[0]
        have = have & ~(y - flat @ k > GONE)
    over, on = np.nonzero(~have)[0], np.nonzero(have)[0]
    if len(over):  # past the edge of the cloth it goes on as at the nearest place that has cloth
        near_by = ((p[over][:, None, ::2] - p[on][None, :, ::2]) ** 2).sum(2).argmin(1)
        y[over] = y[on[near_by]]
    slope = flat @ np.linalg.lstsq(flat[have], y[have], rcond=None)[0]
    off = slope + _crests(p, y - slope, FOLD) - p[:, 1]
    k = np.linalg.lstsq(flat[have], off[have], rcond=None)[0]
    left = off - flat @ k
    left = np.maximum(left - np.percentile(left[have], 5), 0)  # a few bumps on its back must not hold it up
    share = 1.0 if deep is None else min(1.0, deep / max(np.percentile(left[have], 98), 1e-9))
    move = off - share * left - near
    return dict(zip(groups, np.split(move, np.cumsum([len(q) for q in groups.values()])[:-1]), strict=True))
