# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""A hollow or a swelling on both cheeks taken away. Whoever looks says where it is, as a box on the face, and whether it
goes in or out; how deep it is and what the cheek was like before is worked out here.

The face is read as how far out it lies in every direction from a point inside the head. Three things are known of it:
how good cheeks differ among the eight standard heads, what the drawing's 45 degree outline says, and that the hurt lies
in the box. All of it is taken as normally distributed, so one linear solve says which part is the hurt. A head unlike the
eight is seen to be so outside the box, and the eight are then trusted less.

Units: chin = 0, eye centre = 1, along z; the middle of the ears is y = 0, the face looks to -y. `turn` is in degrees
round the head, 0 the middle of the face, 90 the ear."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

from ..vision import raster

SAMPLES = Path(__file__).with_name("cheeks.npz")  # made by tools/cheeks.py
INSIDE = np.array([0, -0.25, 0.9])
STEP = 2.0  # degrees
ROUND, RISE = np.meshgrid(np.arange(4, 104, STEP), np.arange(-62, 8, STEP))
SPOT = np.stack([ROUND * np.cos(np.radians(25)), RISE], -1)
CHEEK = (ROUND <= 84) & (RISE >= -52) & (RISE <= -4)
SOLVED = np.zeros_like(CHEEK)
SOLVED[::2, ::2] = True
HIGH = np.arange(0.05, 0.9, 0.05)  # where the outline is read
# what the solve takes for granted, in parts of the distance from the middle of the head. These were set by hand and did
# better on heads not used for setting them than values searched on the eight did
ALIKE, OWN, FINE, READING = 0.9, 0.0055, 0.0057, 0.008
DEEP, CREASED = 0.06, 0.02
LINE, LINE_OFF = 0.006, 0.03
LEAST = 0.03  # pointed at, a good cheek gives up to this much; hurts that show give 0.05 and more


def polar(points):
    """(degrees round, degrees up, how far out) from the point inside."""
    d = points - INSIDE
    out = np.linalg.norm(d, axis=-1)
    up = np.degrees(np.arcsin(np.clip(d[..., 2] / np.maximum(out, 1e-9), -1, 1)))
    return np.degrees(np.arctan2(d[..., 0], -d[..., 1])), up, out


def chart(shapes, side=1):
    """ln of how far out the skin lies in each direction, of the character's left side (1) or its right (-1)."""
    a, b, out = polar(shapes * [side, 1, 1])
    flat = np.stack([(a - ROUND[0, 0]) / STEP, (b - RISE[0, 0]) / STEP, -out], -1)
    flat = flat[np.ptp(flat[:, :, 0], axis=1) < 60 / STEP]  # not those across the back
    top, deep = raster.frontmost(flat, *CHEEK.shape)
    return np.log(np.where(top >= 0, -deep, np.nan))


def places(own):
    """Where on the head the directions of a chart meet the skin."""
    out, a, b = np.exp(np.nan_to_num(own)), np.radians(ROUND), np.radians(RISE)
    return INSIDE + out[..., None] * np.stack([np.cos(b) * np.sin(a), -np.cos(b) * np.cos(a), np.sin(b)], -1)


def turned(points):
    return np.degrees(np.arctan2(points[..., 0], -points[..., 1]))


@cache
def samples():
    return np.load(SAMPLES)["cheeks"].astype(float)


def line(own, made, drawn, turn=45.0):
    """[(row, column, what of ln out is too much there)], read off one edge of a view turned by `turn`. `made` and `drawn`
    are how far out the far cheek stands at the heights HIGH."""
    a = np.radians(turn)
    way = np.array([np.cos(a), -np.sin(a), 0])
    at = places(own)
    out = np.where(CHEEK & np.isfinite(own), at @ way, -9)
    found = []
    for z, one, two in zip(HIGH, made, drawn, strict=True):
        if not np.isfinite(one + two):
            continue
        here = np.where(np.abs(at[..., 2] - z) < 0.03, out, -9)
        k = np.unravel_index(here.argmax(), here.shape)
        if abs(here[k] - one) > 0.03:  # the edge is the nose or the jaw there, and not the cheek
            continue
        d = at[k] - INSIDE
        found.append((*k, (one - two) / max(d @ way, 0.3 * np.linalg.norm(d))))
    return found


def bent(own, seen):
    """(how far the cheek's edge bends away from the drawing's, below 0 inwards; at what height). Broad hollows are hard to
    see in a picture and plain here. That the whole edge lies off or leans is not counted."""
    if len(seen) < 6:
        return 0.0, 0.0
    rows, columns, much = np.array(seen, float).T
    high = places(own)[rows.astype(int), columns.astype(int), 2]
    form, weight = np.c_[np.ones(len(high)), high - 0.45], np.ones(len(high))
    for _ in range(20):  # the straight line most of the edge keeps to
        fit = np.linalg.lstsq(form * weight[:, None], much * weight, rcond=None)[0]
        left = much - form @ fit
        weight = 1 / np.sqrt(np.maximum(np.abs(left), 0.003))
    left = np.where((high > 0.2) & (high < 0.75), left, 0)
    k = np.abs(left).argmax()
    return float(left[k]), float(high[k])


def _near(a, b, far):
    return np.exp(-((a[..., None, :] - b) ** 2).sum(-1) / 2 / far**2)


def _hurt(a, b):
    """How alike a hurt is at two places, in halves of its box: one broad form and creases in it."""
    return DEEP**2 * _near(a, b, 0.8) + CREASED**2 * _near(a, b, 0.3)


def hurt(own, box, seen=(), family=None):
    """What of the chart `own` is the hurt: below 0 a hollow. `box`: turn from, to, height from, to; `seen`: of `line`.
    A hurt goes in or out and not both: the way that there is more of stays."""
    family = samples() if family is None else family
    there = np.isfinite(own)
    torn = np.zeros_like(CHEEK)  # the ear's edge, the eye, the mouth
    for axis in (0, 1):
        jump = ~(np.abs(np.diff(own, axis=axis)) < 0.12)
        one, two = [slice(None)] * 2, [slice(None)] * 2
        one[axis], two[axis] = slice(1, None), slice(None, -1)
        torn[tuple(one)] |= jump
        torn[tuple(two)] |= jump
    use = CHEEK & SOLVED & ~torn & there & np.isfinite(family).all(0)
    if use.sum() < 60:
        raise ValueError("脸颊上量不到几个点：头的大小、位置标得不对，或者脸颊是空的")
    at = places(own)
    low, high = np.array([box[0], box[2]], float), np.array([box[1], box[3]], float)
    half = np.maximum((high - low) / 2, [5, 0.04])
    inbox = (np.stack([turned(at), at[..., 2]], -1) - (low + high) / 2) / half
    weight = np.exp(-((np.hypot(inbox[..., 0], inbox[..., 1]) / 1.2) ** 4)) * (CHEEK & there)

    x, w, u = SPOT[use], weight[use], inbox[use]
    ways = family[:, use]
    ways = ways - ways.mean(1, keepdims=True)
    usual = ways.mean(0)
    ways = (ways - usual) / np.sqrt(len(ways) - 1)
    flat = np.c_[np.ones(len(x)), (x - x.mean(0)) / 20]
    good = ALIKE**2 * ways.T @ ways + OWN**2 * _near(x, x, 19.6) + FINE**2 * _near(x, x, 7.1)
    good += 0.09 * flat @ flat.T + READING**2 * np.eye(len(x))
    across, along = (SPOT[..., 0] - 45) / 40, (SPOT[..., 1] + 28) / 24
    for slope in np.gradient(family.mean(0)):  # the same form a little further up, round, wider or narrower
        for much in (1, across, along):
            way = np.nan_to_num((slope / STEP * much)[use])
            way = 1.9 * (way - way.mean())
            good += np.outer(way, way)
    gap = own[use] - usual - own[use].mean()
    rest = w < 0.1
    if rest.sum() > 30:
        odd = gap[rest] @ np.linalg.solve(good[np.ix_(rest, rest)], gap[rest]) / rest.sum()
        good *= max(1.0, odd) ** 2
    known = good + _hurt(u, u) * w[:, None] * w
    told = _hurt(inbox, u) * w
    if len(seen):
        rows, columns, much = np.array(seen, float).T
        k = rows.astype(int), columns.astype(int)
        uo, wo, h = inbox[k], weight[k], RISE[k]
        tilt = (h - h.mean()) / 20
        # a drawing lies off as a whole, leans, and wanders a little
        loose = 1 + np.outer(tilt, tilt) + 0.3**2 * np.exp(-(((h[:, None] - h) / 12) ** 2))
        side = _hurt(u, uo) * w[:, None] * wo
        edge = _hurt(uo, uo) * wo[:, None] * wo + LINE**2 * np.eye(len(h)) + LINE_OFF**2 * loose
        known = np.block([[known, side], [side.T, edge]])
        gap, told = np.r_[gap, much], np.concatenate([told, _hurt(inbox, uo) * wo], -1)
    found = weight * (told @ np.linalg.solve(known, gap))
    return np.maximum(found, 0) if found.max() > -found.min() else np.minimum(found, 0)


def filled(points, own, much, side=1):
    """The points of one side moved so that the chart `own` loses `much`. All go one way, level and square to the skin in
    the middle of the hurt, so the wires keep their order."""
    q = points * [side, 1, 1]
    a, b, out = polar(q)
    i, j = (b - RISE[0, 0]) / STEP, (a - ROUND[0, 0]) / STEP
    here = (q[:, 0] > 1e-4) & (i > 0) & (j > 0) & (i < CHEEK.shape[0] - 1) & (j < CHEEK.shape[1] - 1)
    i, j, out = i[here], j[here], out[here]
    i0, j0 = i.astype(int), j.astype(int)
    s, t = i - i0, j - j0

    def read(f):
        return (
            f[i0, j0] * (1 - s) * (1 - t)
            + f[i0 + 1, j0] * s * (1 - t)
            + f[i0, j0 + 1] * (1 - s) * t
            + f[i0 + 1, j0 + 1] * s * t
        )

    at = places(own)
    down, over = np.gradient(at, axis=(0, 1))
    square = np.cross(over, down)
    square *= np.sign((square * (at - INSIDE)).sum(-1))[..., None]
    square /= np.linalg.norm(square, axis=-1, keepdims=True) + 1e-12
    way = (square * np.abs(much)[..., None]).sum((0, 1)) * [1, 1, 0]
    way /= np.linalg.norm(way) + 1e-12
    skin = np.exp(
        -(((out - np.exp(read(np.nan_to_num(own, nan=-9)))) / 0.12) ** 4)
    )  # not the teeth behind it
    straight = (q[here] - INSIDE) / out[:, None]
    go = out * (np.exp(-read(much)) - 1) * skin / np.maximum(straight @ way, 0.5)
    new = q.copy()
    new[here] += go[:, None] * way
    return new * [side, 1, 1]
