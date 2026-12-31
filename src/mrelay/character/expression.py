# SPDX-License-Identifier: GPL-3.0-only
"""Blink and open jaw for a head that `head.build` made: they follow its own lids and lips, whatever the face. No bpy."""

from __future__ import annotations

import numpy as np

from .head import _sphere
from .shape import ease

DROP = 0.17  # how far the chin comes down, in half widths of the face
LID = ("Lash", "LashTips", "LashLow", "Crease")


def _halves(loop):
    """Upper and lower run of a closed loop from its inner to its outer corner, as heights over one x."""
    a = int(loop[:, 0].argmin())
    ring = np.roll(loop, -a, 0)
    b = int(ring[:, 0].argmax())
    one, two = ring[: b + 1], np.vstack([ring[b:], ring[:1]])[::-1]
    x = np.linspace(ring[0, 0], ring[b, 0], 60)
    one, two = (np.interp(x, np.maximum.accumulate(e[:, 0]), e[:, 2]) for e in (one, two))
    return x, np.maximum(one, two), np.minimum(one, two)


def _down_the_ball(p, move, ball, size):
    """Moved up or down by `move`, a point also follows the eyeball, so that a closed lid does not cut into it."""

    def deep(z):
        return np.sqrt(np.maximum(size**2 - (p[:, 0] - ball[0]) ** 2 - (z - ball[2]) ** 2, (0.3 * size) ** 2))

    return np.stack([0 * move, deep(p[:, 2]) - deep(p[:, 2] + move), move], 1)


def blink(p, lid, ball, size, role="skin"):
    x, top, low = _halves(lid)
    meet = low + 0.18 * (top - low)  # both lids meet close to the lower one
    at = np.clip(p[:, 0], x[0], x[-1])
    top, low, meet = (np.interp(at, x, line) for line in (top, low, meet))
    tall = (top - low).max() + 1e-9
    if role == "Lash" or role == "LashTips":
        move = meet - top
    elif role == "Crease":
        move = 0.35 * (meet - top)
    elif role == "LashLow":
        move = meet - low
    else:
        aside = np.maximum(x[0] - p[:, 0], p[:, 0] - x[-1])
        side = 1 - ease(aside, 0, 0.35 * tall)
        down = (meet - top) * (1 - ease(p[:, 2] - top, 0.05 * tall, 0.75 * tall))
        rise = (meet - low) * (1 - ease(low - p[:, 2], 0.05 * tall, 0.5 * tall))
        move = np.where(p[:, 2] > (top + low) / 2, down, rise) * side
        # The inside of the socket and the back of the head stay where they are.
        move = move * (1 - ease(p[:, 1], lid[:, 1].max() + 0.05, lid[:, 1].max() + 0.16))
    return p + _down_the_ball(p, move, ball, size)


def jaw(p, lips, neck, drop=DROP):
    x, top, low = _halves(lips)
    line = np.interp(np.clip(p[:, 0], x[0], x[-1]), x, (top + low) / 2)
    under = line - p[:, 2]
    gape = np.sqrt(np.clip(1 - (p[:, 0] / x[-1]) ** 2, 0, 1)) ** 0.8  # nothing in the corner of the mouth
    share = gape + (1 - gape) * ease(under, 0, 0.3)
    front = lips[:, 1].min()
    back = 1 - ease(p[:, 1], front + 0.35, front + 1.25)  # it turns before the ear
    held = ease(
        np.linalg.norm(p[:, None] - neck[None], axis=2).min(1), 0, 0.35
    )  # the neck does not come along
    move = np.where(under > 0, share, 0) * back * held * drop
    return p + np.stack([0 * move, 0.25 * move, -move], 1)


def keys(numbers, points, marks, pieces):
    """{piece: [(name, points)]} for the head and everything `head.features` laid on it. `pieces`: their points."""
    lid, lips, neck = (points[marks[k]] for k in ("lid", "lips", "neck"))
    size = numbers["features"]["ball"]
    ball = _sphere(lid + np.array([0, 0.035, 0]), size)
    out = {"Head": [("eyeBlink", blink(points, lid, ball, size)), ("jawOpen", jaw(points, lips, neck))]}
    for name in LID:
        if name in pieces:
            out[name] = [("eyeBlink", blink(pieces[name], lid, ball, size, name))]
    if "TeethLower" in pieces:
        out["TeethLower"] = [("jawOpen", pieces["TeethLower"] - [0, 0, 0.8 * DROP])]
    return out
