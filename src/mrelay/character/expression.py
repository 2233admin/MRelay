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


def closed(lid):
    """Where both lids meet: one smooth arc from corner to corner, and how far the upper and lower lid are from it.

    The opening itself can have steps in its corners. What lies along the lid has to follow a smooth line, or a
    shut eye turns into a wave."""
    x, top, low = _halves(lid)
    u = (x - x[0]) / (x[-1] - x[0])
    ends = (low + 0.25 * (top - low))[[0, -1]]  # low, so that the cheek hardly has to come up
    chord = ends[0] + (ends[1] - ends[0]) * u
    sag = np.median((chord - low)[(u > 0.35) & (u < 0.65)])
    meet = chord - 0.7 * sag * 4 * u * (1 - u)
    down, up = (np.polyval(np.polyfit(u, meet - line, 3), u) for line in (top, low))
    return x, top, low, meet, down, up


def _rim(x, top, low, meet):
    """Points close together along the whole opening, the upright ends included, and how far each one moves."""
    ring = np.vstack([np.c_[x, low], np.c_[x, top][::-1], [[x[0], low[0]]]])
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    at = np.linspace(0, far[-1], 240, endpoint=False)
    ring = np.c_[np.interp(at, far, ring[:, 0]), np.interp(at, far, ring[:, 1])]
    return ring, np.interp(ring[:, 0], x, meet) - ring[:, 1]


def _flat(p, move, lid, x):
    """The same for eyes that lie flat in the face, as drawn ones do: along the slope of the opening, no bulge."""
    a = int(lid[:, 0].argmin())
    ring = np.roll(lid, -a, 0)
    b = int(ring[:, 0].argmax())
    runs = ring[: b + 1], np.vstack([ring[b:], ring[:1]])[::-1]
    mid = np.linspace(x[0], x[-1], 9)[2:-2]
    one, two = (
        np.c_[[np.interp(mid, np.maximum.accumulate(r[:, 0]), r[:, k]) for k in (1, 2)]].T for r in runs
    )
    slope = np.median((one - two)[:, 0] / np.where(np.abs(one - two)[:, 1] < 1e-6, 1e-6, (one - two)[:, 1]))
    return np.stack([0 * move, np.clip(slope, -0.6, 0.6) * move, move], 1)


def blink(p, lid, ball, size, role="skin"):
    """`ball` None: the eyes lie flat in the face."""
    x, top, low, meet, down, up = closed(lid)
    at = np.clip(p[:, 0], x[0], x[-1])
    tall = (top - low).max() + 1e-9
    if role == "Lash" or role == "LashTips":
        move = np.interp(at, x, down)
    elif role == "Crease":
        move = 0.35 * np.interp(at, x, down)
    elif role == "LashLow":
        move = np.interp(at, x, up)
    else:
        # Skin goes with the part of the lid next to it, less and less away from it.
        ring, gone = _rim(x, top, low, meet)
        move = np.zeros(len(p))
        near = np.nonzero(
            (p[:, 0] > x[0] - tall) & (p[:, 0] < x[-1] + tall) & (np.abs(p[:, 2] - meet.mean()) < 2.5 * tall)
        )[0]
        away = p[near][:, None, ::2] - ring[None]
        aside = np.maximum(x[0] - p[near, 0], p[near, 0] - x[-1])[:, None] > 0
        away[..., 0] *= np.where(aside, 2, 1)  # beside the corners it fades sooner: the nose stays as it is
        d = np.linalg.norm(away, axis=2)
        w = 1 / (d + 0.01 * tall) ** 4
        move[near] = (w @ gone) / w.sum(1) * (1 - ease(d.min(1), 0.03 * tall, 0.8 * tall))
        # The inside of the socket and the back of the head stay where they are.
        move = move * (1 - ease(p[:, 1], lid[:, 1].max() + 0.05, lid[:, 1].max() + 0.16))
    if ball is None:
        return p + _flat(p, move, lid, x)
    return p + _down_the_ball(p, move, ball, size)


def jaw(p, lips, neck, drop=DROP, below=None):
    """`below`: for points at the mouth, 1 on the lower lip and -1 on the upper; 0 goes by height."""
    x, top, low = _halves(lips)
    line = np.interp(np.clip(p[:, 0], x[0], x[-1]), x, (top + low) / 2)
    under = line - p[:, 2]
    if below is not None:
        under = np.where(below > 0.5, np.maximum(under, 1e-6), np.where(below < -0.5, -1, under))
    gape = np.sqrt(np.clip(1 - (p[:, 0] / x[-1]) ** 2, 0, 1)) ** 0.8  # nothing in the corner of the mouth
    # Under a small mouth the whole chin has to come along soon, or a narrow tongue of skin is pulled out of it.
    small = x[-1] < 0.12
    if small:  # away from the lip itself no hard edge runs down from its corners
        soft = 1 - ease(np.abs(p[:, 0]), 0, 2.2 * x[-1])
        gape = gape + (soft - gape) * ease(under, 0.05 * x[-1], 0.8 * x[-1])
    share = gape + (1 - gape) * ease(under, 0, 2.5 * x[-1] if small else 0.3)
    if small:  # only the chin: the cheeks keep the outline of the face
        share = share * (1 - 0.9 * ease(np.abs(p[:, 0]), 1.5 * x[-1], 0.75))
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
