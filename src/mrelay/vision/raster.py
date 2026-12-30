# SPDX-License-Identifier: GPL-3.0-only
"""Triangles into pixels: which one is in front, and how far away it is. No bpy, no graphics card, no
window."""

from __future__ import annotations

import numpy as np

EDGE = 1e-9  # a pixel whose middle lies on the side of a triangle belongs to it


def _counted(many):
    """0, 1, .. for each of `many`, one after the other, and which of them it is."""
    which = np.repeat(np.arange(len(many)), many)
    return which, np.arange(len(which)) - np.repeat(np.cumsum(many) - many, many)


def _usable(corners):
    """(the triangles that are finite and not seen edge-on, their numbers, twice their area in the
    picture)."""
    p = np.asarray(corners, float)
    p = p.reshape(-1, 3, p.shape[-1])
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    with np.errstate(invalid="ignore", over="ignore"):
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    use = np.flatnonzero(np.isfinite(p).all((1, 2)) & np.isfinite(area) & (np.abs(area) > 1e-12))
    return p[use], use, area[use]


def _spans(p, height, width):
    """The rows of pixels the triangles cover: (which triangle, row, first column, how many columns)."""
    top = np.clip(np.ceil(p[..., 1].min(1) - EDGE), 0, height).astype(int)
    low = np.clip(np.floor(p[..., 1].max(1) + EDGE), -1, height - 1).astype(int)
    which, y = _counted(np.maximum(low - top + 1, 0))
    y = y + top[which]
    left, right = np.full(len(y), np.inf), np.full(len(y), -np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        one, two = p[which, i], p[which, j]
        rise = two[:, 1] - one[:, 1]
        share = (y - one[:, 1]) / np.where(rise == 0, np.inf, rise)
        on = (rise != 0) & (share >= -EDGE) & (share <= 1 + EDGE)
        x = one[:, 0] + np.clip(share, 0, 1) * (two[:, 0] - one[:, 0])
        left[on], right[on] = np.minimum(left, x)[on], np.maximum(right, x)[on]
    left = np.clip(np.ceil(left - EDGE), 0, width).astype(int)
    right = np.clip(np.floor(right + EDGE), -1, width - 1).astype(int)
    return which, y, left, np.maximum(right - left + 1, 0)


def covered(corners, height, width):
    """Where there is any triangle at all, `corners` as for `frontmost` or without the depth. Much quicker
    than that."""
    _, y, left, many = _spans(_usable(corners)[0], height, width)
    y, left, many = y[many > 0], left[many > 0], many[many > 0]
    # one step up where a row of pixels begins, one down behind its end
    size, start = height * (width + 1), y * (width + 1) + left
    steps = np.bincount(start, minlength=size) - np.bincount(start + many, minlength=size)
    return np.cumsum(steps.reshape(height, width + 1), 1)[:, :width] > 0


def frontmost(corners, height, width, chunk=1_000_000):
    """Which triangle is in front at every pixel, and how far away it is: (number or -1, depth or infinite).

    `corners` is (triangles, 3, [column, row, depth]); pixel n has its middle at n, and less depth is nearer.
    Every triangle is cut into its rows of pixels, so only what it covers is looked at, not the box round
    it."""
    first, deep = np.full(height * width, -1), np.full(height * width, np.inf)
    p, use, area = _usable(corners)
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    slope = (
        np.stack(  # how the depth changes from one column, and from one row, to the next
            [
                (b[:, 2] - a[:, 2]) * (c[:, 1] - a[:, 1]) - (c[:, 2] - a[:, 2]) * (b[:, 1] - a[:, 1]),
                (c[:, 2] - a[:, 2]) * (b[:, 0] - a[:, 0]) - (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0]),
            ],
            1,
        )
        / (area[:, None])
    )
    which, y, left, many = _spans(p, height, width)
    for part in np.split(np.arange(len(y)), np.flatnonzero(np.diff(np.cumsum(many) // chunk)) + 1):
        row, step = _counted(many[part])
        if not len(row):
            continue
        row = part[row]
        x, t = left[row] + step, which[row]
        far = a[t, 2] + (x - a[t, 0]) * slope[t, 0] + (y[row] - a[t, 1]) * slope[t, 1]
        at = y[row] * width + x
        nearer = far < deep[at]
        t, at, far = t[nearer], at[nearer], far[nearer]
        np.minimum.at(deep, at, far)
        won = far == deep[at]
        first[at[won]] = use[t[won]]
    return first.reshape(height, width), deep.reshape(height, width)
