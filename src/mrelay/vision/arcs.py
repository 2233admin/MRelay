# SPDX-License-Identifier: GPL-3.0-only
"""What the parts of a drawn eye are known to be before looking: iris and pupil are ellipses, a lid is one
swing of the pen from corner to corner. Only size and place are measured: a stray pixel cannot make a spike.
numpy only."""

from __future__ import annotations

import numpy as np


def _solve(gap, q, step, rounds=40):
    """Levenberg and Marquardt with slopes taken by small steps."""
    hold, now = 1e-3, gap(q)
    for _ in range(rounds):
        slope = np.stack([(gap(q + d) - now) / s for d, s in zip(np.diag(step), step, strict=True)], 1)
        a, b = slope.T @ slope, slope.T @ now
        move = np.linalg.solve(a + hold * np.diag(np.diag(a) + 1e-9), -b)
        new = gap(q + move)
        if new @ new < now @ now:
            done = np.abs(move / step).max() < 1
            q, now, hold = q + move, new, hold / 5
            if done:
                break
        else:
            hold *= 6
            if hold > 1e8:
                break
    return q


def _soft(r, size):
    """Far misses count little (Cauchy)."""
    return size * np.sqrt(np.log1p((r / size) ** 2))


TALL = 1.2  # an iris is drawn a little higher than wide


def ellipse(points, level=None, tall=TALL):
    """(x, y, half width, half height) of the upright ellipse a drawn iris is part of. Both lids may cut it:
    give only the points in between; one that does not lie on it is let go. `level`: the height of the pupil,
    which sits in the middle. What the lids hide goes by these two habits of drawing, `tall` and `level`."""
    p = np.asarray(points, float)
    half = np.ptp(p[:, 0]) / 2
    level = np.median(p[:, 1]) if level is None else level
    start = np.array([(p[:, 0].min() + p[:, 0].max()) / 2, level, half, half * tall])
    many = np.sqrt(len(p))

    def gap(q):
        r = np.hypot(*((p - q[:2]) / np.maximum(q[2:], 1e-3)).T)
        off = (r - 1) * np.sqrt(np.abs(q[2] * q[3]))
        habit = 0.25 * half * (q[3] / q[2] - tall), 0.25 * (q[1] - level)
        return np.r_[_soft(off, 0.03 * half), np.array(habit) * many]

    return _solve(gap, start, np.full(4, 1e-3 * half))


def inside(e, shape):
    y, x = np.indices(shape)
    return ((x - e[0]) / e[2]) ** 2 + ((y - e[1]) / e[3]) ** 2 <= 1


def swing(start, end, points, count, unit):
    """`count` places, evenly along it, on the one arc (a cubic Bezier) from corner to corner that runs
    through the points (x rising). `unit`: how large the thing is; a hundredth of it is a good fit."""
    a, b, p = (np.asarray(v, float) for v in (start, end, points))
    span = b[0] - a[0]
    t = np.linspace(0, 1, 81)[:, None]
    parts = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t**2 * (1 - t), t**3

    def curve(q):
        # the handles reach inwards, never past each other: the arc cannot turn back
        reach = 0.5 * span / (1 + np.exp(-q[[0, 2]]))
        return (
            parts[0] * a
            + parts[1] * np.array([a[0] + reach[0], a[1] + q[1]])
            + parts[2] * np.array([b[0] - reach[1], b[1] + q[3]])
            + parts[3] * b
        )

    def gap(q):
        c = curve(q)
        off = p[:, 1] - np.interp(p[:, 0], c[:, 0], c[:, 1])
        # steep near the corners: there a miss sideways looks large
        lean = np.interp(p[:, 0], c[:, 0], np.gradient(c[:, 1]) / np.maximum(np.gradient(c[:, 0]), 1e-6))
        return np.r_[_soft(off / np.hypot(1, lean), 0.03 * unit), 0.02 * unit * q[[0, 2]]]

    rise = np.median(p[:, 1] - np.interp(p[:, 0], [a[0], b[0]], [a[1], b[1]])) * 1.3
    c = curve(_solve(gap, np.array([0.0, rise, 0.0, rise]), np.array([1e-3, 1e-3 * unit] * 2)))
    far = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    at = np.linspace(0, far[-1], count)
    return np.stack([np.interp(at, far, c[:, k]) for k in (0, 1)], 1)
