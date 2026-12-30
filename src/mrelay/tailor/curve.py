# SPDX-License-Identifier: GPL-3.0-only
"""Lines and Bezier curves as points."""

from __future__ import annotations

import numpy as np


def bezier(points, n=40):
    """A straight line through two points, a cubic through four."""
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    if len(p) == 2:
        return p[0] + (p[1] - p[0]) * t
    if len(p) == 4:
        return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t * t * p[2] + t**3 * p[3]
    raise ValueError("一段曲线要 2 个点（直线）或 4 个点（贝塞尔）")


def length(curve):
    return float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())
