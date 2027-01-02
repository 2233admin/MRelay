# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""One change of a head: a stretch of it, a way, and one number. Everything on the head is moved by where it is, so
eyes, teeth and brows go along, and doing it again with another number is a matter of changing that number.

`at` holds the places of the chin, the eye and the ear; lengths are in distances from eye to chin, the chin is 0."""

from __future__ import annotations

import numpy as np

STRETCHES = {  # from, to, and how far it eases out below and above; none reaches the eyes, flat sheets that a push would bend
    "脖子": (-9.0, -0.05, 0.1, 0.35),
    "下巴": (-0.1, 0.2, 0.15, 0.3),
    "下半张脸": (-0.1, 0.52, 0.15, 0.26),
    "嘴和鼻子": (0.3, 0.58, 0.25, 0.2),
    "额头": (1.5, 2.1, 0.25, 0.5),
}
WAYS = ("前后", "宽窄")
MOST = 0.3


def _ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def weight(points, at, stretch, way, foot=None):
    """(n,) how much of the change each point gets. `foot`: the height where the neck is sewn on and stays."""
    far = at["eye"][2] - at["chin"]
    low, high, under, over = STRETCHES[stretch]
    up = (points[:, 2] - at["chin"]) / far
    out = _ease((up - low + under) / under) * _ease((high + over - up) / over)
    ahead = _ease((at["ear"][1] - points[:, 1]) / (0.6 * far))  # 0 from the ears back, 1 on the face
    if stretch == "脖子":
        out = out * (1 - ahead * _ease((up + 0.1) / 0.1))  # the jaw over it stays
        if foot is not None:
            out = out * _ease((points[:, 2] - foot) / (0.12 * far))
    elif way == "前后":
        out = out * ahead
    return out


def pushed(points, at, stretch, way, amount, foot=None):
    """The points after it. Forward and wider are above 0."""
    if stretch not in STRETCHES or way not in WAYS:
        raise ValueError(f"只能推 {'、'.join(STRETCHES)}，方向是 {'、'.join(WAYS)}")
    far = at["eye"][2] - at["chin"]
    points = np.asarray(points, float)
    out, much = points.copy(), weight(points, at, stretch, way, foot) * amount * far
    if way == "前后":
        out[:, 1] -= much
    else:
        out[:, 0] += np.sign(points[:, 0]) * _ease(np.abs(points[:, 0]) / (0.35 * far)) * much
    return out
