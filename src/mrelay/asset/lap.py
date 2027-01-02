# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""One sheet over another. Where two locks lie almost in one surface, which of them shows is chance: they cross,
and the seam one sees is the ragged line of the crossing and not the edge of a lock. The sheet that lies on top
has to lie on top along its whole edge: flush at the root, further off the further it has fallen."""

from __future__ import annotations

import numpy as np

CLEAR = 0.0005  # nearer than this is not over, it is through


def read(height):
    """`height`: how far every point of the upper sheet stands over the lower one, nan where there is none below.
    How much of the lap is buried, and how deep."""
    over = np.asarray(height, float)
    over = over[~np.isnan(over)]
    buried = over < CLEAR
    return {
        "points": len(over),
        "buried": float(buried.mean()) if len(over) else 0.0,
        "deep": float(max(0.0, -over.min())) if len(over) else 0.0,
        "clean": not buried.any(),
    }


def lift(height, gap, faces, free=1.0, ease=12):
    """How far every point of the upper sheet has to rise to stand `gap` over the lower one, and its neighbours
    with it, so that the sheet swells instead of taking a step. `height` is nan where nothing lies below. `free`
    is 0 for a point that is root, tucked into the parting, and is to stay there, and 1 for one that hangs."""
    faces = np.asarray(faces)
    need = np.nan_to_num(np.maximum(gap - np.asarray(height, float), 0) * free, nan=0.0)
    many = np.maximum(np.bincount(faces.ravel(), minlength=len(need)), 1)
    rise, rests = (
        need.copy(),
        need > 0,
    )  # one that rests on the lower sheet does not follow its deeper neighbours
    for _ in range(ease):
        total = np.zeros(len(need))
        for i in range(faces.shape[1]):
            np.add.at(
                total, faces[:, i], (rise[np.roll(faces, -1, 1)[:, i]] + rise[np.roll(faces, 1, 1)[:, i]]) / 2
            )
        rise = np.where(rests, need, np.maximum(need, total / many))
    return rise
