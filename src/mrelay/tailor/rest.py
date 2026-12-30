# SPDX-License-Identifier: GPL-3.0-only
"""Has the cloth come to rest? Read off successive frames. No bpy here: the solving Blender uses it too."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

SPEED = 5.0  # mm/s, what 99 of 100 points stay under
LEFT = 3.0  # mm, the way they still have to go
LOOK = 7  # frames


def steps(frames):
    """How far 99 of 100 points moved from each frame to the next, in millimetres."""
    return [float(np.percentile(np.linalg.norm(b - a, axis=1), 99)) * 1000 for a, b in pairwise(frames)]


def state(moved, fps):
    """{"speed" mm/s, "left" mm, "settled"} from the latest steps. Slowing cloth goes on by a geometric
    series, so slow is not enough: a hem that creeps at one speed has no end in sight."""
    last = np.maximum(np.asarray(moved[-LOOK:], float), 1e-6)
    if len(last) < LOOK:
        return {"speed": None, "left": None, "settled": False}
    speed = float(last[-3:].mean() * fps)
    # cloth sticks and slips, so the trend is fitted to all the steps, not read off two of them
    slope, now = np.polyfit(np.arange(LOOK) - LOOK + 1.0, np.log(last), 1)
    keeps = float(np.exp(slope))
    left = float(np.exp(now) * keeps / (1 - keeps)) if keeps < 0.995 else None
    still = float(last.max()) * fps < SPEED / 5  # under a millimetre a second nobody sees it move
    calm = float(last.max()) * fps < 2 * SPEED and speed < SPEED
    return {
        "speed": round(speed, 2),
        "left": None if left is None else round(left, 2),
        "settled": bool(still or (calm and left is not None and left < LEFT)),
    }
