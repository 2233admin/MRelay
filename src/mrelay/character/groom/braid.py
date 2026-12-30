# SPDX-License-Identifier: GPL-3.0-only
"""Braids: strands that go over and under each other along one line. Every strand is a lock like any other and comes out of
an opening of its own, so a braid hangs on the same net as the rest of the hair.

The kinds of weave are those braiding has; the paths are the plain curves for them, a strand going from side to side once
while it goes up and down twice."""

from __future__ import annotations

import numpy as np

from .guide import unit
from .store import ease as _soft

KINDS = ("三股", "反三股", "鱼骨", "麻花")
START = {"三股": 3, "反三股": 3, "鱼骨": 6, "麻花": 2}
STEPS = 8  # places on a strand for each time it goes there and back


def weave(line, half, out, kind="三股", strands=0, turns=0.0):
    """[(points in space, half width)] of the strands of a braid along `line` with half its width `half` at every place;
    `out` points away from the head there. `turns`: how often one strand goes there and back, 0 as the width asks."""
    if kind not in KINDS:
        raise ValueError(f"编法只有：{'、'.join(KINDS)}")
    strands = int(strands) or START[kind]
    least = 2 if kind == "麻花" else 3
    if not least <= strands <= 8:
        raise ValueError(f"{kind}要 {least} 到 8 股")
    line, half = np.asarray(line, float), np.broadcast_to(np.asarray(half, float), len(line))
    long = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    turns = float(turns) or max(1.0, round(long / (4.5 * float(half.mean())) * 2) / 2)
    if not 0.5 <= turns <= 20:
        raise ValueError("turns 写 0.5 到 20：一股从这边到那边再回来算一次")
    many = max(9, round(STEPS * turns) + 1)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    told, at = np.c_[line, half, np.asarray(out, float)], np.linspace(0, long, many)
    p = np.stack([np.interp(at, far, told[:, k]) for k in range(told.shape[1])], 1)
    centre, wide, away = p[:, :3], p[:, 3], p[:, 4:]
    run = unit(np.gradient(centre, axis=0))
    away = unit(away - (away * run).sum(1)[:, None] * run)
    side = np.cross(run, away)
    t = np.linspace(0, 1, many)
    calm = (0.45 + 0.55 * _soft(t / 0.1)) * (1 - 0.8 * _soft((t - 0.86) / 0.14))  # gathered at both ends
    made = []
    for k in range(strands):
        a = 2 * np.pi * (turns * t + k / strands)
        if kind == "麻花":
            x, z, own = 0.45 * np.cos(a), 0.45 * np.sin(a), 0.52
        elif kind == "鱼骨":
            x, z, own = 0.66 * np.arcsin(np.sin(a)) * 2 / np.pi, 0.2 * np.sin(2 * a), 1.7 / strands
        else:
            x, z, own = 0.55 * np.sin(a), 0.3 * np.sin(2 * a), 1.35 / strands
            if kind == "反三股":
                z = -z
        made.append(
            (
                centre + (x * calm * wide)[:, None] * side + (z * calm * wide)[:, None] * away,
                float(own * wide.max()),
            )
        )
    return made
