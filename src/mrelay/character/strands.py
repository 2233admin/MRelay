# SPDX-License-Identifier: GPL-3.0-only
"""Bone chains for hair and one field of weights that every layer shares. No bpy.

A weight depends only on where a point is, never on which piece it belongs to. The inner layer and the outer one that
lies on it get the same bones at the same place, so they swing together and do not come through each other. That is also
why a few chains are enough. Around the head a point blends between the two chains beside it, down the hair between the
two bones above and below it: at most four bones, which is what game engines take.
"""

from __future__ import annotations

import numpy as np

from .hair import _ease


def around(points, center, front):
    """Degrees round the head's upright axis: 0 in the middle of the group, minus on one side and plus on the other."""
    p = np.asarray(points, float) - np.asarray(center, float)
    return np.degrees(np.arctan2(p[:, 0], -p[:, 1] if front else p[:, 1]))


def place(points, *, center, top, count, bones, front=False):
    """Chains through the hair below `top`, spread by where the hair is and the same on both sides.

    Returns [{"at": degrees, "joints": bones + 1 points from the root to the hem}].
    """
    p = np.asarray(points, float)
    p = p[p[:, 2] < top]
    if len(p) < 8 * count:
        raise ValueError("这组头发在根部高度以下几乎没有点，放不了骨链；把 from 调高，或并进别的组")
    both = np.vstack([p, p * [-1, 1, 1] + [2 * center[0], 0, 0]])
    turn = around(both, center, front)
    at = np.quantile(turn, (np.arange(count) + 0.5) / count)
    at = (at - at[::-1]) / 2
    chains = []
    for i, a in enumerate(at):
        near = np.abs(at - a)
        near[i] = np.inf
        reach = near.min() / 2 if count > 1 else 90.0
        mine = both[np.abs(turn - a) <= max(reach, 4.0)]
        if not len(mine):  # between two pigtails there is nothing to swing
            continue
        hem = float(np.quantile(mine[:, 2], 0.03))
        levels = np.linspace(top, hem, bones + 1)
        step = (top - hem) / bones
        joints = []
        for z in levels:
            weight = np.exp(-(((mine[:, 2] - z) / (0.35 * step)) ** 2)) + 1e-12
            joints.append([*(weight @ mine[:, :2] / weight.sum()), z])
        chains.append({"at": float(a), "joints": np.array(joints)})
    if not chains:
        raise ValueError(f"{count} 条骨链都落在没有头发的地方；换个条数，左右两束用双数")
    return chains


def weigh(points, chains, *, center, front=False):
    """Weights per point: column 0 is the head, then every bone, chain after chain. Rows sum to 1, four at most."""
    p = np.asarray(points, float)
    bones = len(chains[0]["joints"]) - 1
    out = np.zeros((len(p), 1 + bones * len(chains)))
    turn = around(p, center, front)
    at = np.array([c["at"] for c in chains])
    for i, chain in enumerate(chains):
        share = np.interp(turn, at, np.eye(len(at))[i]) if len(at) > 1 else np.ones(len(p))
        z = chain["joints"][:, 2]
        # A bone is felt most in its middle; half a bone above the first joint the hair belongs to the head.
        down = np.clip((z[0] - p[:, 2]) / (z[0] - z[-1]) * bones - 0.5, -1, bones - 1)
        low = np.minimum(np.floor(down).astype(int), bones - 2) if bones > 1 else np.full(len(p), -1)
        part = _ease(down - low)
        for bone, value in ((low, 1 - part), (low + 1, part)):
            column = np.where(bone < 0, 0, 1 + i * bones + bone)
            np.add.at(out, (np.arange(len(p)), column), share * value)
    out[out < 1e-3] = 0
    return out / out.sum(1, keepdims=True)


def names(group, chains):
    """hair_<group>_<number from the middle>_<bone from the root>, with .L or .R off the middle."""
    n = len(chains)
    out = []
    for i, chain in enumerate(chains):
        far = i - (n - 1) / 2
        side = "" if far == 0 else ".L" if far > 0 else ".R"
        number = int(np.ceil(abs(far))) + (n % 2)
        out.append([f"hair_{group}_{number}_{k + 1}{side}" for k in range(len(chain["joints"]) - 1)])
    return out


def stretch(rest, posed, edges):
    """How much longer or shorter the edges get: the share of edges off by over a third, and the worst ratio."""
    a, b = (np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1) for p in (rest, posed))
    keep = a > np.median(a) * 0.05
    ratio = np.maximum(b[keep], 1e-9) / a[keep]
    ratio = np.maximum(ratio, 1 / ratio)
    return float((ratio > 4 / 3).mean()), float(ratio.max())
