# SPDX-License-Identifier: GPL-3.0-only
"""Refine the palm-to-finger transition using local, synthetic bending tests."""

import numpy as np


def _move(points, origin, axis, degrees):
    a = np.deg2rad(degrees)
    p = points - origin
    return np.cross(axis, p) * np.sin(a) + (np.outer(p @ axis, axis) - p) * (1.0 - np.cos(a))


def refine(finger, xyz, edges, thumb=False, support=None):
    """Adjust the first joint only. Preserve the palm and distal joint weights."""
    ids = finger.ids
    bones = finger.joints
    shaft = bones[-1] - bones[0]
    length = np.linalg.norm(shaft)
    axis = np.cross(shaft / length, finger.normal)
    if support is None:
        support = np.ones(len(ids))
    original = finger.weights * support[:, None]
    original[:, 0] += 1.0 - support
    t = ((xyz[ids] - bones[0]) @ shaft) / (length * length)
    mobile = (t < 0.50) & (original[:, 1] > 0.001) & (original[:, 3] == 0.0)
    if not mobile.any():
        return 0
    # Preserve compact indexing for large meshes. Adjacent palm vertices
    # have no motion when testing this single digit in isolation.
    incident = edges[np.isin(edges, ids[mobile]).any(axis=1)]
    if not len(incident):
        return 0
    rows = np.unique(np.r_[ids, incident.ravel()])
    x = xyz[rows]
    a, b = np.searchsorted(rows, incident).T
    idx = np.searchsorted(rows, ids)
    rest = x[a] - x[b]
    sizes = np.linalg.norm(rest, axis=1)
    safe = np.maximum(sizes, 0.035 * length)
    q = np.zeros(len(rows))
    q[idx] = 1.0 - original[:, 0]
    lower = q.copy()
    lower[idx[mobile]] = original[mobile, 2]
    # Simulate the offsets of a bent finger from the tip joint back to the
    # knuckle. Include partial curls so extension stays stable as well.
    poses = []
    for angle, middle, tip in ((47, 55, 30), (52, 0, 0), (26, 35, 16), (-15, 0, 0)):
        if thumb:
            angle, middle, tip = angle * 0.65, middle * 0.55, tip * 0.75
        offset = _move(x, bones[0], axis, angle)
        second = _move(x, bones[1], axis, middle)
        third = _move(x, bones[2], axis, tip)
        third += _move(third, 0.0, axis, middle)
        local = second[idx] * (original[:, 2] + original[:, 3])[:, None] + third[idx] * original[:, 3, None]
        local += _move(local, 0.0, axis, angle)
        fixed = rest.copy()
        extra = np.zeros_like(x)
        extra[idx] = local
        fixed += extra[a] - extra[b]
        poses.append((fixed, offset[a], offset[b]))
    fixed, da, db = (np.stack(chunk) for chunk in zip(*poses))

    def assess(values):
        d = fixed + da * values[a, None] - db * values[b, None]
        size = np.maximum(1.0e-10, np.linalg.norm(d, axis=2))
        strain = (size - sizes) / safe
        excess = np.maximum(np.abs(strain) - 0.15, 0.0)
        return d / size[:, :, None], strain, np.sum(excess**2), np.max(np.abs(strain), axis=1)

    best = q.copy()
    unit, strain, score, peak = assess(q)
    if peak.max() < 0.31:
        return 0
    base = float(score)
    # Begin near a smooth blend. Starting from an already inverted edge
    # can put a length optimiser on the wrong side of the folded surface.
    dist = np.zeros(len(rows))
    dist[idx] = np.inf
    for _ in range(12):
        np.minimum.at(dist, a, dist[b] + sizes)
        np.minimum.at(dist, b, dist[a] + sizes)
    best = np.clip(dist / (0.32 * length), lower, q)
    unit, strain, score, _ = assess(best)
    for _ in range(16):
        loss = np.sign(strain) * np.maximum(np.abs(strain) - 0.15, 0.0)
        grad = np.zeros(len(rows))
        diag = np.full(len(rows), 0.015)
        for endpoint, derivative in ((a, da), (b, -db)):
            rate = np.sum(unit * derivative, axis=2) / safe
            grad += np.bincount(endpoint, np.sum(rate * loss, axis=0), minlength=len(rows))
            diag += np.bincount(endpoint, np.sum(rate * rate, axis=0), minlength=len(rows))
        trial = np.clip(best - 0.8 * grad / diag, lower, q)
        new_unit, new_strain, new_score, new_peak = assess(trial)
        if new_score >= score:
            break
        best, score, unit, strain = trial, new_score, new_unit, new_strain
    if score >= base * 0.95 or np.any(np.max(np.abs(strain), axis=1) > np.maximum(0.30, peak) + 0.001):
        return 0
    delta = q[idx] - best[idx]
    delta[delta < 0.0001] = 0.0
    delta /= support
    out = finger.weights.copy()
    out[:, 0] += delta
    out[:, 1] -= delta
    if out[:, 1].sum() < 1.0:
        return 0
    finger.weights = out
    return int(np.count_nonzero(delta))


def balance(plan, xyz, edges, slices, batch):
    """Refine prepared weights before writing. Resolve duplicated UVs once."""
    starts = {obj: first for obj, first, _ in slices}
    entries = {starts[obj] + i: vals for obj, i, _, _, _, vals in batch}
    adjusted = 0
    for n, finger in enumerate(plan):
        ids = finger.ids
        support = np.array([1.0 - entries[i][1] if len(entries[i]) == 5 else 1.0 for i in ids])
        if np.min(support) < 0.15:
            continue
        original = finger.weights.copy()
        if not refine(finger, xyz, edges, n == 0, support=support):
            continue
        delta = (finger.weights[:, 0] - original[:, 0]) * support
        # A split UV copy must receive the same adjustment even where
        # separate faces see different neighbours on opposite sides.
        _, index = np.unique(np.rint(xyz[ids] * 100000).astype(np.int64), axis=0, return_inverse=True)
        index = index.ravel()
        delta = (np.bincount(index, delta) / np.bincount(index))[index]
        for i, extra in zip(ids, delta):
            if extra <= 0.0001:
                continue
            vals = entries[i]
            extra = min(float(vals[-3]), float(extra))
            vals[0] += extra
            vals[-3] -= extra
            adjusted += 1
    return adjusted
