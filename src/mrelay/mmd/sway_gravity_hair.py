# SPDX-License-Identifier: GPL-3.0-only
"""Gravity drape of long hair when the head is tipped away from upright.

All geometric inputs are centimetres in one fixed space. Keep the Kawaii
result when upright, using a damped, length-preserving projection on inversion.
"""

import numpy as np


def _length(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def _unit(v, fallback):
    d = _length(v)
    return np.where(d > 1.0e-7, v / np.maximum(d, 1.0e-7), fallback)


def _ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _smooth(values, fps):
    # Offline, time-symmetric smoothing avoids changing the timing of a roll.
    radius = max(1, round(0.12 * fps))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / (0.055 * fps)) ** 2)
    pad = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    return sum(w * pad[i : i + len(values)] for i, w in enumerate(kernel / kernel.sum()))


def _head(capsules, rest):
    # The head axis also works for a clip that starts upside down. Orient its
    # sign using the bind pose because some head bones point towards the neck.
    for names in (
        ("頭", "head", "spine.006"),
        ("首", "neck", "spine.004"),
        ("上半身2", "chest", "spine.003"),
    ):
        for name, p, r in capsules:
            if name.lower().split(":")[-1] not in names:
                continue
            sign = -1.0 if name in rest and rest[name][1, 2] < rest[name][0, 2] else 1.0
            direction = sign * (p[:, 1] - p[:, 0])
            return _unit(direction, [0.0, 0.0, 1.0]), p[:, 0], r
    return None


def _push(origin, v, segment, colliders, radius, amount):
    # Check the interior of long links in addition to the moving joint. Group
    # capsules by frame, without stepping through frames in Python.
    if colliders is None:
        return v
    a, ab, inv, r = colliders
    for fraction in (0.5, 1.0):
        offset = origin[:, None] + fraction * (segment * v)[:, None] - a
        along = np.clip(np.sum(offset * ab, axis=2, keepdims=True) * inv, 0.0, 1.0)
        delta = offset - along * ab
        d = _length(delta)
        gain = np.clip((r + radius) / np.maximum(d, 1.0e-6) - 1.0, 0.0, 4.0)
        if not gain.any():
            continue
        push = np.sum(delta * gain, axis=1) / np.maximum(1.0, np.sum(gain > 0, axis=1))
        v = _unit(v + amount * push / (segment * fraction), v)
    return v


def _floor_limit(v, origin, segment, gravity, height, bias):
    # Constrain the elevation on the link sphere, letting the remaining
    # length extend across the floor in the existing azimuth.
    down = v @ gravity[:, None]
    room = (-origin @ gravity[:, None] - height) / segment
    clipped = np.minimum(down, np.clip(room, -0.95, 1.0))
    across = _unit(v - down * gravity, bias)
    return across * np.sqrt(np.maximum(0.0, 1.0 - clipped**2)) + clipped * gravity


def apply(
    chains, rest, poses, colliders, fps, positions, gravity, stats, *, strength=1.0, floor=None, radii=None
):
    """Update hair tracks only. floor is the ground offset on the up axis."""
    runs = [run for run in chains.get("hair", ()) if run]
    if not runs or not strength or gravity is None:
        return
    g = np.asarray(gravity, dtype=float)
    if g.shape != (3,) or not np.isfinite(g).all() or np.linalg.norm(g) < 1.0e-7:
        return
    g = g / np.linalg.norm(g)
    head = _head(colliders, rest)
    roots = np.stack([poses[run[0]][:, 0] for run in runs], axis=0)
    center = roots.mean(axis=0)
    if head is not None:
        axis, anchor, head_radius = head
    else:
        # Use the collective hair direction on rigs without named head bones.
        axis = _unit(np.mean([poses[r[0]][:, 0] - poses[r[-1]][:, 1] for r in runs], axis=0), -g)
        anchor = center
        head_radius = 0.0
    tilt = axis @ g[:, None]
    target = _ease((tilt + 0.68) / 1.59)
    # Reserve extra thickness through the rolling contact. A partial NLA
    # influence blends rotations, so its tip may dip below both end poses.
    transition = 1.0 - _ease((tilt - 0.79) / 0.18)
    if not target.any():
        return
    # Bias the response slightly behind the rotating skull.
    follow = target.copy()
    decay = np.exp(-1.0 / (0.064 * fps))
    for i in range(1, len(follow)):
        follow[i] = (1.0 - decay) * target[i] + decay * follow[i - 1]
    follow = _smooth(follow, fps)
    follow[follow < 0.0001] = 0.0
    active = follow > 0
    if not active.any():
        return
    capsule_arrays = None
    if colliders:
        a = np.stack([p[:, 0] for _, p, _ in colliders], axis=1)
        ab = np.stack([p[:, 1] - p[:, 0] for _, p, _ in colliders], axis=1)
        inv = 1.0 / np.maximum(np.sum(ab * ab, axis=2, keepdims=True), 1.0e-9)
        capsule_arrays = a, ab, inv, np.array([r for _, _, r in colliders])[None, :, None]
    peak_drop = 0.0
    count = 0
    sideways = np.cross(g, np.eye(3)[np.argmin(abs(g))])
    # When a lock lies in the roll plane, both its tangent and lateral
    # offset can point straight up. Reserve a stable direction transverse
    # to that plane so the tip cannot flip sides at the gravity pole.
    swing = axis - g * (axis @ g[:, None])
    lateral = swing[np.argmax(_length(swing))]
    if np.linalg.norm(lateral) > 0.25:
        sideways = np.cross(g, lateral)
    sideways /= np.linalg.norm(sideways)
    if sideways[1] < 0.0:
        sideways = -sideways
    for run, root in zip(runs, roots):
        sizes = np.array([np.linalg.norm(rest[n][1] - rest[n][0]) for n in run])
        length = sizes.sum()
        # Keep brows, short bangs, and small decorative tufts attached.
        eligibility = _ease((length - max(1.0, 0.65 * head_radius)) / max(4.0, 1.6 * head_radius))
        if not eligibility:
            continue
        count += 1
        widths = np.array(
            [
                (radii or {}).get(n, min(0.112 * length, max(2.0, 1.6 * head_radius, 0.44 * sizes[i])))
                for i, n in enumerate(run)
            ]
        )
        widths = np.clip(widths, 0.25, min(20.0, max(0.8, length * 0.27)))
        radial = root - anchor
        radial -= axis * np.sum(radial * axis, axis=1, keepdims=True)
        offset = root - center
        radial = _unit(radial, 0.0) + 0.34 * _unit(offset, 0.0)
        radial -= g * (radial @ g[:, None])
        original = positions[run[-1]][:, 1].copy()
        origin = root.copy()
        for j, n in enumerate(run):
            track = positions[n]
            tangent = track[:, 1] - track[:, 0]
            segment = np.maximum(_length(tangent), 1.0e-6)
            base = tangent / segment
            rest_direction = _unit(poses[n][:, 1] - poses[n][:, 0], base)
            across = 0.42 * base + 0.32 * rest_direction + 0.82 * radial
            across -= g * (across @ g[:, None])
            transverse = across @ sideways[:, None]
            sign = -1.0 if np.median(transverse[active]) < -0.05 else 1.0
            across += sideways * (sign * 0.65 * _ease((0.65 - np.abs(transverse)) / 0.52))
            across = _unit(_smooth(across, fps), sideways * sign)
            t = (sizes[:j].sum() + sizes[j] * 0.5) / length
            pinned = _ease((t - 0.02) / 0.62) if len(run) > 2 else 1.0
            # Preserve a curved, pinned root, then let successive joints hang.
            down = np.clip(0.96 - 1.26 * np.exp(-t / 0.29), -0.15, 0.95)
            bias = across * np.sqrt(1.0 - down * down) + g * down
            response = np.clip(follow * (0.84 + 0.16 * strength) * eligibility * pinned, 0.0, 1.0)
            v = _unit((1.0 - response) * base + response * bias, across)
            v = _unit(_smooth(v, fps), v)
            # Fade smoothing and contact corrections outside the transition.
            blend = _ease(follow / 0.14) * eligibility
            v = _unit(base + (v - base) * blend, base)
            radius = widths[j]
            if floor is not None:
                guard = (
                    floor
                    + 1.12 * max(widths[j : min(j + 2, len(run))])
                    + 0.6
                    + min(0.9, 0.08 * radius) * transition
                    + 0.22 * sizes[j + 1 :].sum()
                )
            for _ in range(2):
                v = _push(origin, v, segment, capsule_arrays, radius, blend)
                if floor is not None:
                    v = _floor_limit(v, origin, segment, g, guard, across)
            v = np.where(active, v, base)
            end = origin + v * segment
            track[:, 0] = np.where(active, origin, track[:, 0])
            track[:, 1] = np.where(active, end, track[:, 1])
            origin = end
        peak_drop = max(peak_drop, float(((origin - original) @ g).max()))
    if stats is not None:
        stats["hair_gravity"] = dict(
            chains=count, frames=int(active.sum()), peak_drop_cm=round(peak_drop, 3), floor=floor is not None
        )
