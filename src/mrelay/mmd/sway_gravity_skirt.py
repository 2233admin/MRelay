# SPDX-License-Identifier: GPL-3.0-only
"""Inversion response for existing skirt chains and generated ring rigs."""

import numpy as np


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-9)


def _response(rows, poses, gravity, fps):
    """Estimate the hem axis from the animated, unsimulated chains."""
    axes = np.stack([_unit(poses[line[-1]][:, 1] - poses[line[0]][:, 0]) for line in rows])
    mean = axes.mean(axis=0)
    axis = _unit(mean)
    # Do not treat a turn, high kick, or horizontal fan of decorative bones as inversion.
    u = np.clip((-axis @ _unit(np.asarray(gravity, dtype=float)) - 0.16) / 0.76, 0.0, 1.0)
    u[np.linalg.norm(mean, axis=1) < 0.44] = 0.0
    signal = u * u * (3.0 - 2.0 * u)
    # Two short low-pass stages, independent of sampling rate. Starting upside down
    # should give a settled pose, not a large impulse.
    alpha = 1.0 - np.exp(-1.0 / (0.055 * fps))
    y = value = signal[0]
    for i, x in enumerate(signal):
        y += alpha * (x - y)
        value += alpha * (y - value)
        signal[i] = value if value > 0.0005 else 0.0
    return axis, signal


def _contacts(points, capsules, frames, down, floor):
    """Smallest clearance at chain joints and midpoints, in solver centimetres."""
    margin = np.full(points.shape[:2], np.inf)
    if floor is not None:
        margin = np.minimum(margin, (-points @ down) - floor)
    for _, ab, radius in capsules:
        a = ab[frames, :1]
        v = ab[frames, 1:] - a
        off = points - a
        t = np.clip(np.sum(v * off, axis=2) / np.maximum(np.sum(v * v, axis=2), 1.0e-9), 0.0, 1.0)
        distance = np.linalg.norm(off - v * t[:, :, None], axis=2)
        margin = np.minimum(margin, distance - radius)
    return margin


def _bend(rows, rest):
    """Narrow tubes and sparse single-link panels cannot flare like a pleated skirt."""
    anchors = np.stack([rest[c[0]][0] for c in rows])
    hems = np.stack([rest[c[-1]][1] for c in rows])
    spans = hems - anchors
    vertical = _unit(spans.mean(axis=0))
    radius = hems - hems.mean(axis=0)
    radius -= np.outer(radius @ vertical, vertical)
    aspect = np.median(np.linalg.norm(radius, axis=1) / np.maximum(1.0e-6, np.linalg.norm(spans, axis=1)))
    parallel = np.clip(np.mean(_unit(spans) @ vertical), 0.0, 1.0)
    opening = np.clip(10.0 * aspect + 80.0 * (1.0 - parallel), 6.0, 32.0)
    flex = np.clip(np.median([len(row) for row in rows]) / 3.0, 0.35, 1.0)
    return float(opening * flex)


def apply(chains, rest, poses, colliders, fps, positions, gravity, stats, *, strength=1.0, floor=None):
    """Bend from waistband to hem without changing a segment length or driving the waist."""
    rows = [r for r in chains.get("skirt", ()) if r]
    if not rows or not strength or gravity is None:
        return
    down = _unit(np.asarray(gravity, dtype=float))
    axis, values = _response(rows, poses, down, fps)
    frames = np.flatnonzero(values)
    if not len(frames):
        return
    axis = axis[frames]
    roots = np.stack([poses[line[0]][frames, 0] for line in rows], axis=1)
    center = roots.mean(axis=1)
    # Generated skirts have a mesh-space corrective for the broad fold.
    # Native chains receive a larger swing, shared around the hem.
    generated = all(line[0].startswith("MRK.S") for line in rows)
    bend = 12.0 if generated else _bend(rows, rest)
    factor = np.minimum(1.0, values[frames] * min(1.2, strength))
    runs = []
    before = []
    for idx, line in enumerate(rows):
        d = roots[:, idx] - center
        if len(rows) < 3:
            d = poses[line[-1]][frames, 1] - roots[:, idx]
        radial = _unit(d - axis * np.sum(d * axis, axis=1, keepdims=True))
        segs = []
        for j, name in enumerate(line):
            old = positions[name][frames]
            segment = old[:, 1] - old[:, 0]
            length = np.linalg.norm(segment, axis=1, keepdims=True)
            initial = _unit(poses[name][frames, 1] - poses[name][frames, 0])
            u = (j + 1) / len(line)
            # Limit widening close to the attachment. Swing neighbouring panels by
            # the same angle profile to keep horizontal rings from opening up.
            angle = np.deg2rad(bend * (0.25 + 0.75 * u * u))
            goal = initial * np.cos(angle) + radial * np.sin(angle)
            goal = _unit(goal + 0.08 * u * (down - axis * (axis @ down)[:, None]))
            segs.append((name, _unit(segment), goal, length))
            before.extend((old[:, 1], old.mean(axis=1)))
        runs.append(segs)
    reference = _contacts(np.stack(before, axis=1), colliders, frames, down, floor)
    limited = np.zeros(len(frames), dtype=bool)
    for attempt in range(4):
        samples = []
        updated = {}
        for i, segs in enumerate(runs):
            p = roots[:, i]
            for name, old, goal, length in segs:
                v = _unit(old + (goal - old) * factor[:, None])
                q = p + length * v
                samples.extend((q, (p + q) * 0.5))
                updated[name] = (p, q)
                p = q
        margin = _contacts(np.stack(samples, axis=1), colliders, frames, down, floor)
        unsafe = (margin < np.minimum(0.75, reference) - 1.0e-5).any(axis=1)
        limited |= unsafe
        if not np.any(unsafe):
            break
        factor[unsafe] *= 0.55
    for name, (p, q) in updated.items():
        ok = frames[~unsafe]
        positions[name][ok, 0] = p[~unsafe]
        positions[name][ok, 1] = q[~unsafe]
    if stats is not None:
        stats["skirt_gravity_frames"] = int((~unsafe).sum())
        stats["skirt_gravity_limited"] = int(limited.sum())


def corrective(root, frames, gravity, poses, chains, stats):
    """Return one reversible local-space fold for an automatically weighted skirt."""
    rows = chains.get("skirt", ())
    if not root.get("mr_autobind") or gravity is None or len(rows) < 4:
        return
    if not all(line and line[0].startswith("MRK.S") for line in rows):
        return
    import bpy

    from .backend import Model

    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    _, values = _response(rows, poses, gravity, fps)
    if len(values) != len(frames) or not np.any(values):
        return
    model = Model(root)
    arm = model.armature()
    meshes = list(model.meshes())
    if len(meshes) != 1:
        return
    obj = meshes[0]
    keys = obj.data.shape_keys
    if obj.data.users != 1 or (keys and not keys.use_relative):
        return
    names = {n for line in rows for n in line}
    groups = {g.index for g in obj.vertex_groups if g.name in names}
    if len(groups) != len(names):
        return
    roots = np.array([arm.data.bones[line[0]].head_local for line in rows])
    tips = np.array([arm.data.bones[line[-1]].tail_local for line in rows])
    up = _unit((roots - tips).mean(axis=0))
    center = roots.mean(axis=0)
    matrix = np.array(arm.matrix_world.inverted_safe() @ obj.matrix_world)
    linear = matrix[:3, :3]
    if abs(np.linalg.det(linear)) < 1.0e-12:
        return
    vertices = keys.reference_key.data if keys else obj.data.vertices
    co = np.empty((len(vertices), 3), dtype="f")
    vertices.foreach_get("co", co.ravel())
    local = co @ linear.T + matrix[:3, 3] - center
    depth = np.maximum(0.0, -local @ up)
    radial = _unit(local - (local @ up)[:, None] * up)
    weighted = np.array([sum(w.weight for w in v.groups if w.group in groups) for v in obj.data.vertices])
    # Gather the central band, then transport the decorative hem as one piece.
    # The displacement levels off before the tips, preserving layered trim.
    span = 0.84 * float(np.median((roots - tips) @ up))
    if span <= 1.0e-6:
        return
    depth *= np.clip(weighted / 0.12, 0.0, 1.0)
    t = np.minimum(depth / span, 1.0)
    first = _unit(roots[0] - center)
    theta = np.arctan2(radial @ np.cross(up, first), radial @ first)
    # Keep more coverage along the centre line and a soft shoulder at each side.
    gather = span * (0.41 * t + 0.09 * t * t - 0.084 * t**6 - 0.057 * t * t * np.cos(4.0 * theta))
    flare = 0.075 * depth + 0.018 * span * np.sin(np.pi * t)
    delta = gather[:, None] * up + flare[:, None] * radial
    delta = delta @ np.linalg.inv(linear).T
    if not np.isfinite(delta).all() or not np.any(delta):
        return
    if stats is not None:
        stats["skirt_corrected_vertices"] = int(np.count_nonzero(depth))
    return obj, delta, values
