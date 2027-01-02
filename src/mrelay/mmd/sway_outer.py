# SPDX-License-Identifier: GPL-3.0-only
"""Identify flared, pelvis-bound continuation panels missed by the skirt chain weights."""

import numpy as np

from .mesh_health import _components, _read
from .rig import map_body


def _ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _pelvis(obj, indices):
    """Keep only lower torso support, allowing a small blend into neighbouring thighs."""
    arm = next((m.object for m in obj.modifiers if m.type == "ARMATURE" and m.object), None)
    if not arm:
        return None
    mapped = map_body(arm)
    if "spine" not in mapped:
        return None
    roles = {b.name: k for k, b in mapped.items()}
    deform = {b.name for b in arm.data.bones if b.use_deform}
    groups = {g.index: roles.get(g.name, "other") for g in obj.vertex_groups if g.name in deform}
    mask = np.zeros(len(obj.data.vertices), bool)
    for i in indices:
        lower = belly = leg = other = 0.0
        for entry in obj.data.vertices[int(i)].groups:
            role = groups.get(entry.group)
            if not role:
                continue
            if role == "spine":
                lower += entry.weight
            elif role == "spine.001":
                belly += entry.weight
            elif role in ("thigh.L", "thigh.R"):
                leg += entry.weight
            else:
                other += entry.weight
        total = lower + belly + leg + other
        mask[i] = total > 0.40 and lower >= 0.67 * total and leg <= 0.20 * total and other <= 0.02 * total
    return mask


def select(obj, rest, roots, tips, weights):
    """Return per-vertex mobility for previously unweighted outer panels only.

    All input coordinates are in armature rest space. A broad, open hem must
    flare away from a narrower row on the same surface near the waist.
    """
    rest = np.asarray(rest, float)
    roots = np.asarray(roots, float)
    tips = np.asarray(tips, float)
    weights = np.asarray(weights)
    n = len(rest)
    result = np.zeros(n, float)
    if (
        n != len(obj.data.vertices)
        or weights.shape != (n,)
        or len(roots) < 4
        or roots.shape != tips.shape
        or roots.ndim != 2
        or roots.shape[1] != 3
    ):
        return result
    axis = (roots - tips).mean(axis=0)
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length < 1.0e-6:
        return result
    up = axis / length
    span = float(np.median((roots - tips) @ up))
    center = roots.mean(axis=0)
    ring = roots - center
    ring -= np.outer(ring @ up, up)
    radii = np.linalg.norm(ring, axis=1)
    scale = float(np.median(radii))
    if span < 1.0e-6 or scale < 1.0e-6 or min(radii) < 0.2 * scale:
        return result
    local = rest - center
    h = local @ up
    planar = local - np.outer(h, up)
    radius = np.linalg.norm(planar, axis=1)
    band = (
        (weights <= 1.0e-6)
        & (h >= -0.72 * span)
        & (h < 0.46 * span)
        & (radius > 0.50 * scale)
        & (radius < 1.85 * scale)
    )
    if np.count_nonzero(band) < 12:
        return result
    near = _pelvis(obj, np.flatnonzero(band))
    if near is None:
        return result
    band &= near
    if np.count_nonzero(band) < 12:
        return result
    # Smooth interpolation around the fitted hoop accounts for elliptical skirts.
    ids = np.flatnonzero(band)
    radial = planar[ids] / radius[ids, None]
    kernel = np.exp(6.0 * (radial @ (ring / radii[:, None]).T - 1.0))
    width = np.full(n, scale)
    width[ids] = (kernel @ radii) / kernel.sum(axis=1)
    ratio = radius / width
    eligible = band & (ratio > 0.62) & (ratio < 1.62)
    hem = eligible & (h < 0.08 * span) & (ratio > 0.83)
    if np.count_nonzero(hem) < 6:
        return result
    mesh = obj.data
    mesh.calc_loop_triangles()
    tri = _read(mesh.loop_triangles, "vertices", 3)
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [0, 2]], tri[:, [1, 2]]]), axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    border = np.zeros(n, bool)
    border[edges[count == 1].ravel()] = True
    cc = _components(n, edges)
    # Skip full components carrying a chain to avoid adding the same displacement twice.
    existing = np.bincount(cc[weights > 1.0e-6], minlength=n)
    rim = hem & border & (h < 0.0)
    upper = band & (h > 0.25 * span)
    for k in np.unique(cc[rim]):
        if existing[k]:
            continue
        component = cc == k
        edge = component & rim
        collar = component & upper
        if edge.sum() < 5 or collar.sum() < 3:
            continue
        directions = planar[edge] / radius[edge, None]
        if np.linalg.norm(directions.mean(axis=0)) > 0.975:
            continue
        small = np.median(radius[collar])
        large = np.median(radius[edge])
        if large < max(1.18 * small, small + 0.10 * scale):
            continue
        sel = component & eligible
        # Anchor at the upper pelvis and blend through the shoulder of the flare.
        result[sel] = _ease((0.46 - h[sel] / span) / 0.60) * _ease((ratio[sel] - 0.62) / 0.34)
    return result
