# SPDX-License-Identifier: GPL-3.0-only
"""Construct progressive drape targets around the fitted skirt support ring."""

import numpy as np

from .sway_gravity_skirt import _response, _unit


def _ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _parts(obj, rest, weights):
    """Detect separate perforated hard plates by topology and principal axes."""
    from .mesh_health import _components

    mesh = obj.data
    edges = np.empty((len(mesh.edges), 2), dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges.ravel())
    mesh.calc_loop_triangles()
    tri = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri.ravel())
    return _classify(rest, weights, edges, tri, _components(len(rest), edges))


def _classify(rest, weights, edges, tri, cc):
    rigid = []
    loose = np.zeros(len(rest), bool)
    n = np.bincount(cc, minlength=len(rest))
    ne = np.bincount(cc[edges[:, 0]], minlength=len(rest))
    nf = np.bincount(cc[tri[:, 0]], minlength=len(rest))
    used = np.bincount(cc[weights > 1.0e-6], minlength=len(rest))
    loose[:] = used[cc] == n[cc]
    candidates = np.flatnonzero((used == n) & (n > 16) & (n - ne + nf <= 0) & (nf * 3 == 2 * ne))
    for i in candidates:
        ids = np.flatnonzero(cc == i)
        plate = rest[ids]
        _, basis = np.linalg.eigh(np.cov(plate.T))
        size = np.ptp(plate @ basis, axis=0)
        if size[0] > 0.28 * size[1] or size[1] < 0.6 * size[2]:
            continue
        faces = tri[cc[tri[:, 0]] == i]
        pairs = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [0, 2]], faces[:, [1, 2]]]), axis=1)
        if np.all(np.unique(pairs, axis=0, return_counts=True)[1] == 2):
            rigid.append(ids)
    return rigid, loose


def _plate(points, center, up, phase, *, hem_angle=None):
    """Rotate a solid ornament around its upper attachment, never shear it."""
    c = points.mean(axis=0)
    normal = np.linalg.eigh(np.cov(points.T))[1][:, 0]
    radial = _unit(normal - up * (normal @ up))
    if radial @ (c - center) < 0.0:
        radial = -radial
    if np.linalg.norm(radial) < 0.9:
        radial = _unit(c - center - up * ((c - center) @ up))
    axis = _unit(np.cross(radial, up))
    if np.linalg.norm(axis) < 0.9:
        return points.copy()
    reach = _unit(up - normal * (normal @ up))
    pivot = c + reach * np.percentile((points - c) @ reach, 98.0)
    # The lower rim follows the pleat. Stop just short of horizontal in
    # the support frame so a rigid disk cannot turn through the cloth.
    travel = np.deg2rad(13.0)
    if hem_angle is not None:
        limit = np.arcsin(np.clip(reach @ up, 0.0, 1.0))
        travel = min(np.deg2rad(hem_angle + 8.0), max(0.0, limit - np.deg2rad(6.0)))
    angle = travel * phase
    v = points - pivot
    return (
        pivot
        + v * np.cos(angle)
        + np.cross(axis, v) * np.sin(angle)
        + np.outer(v @ axis, axis) * (1.0 - np.cos(angle))
    )


def _targets(rest, roots, tips, weights, stages=6, *, rigid=(), loose=None):
    """Targets in armature space. Free layers turn around the support, not the pelvis."""
    center = roots.mean(axis=0)
    up = _unit((roots - tips).mean(axis=0))
    span = float(np.median((roots - tips) @ up))
    if span < 1.0e-6:
        return
    lock = weights < 1.0e-6
    active = np.flatnonzero(~lock)
    if len(active) < 80:
        return
    p = rest[active] - center
    depth = -p @ up
    planar = p + depth[:, None] * up
    radial = _unit(planar)
    radius = np.linalg.norm(planar, axis=1)
    ring = roots - center
    ring -= np.outer(ring @ up, up)
    # A periodic kernel interpolates the support radius between spokes.
    # Equal positions at material splits get exactly the same target.
    kernel = np.exp((radial @ _unit(ring).T - 1.0) * 6.0)
    ref = (kernel @ np.linalg.norm(ring, axis=1)) / np.maximum(kernel.sum(axis=1), 1.0e-9)
    # Approximate the flexible cover with meridians rotating around a virtual
    # hoop. Keep the structural layer mostly stationary at the waist.
    outward = radius - 0.94 * ref
    height = depth
    release = _ease(depth / (0.16 * span))
    # Lining and trim share the same turning axis. Only a small extra swing
    # is allowed on floating panels so they stay close to the support.
    if loose is not None:
        release[loose[active]] *= 1.08
    lead = _ease((radial @ _unit(ring[0]) - 0.54) / 0.43) * _ease(depth / (0.24 * span))
    result = []
    for phase in np.arange(1, stages + 1) / stages:
        angle = phase * release * np.deg2rad(46.0)
        sin = np.sin(angle)
        cos = np.cos(angle)
        flare = outward * (cos - 1.0) + height * sin
        gather = height * (1.0 - cos) + outward * sin
        turn = phase * stages
        clear = turn * turn * np.exp(2.0 - 2.0 * turn) * lead * span
        flare += 0.054 * clear
        gather += 0.042 * clear
        gather += 0.15 * phase**3 * span * _ease((depth + 0.70 * outward) / (0.72 * span))
        target = rest.copy()
        target[active] += flare[:, None] * radial + gather[:, None] * up
        for ids in rigid:
            target[ids] = _plate(rest[ids], center, up, phase)
        result.append(target)
    return np.asarray(result)


def _cover(obj, rest, roots, tips, weights, rigid, stats):
    """Carry the flared end of a continuous bodice with the lining and trim."""
    from . import sway_outer
    from .mesh_health import _components, _read

    outer = sway_outer.select(obj, rest, roots, tips, weights)
    if not np.any(outer):
        return None
    center = roots.mean(axis=0)
    up = _unit((roots - tips).mean(axis=0))
    span = float(np.median((roots - tips) @ up))
    # The skirt chains start near the ornament band. Locate the waist above it.
    local = rest - center
    depth = 0.45 * span - local @ up
    plane = local - np.outer(local @ up, up)
    radius = np.linalg.norm(plane, axis=1)
    ring = roots - center
    ring -= np.outer(ring @ up, up)
    cc = _components(len(rest), _read(obj.data.edges, "vertices", 2))
    trim = weights > 1.0e-6
    for piece in rigid:
        trim[piece] = False
    panels = np.isin(cc, np.unique(cc[trim]))
    # Ramp continuously across pleat seams and over the inner belt. A hard
    # radial cutoff here can double the length of an otherwise short edge.
    relevant = np.flatnonzero(panels | (outer > 0.0))
    radial = _unit(plane[relevant])
    kernel = np.exp((radial @ _unit(ring).T - 1.0) * 6.0)
    ref = (kernel @ np.linalg.norm(ring, axis=1)) / np.maximum(kernel.sum(axis=1), 1.0e-9)
    is_cover = outer[relevant] > 0.0
    d = depth[relevant] - 0.45 * span
    reach = np.where(is_cover, d + 0.25 * span, depth[relevant])
    out = radius[relevant] - np.where(is_cover, 0.91, 0.74) * ref
    hem_angle = 44.0
    guide = np.where(is_cover, 86.0, hem_angle)
    fade = _ease((radius[relevant] / np.maximum(ref, 1.0e-9) - 0.60) / 0.24)
    unlock = np.where(is_cover, _ease(reach / (0.24 * span)), fade * _ease((d / span + 0.40) / 0.40))
    mobile = np.zeros(len(rest))
    mobile[relevant] = unlock
    result = []
    for phase in np.arange(1, 9) / 8.0:
        angle = np.deg2rad(guide * phase * unlock)
        flare = out * (np.cos(angle) - 1.0) + reach * np.sin(angle)
        lift = reach * (1.0 - np.cos(angle)) + out * np.sin(angle)
        target = rest.copy()
        target[relevant] += radial * flare[:, None] + lift[:, None] * up
        for ids in rigid:
            target[ids] = _plate(rest[ids], center, up, phase, hem_angle=hem_angle)
        result.append(target)
    stats["_outer_mobility"] = mobile
    stats["outer_vertices"] = int(np.count_nonzero(is_cover & (unlock > 1.0e-6)))
    stats["outer_sections"] = len(np.unique(cc[outer > 0.0]))
    return np.asarray(result)


def plans(root, frames, gravity, poses, chains, stats):
    """Return shape offsets and piecewise-linear playback curves for an auto-rig."""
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
    if len(values) != len(frames):
        return
    model = Model(root)
    arm = model.armature()
    meshes = list(model.meshes())
    if not arm or len(meshes) != 1:
        return
    obj = meshes[0]
    keys = obj.data.shape_keys
    if obj.data.users != 1 or (keys and not keys.use_relative):
        return
    groups = {n for line in rows for n in line}
    indices = {g.index for g in obj.vertex_groups if g.name in groups}
    if len(indices) != len(groups):
        return
    roots = np.array([arm.data.bones[line[0]].head_local for line in rows])
    tips = np.array([arm.data.bones[line[-1]].tail_local for line in rows])
    m = np.array(arm.matrix_world.inverted_safe() @ obj.matrix_world)
    linear = m[:3, :3]
    if abs(np.linalg.det(linear)) < 1.0e-12:
        return
    vertices = keys.reference_key.data if keys else obj.data.vertices
    co = np.empty((len(vertices), 3), dtype="f")
    vertices.foreach_get("co", co.ravel())
    rest = co @ linear.T + m[:3, 3]
    weights = np.array([sum(w.weight for w in v.groups if w.group in indices) for v in obj.data.vertices])
    rigid, loose = _parts(obj, rest, weights)
    if not rigid and not np.any(values):
        return
    targets = _cover(obj, rest, roots, tips, weights, rigid, stats) if np.any(values) else None
    if targets is None:
        targets = _targets(rest, roots, tips, weights, rigid=rigid, loose=loose)
    if targets is None:
        return
    inverse = np.linalg.inv(linear).T
    count = len(targets)
    # The hoop bears the inner layer. Leave room inside the hinge for its lining.
    if rigid and not stats.get("outer_sections"):
        values = values * 0.75
    plans = []
    for i, points in enumerate(targets, 1):
        factors = np.clip(1.0 - abs(count * values - i), 0.0, 1.0)
        delta = (points - rest) @ inverse
        if not np.isfinite(delta).all():
            return
        if np.any(factors):
            plans.append((delta, factors))
    if not plans and rigid:
        # Upright clips still need rigid mounts, without any fold key.
        plans = [((targets[-1] - rest) @ inverse, np.zeros_like(values))]
    if stats is not None:
        stats["_skirt_rigid"] = [ids.tolist() for ids in rigid]
        stats["skirt_fold_stages"] = len(plans)
        stats["skirt_corrected_vertices"] = int(np.count_nonzero(np.any(targets[-1] != rest, axis=1)))
    return (obj, plans) if plans else None
