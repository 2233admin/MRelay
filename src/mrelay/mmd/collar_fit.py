# SPDX-License-Identifier: GPL-3.0-only
"""Fit detached throat and collar islands on the generated upright skin only."""

import numpy as np
from mathutils.kdtree import KDTree

from . import skinning as sk
from .mesh_health import _components
from .rigid_parts import _stamp, _targets


def _fit(obj, xyz, parts, names, height):
    groups = [obj.vertex_groups.get(name) for name in names]
    if (
        obj.library
        or obj.data.library
        or obj.data.users != 1
        or obj.mode != "OBJECT"
        or any(not g or g.lock_weight for g in groups)
    ):
        return
    band = np.flatnonzero(
        (np.abs(xyz[:, 0]) < 0.085)
        & (np.abs(xyz[:, 1]) < 0.1)
        & (xyz[:, 2] > -0.056)
        & (xyz[:, 2] < height + 0.025)
    )
    if not 32 <= len(band) <= 30000:
        return
    # Only accept untouched, single-head assignments. Other rig influences,
    # user masks and partly weighted transition regions are never replaced.
    rigid = np.zeros(len(xyz), bool)
    torso, skull = KDTree(len(band)), KDTree(len(band))
    anchors = 0
    chest, neck, head = [g.index for g in groups]
    for i in band.tolist():
        w = {g.group: g.weight for g in obj.data.vertices[i].groups}
        if w == {head: 1.0}:
            rigid[i] = True
            skull.insert(xyz[i], i)
        elif w.get(chest, 0) > 0.18 and w.get(neck, 0) > 0.08 and w[chest] + w[neck] > 0.92:
            torso.insert(xyz[i], i)
            anchors += 1
    if anchors < 8 or not rigid.any():
        return
    torso.balance()
    skull.balance()
    counts = np.bincount(parts)
    candidates = np.unique(parts[rigid])
    candidates = candidates[(counts[candidates] >= 12) & (counts[candidates] <= 3000)]
    if len(candidates) > 128:
        return
    keys = obj.data.shape_keys
    for part in candidates:
        ids = band[parts[band] == part]
        if len(ids) != counts[part] or not rigid[ids].all():
            continue
        p = xyz[ids]
        lo, hi = p.min(axis=0), p.max(axis=0)
        if not (
            -0.037 < lo[2] < -0.002
            and -0.012 < hi[2] < height - 0.002
            and hi[2] - lo[2] > 0.011
            and lo[0] < -0.003
            and hi[0] > 0.003
            and abs(hi[0] + lo[0]) < 0.025
            and np.max(np.abs(p[:, 0])) < 0.065
        ):
            continue
        # Require multiple nearby points on an actual chest/neck transition.
        near = {j for q in p if q[2] < 0.009 for _, j, d in [torso.find(q)] if d < 0.0075}
        if len(near) < 3:
            continue
        # The jaw seam may slope substantially. Pin the actual upper welds
        # to the unchanged head even if they fall below the blend's top.
        pinned = np.array([any(parts[j] != part for _, j, _ in skull.find_range(q, 0.0003)) for q in p])
        if np.any(pinned & (p[:, 2] < 0)):
            continue
        z = p[:, 2]
        a = sk._ease(z, 0.052)
        b = sk._ease(z - height, 0.044)
        # Follow the same chest/neck field as _fit_islands at the base,
        # then reach rigid head motion at the lower half of the skull joint.
        blend = np.clip((z - 0.002) / np.clip(0.46 * height, 0.018, 0.024), 0.0, 1.0)
        w = np.column_stack(
            ((1.0 - a) * (1.0 - blend), a * (1.0 - b) * (1.0 - blend), a * b * (1.0 - blend) + blend)
        )
        change = (~pinned) & (w[:, 2] < 0.9999)
        ii = ids[change].tolist()
        if not ii or (
            keys
            and any(
                (k.data[i].co - keys.reference_key.data[i].co).length > 1e-7
                for k in keys.key_blocks[1:]
                for i in ii
            )
        ):
            continue
        yield obj, groups, ii, w[change], int(pinned.sum())


def apply(root, *, before=None, accept=None):
    """No pose changes or mesh edits. Optional review callbacks match rigid_parts."""
    report = dict(summary="未发现可安全调整的独立领口", corrected=0, vertices=0, pinned=0, details=[])
    arm, meshes = _targets(root)
    if not arm or not 0 < sum(len(m.data.vertices) for m in meshes) <= 350000:
        return report
    bones = [b for b in arm.data.bones if b.use_deform]
    if not 12 <= len(bones) <= 64:
        return report
    heads, _, origin, scale, side, roles = sk._frame(bones)
    if not all(k in roles for k in ("上半身2", "首", "頭", "thigh.L", "thigh.R")) or abs(side[0]) < 0.94:
        return report
    chest, neck, head = [roles[k] for k in ("上半身2", "首", "頭")]
    height = float(heads[head, 2] - heads[neck, 2])
    if not 0.025 < height < 0.085 or heads[neck, 2] - heads[chest, 2] < 0.075:
        return report
    names = [bones[j].name for j in (chest, neck, head)]
    co, edges, slices = sk._geometry(arm, meshes)
    xyz = (co - origin) / scale - heads[neck]
    if not np.isfinite(xyz).all():
        return report
    parts = _components(len(co), edges)
    plans = [
        plan
        for obj, start, end in slices
        if end > start
        for plan in _fit(obj, xyz[start:end], parts[start:end] - start, names, height)
    ]
    if not plans:
        return report
    if before:
        before()
    done = []
    stamps = {}
    ok = False
    try:
        for obj, groups, ii, w, pinned in plans:
            done.append((obj, groups, ii))
            groups[2].remove(ii)
            for i, row in zip(ii, w):
                for g, value in zip(groups, row):
                    if value > 0:
                        g.add([i], float(value), "REPLACE")
            obj.data.update()
            if obj not in stamps:
                stamps[obj] = _stamp(obj)
            report["details"].append(
                dict(mesh=obj.name, vertices=ii, stamp=stamps[obj], state="corrected", pinned=pinned)
            )
        ok = accept is None or bool(accept())
    finally:
        if not ok:
            for obj, groups, ii in reversed(done):
                for g in groups[:2]:
                    g.remove(ii)
                groups[2].add(ii, 1.0, "REPLACE")
                obj.data.update()
    if not ok:
        report.update(summary="领口试姿复核未通过，已恢复原权重", details=[])
        return report
    count = sum(len(ii) for _, _, ii in done)
    report.update(
        corrected=len(done),
        vertices=count,
        pinned=sum(p[-1] for p in plans),
        summary=f"颈部与领口跟随修正 {len(done)} 处，共 {count} 点",
    )
    return report
