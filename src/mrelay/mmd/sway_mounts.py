# SPDX-License-Identifier: GPL-3.0-only
"""One rigid joint per detached ornament, with reversible skin memberships."""

import json

import numpy as np
from mathutils import Matrix, Vector

from . import sway_chains as sc


def _pose(points, stages, values):
    # Recover the common hinge of a sampled rigid arc. Interpolating quaternions
    # avoids the shrinking that a weighted blend of vertex positions would cause.
    center = points.mean(axis=0)
    base = points - center
    rotations = []
    lhs = []
    rhs = []
    for target in stages:
        u, _, vt = np.linalg.svd(base.T @ (target - target.mean(axis=0)))
        if np.linalg.det(vt.T @ u.T) < 0:
            vt[-1] *= -1.0
        rot = vt.T @ u.T
        rotations.append(rot)
        lhs.append(np.eye(3) - rot)
        rhs.append(target.mean(axis=0) - center)
    hinge = np.linalg.lstsq(np.vstack(lhs), np.concatenate(rhs), rcond=1.0e-4)[0]
    extent = float(np.max(np.linalg.norm(base, axis=1)))
    if np.linalg.norm(hinge) > 2.5 * extent:
        raise ValueError("硬饰件转轴超出范围")
    # All stage rotations are parallel about this joint, so the exponential map
    # gives a constant angular speed between consecutive material states.
    logs = np.array([Matrix(rot.tolist()).to_quaternion().to_exponential_map()[:] for rot in rotations])
    return center + hinge, extent, values.T @ logs


def _set(obj, rows, on):
    for name, idx, weight in rows:
        group = obj.vertex_groups[name]
        if on:
            group.remove([idx])
        else:
            group.add([idx], weight, "REPLACE")


def bind(root, obj, ids, points, targets, values, chains):
    """Attach each plate to the skirt spoke nearest its upper mounting point."""
    if not ids:
        return {}
    arm, items, names = sc._checked_state(root)
    state = json.loads(root[sc._TAG])
    row = next(k for k in state["meshes"] if k["name"] == obj.name)
    anchors = [arm.data.bones[n] for chain in chains["skirt"] for n in chain]
    candidates = [(b.name, np.array(b.head_local), np.array(b.tail_local)) for b in anchors]
    plans = []
    cache = []
    allowed = set(row["groups"]) | {"下半身", "左足", "右足"}
    assigned = {i for i, _ in row["old"].get("下半身", [])}
    for j, parts in enumerate(ids):
        name = f"MRK.P{j:03d}"
        if name in arm.data.bones or name in obj.vertex_groups:
            raise ValueError("已有同名硬饰件骨")
        pivot, size, angles = _pose(points[parts], targets[:, parts], values)
        parent = min(candidates, key=lambda item: np.linalg.norm(0.5 * (item[1] + item[2]) - pivot))[0]
        for i in parts:
            if i not in assigned:
                raise ValueError("硬饰件绑定不完整")
            for w in obj.data.vertices[i].groups:
                group = obj.vertex_groups[w.group]
                if group.name not in arm.data.bones:
                    continue
                if group.lock_weight or group.name not in allowed:
                    raise ValueError("硬饰件权重已锁定或手调")
                cache.append((group.name, int(i), float(w.weight)))
                if group.name in ("左足", "右足"):
                    row["old"].setdefault(group.name, []).append((int(i), float(w.weight)))
        plans.append((name, parent, pivot, size, angles, [int(i) for i in parts]))
    created = []
    groups = {}
    rotations = {}
    try:
        with sc._editing(arm) as eb:
            for name, parent, pivot, size, angles, parts in plans:
                b = eb.new(name)
                created.append(b.name)
                if b.name != name:
                    raise ValueError("硬饰件骨名称冲突")
                b.parent = eb[parent]
                b.head = Vector(pivot)
                b.tail = b.head + Vector((0, 0, 0.18 * size))
                b.use_deform = True
        for name, parent, pivot, size, angles, parts in plans:
            g = obj.vertex_groups.new(name=name)
            groups[name] = parts
            g.add(parts, 1.0, "REPLACE")
            basis = np.array(arm.data.bones[name].matrix_local.to_3x3())
            from mathutils import Quaternion

            rotations[name] = [tuple(Quaternion(Vector(v))) for v in angles @ basis]
        _set(obj, cache, True)
        row["groups"].extend(groups)
        row["plates"] = groups
        row["plate_skin"] = cache
        state["plate_bones"] = created
        state["plates_enabled"] = True
        state["bones"] = sc._rest_state(arm, names + created)
        row["weights"] = sc._weights_stamp(obj, [*row["groups"], *row["old"]])
        root[sc._TAG] = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
        obj.data.update()
    except Exception:
        _set(obj, cache, False)
        sc._remove(arm, [(obj, groups, {})], created)
        raise
    return rotations


def toggle(root, enabled):
    if sc._TAG not in root:
        return
    state = json.loads(root[sc._TAG])
    if not state.get("plate_bones") or state.get("plates_enabled") == enabled:
        return
    _, items, _ = sc._checked_state(root)
    changed = []

    def swap(row, obj, on):
        _set(obj, row["plate_skin"], on)
        for name, parts in row["plates"].items():
            g = obj.vertex_groups[name]
            if on:
                g.add(parts, 1.0, "REPLACE")
            else:
                g.remove(parts)

    try:
        for row, (obj, _, _) in zip(state["meshes"], items):
            if "plates" not in row:
                continue
            valid = set(row["groups"]) | set(row["old"])
            ids = {i for i, _ in row["old"]["下半身"]}
            if (
                set(row["plates"]) != set(state["plate_bones"])
                or any(i not in ids for parts in row["plates"].values() for i in parts)
                or any(n not in valid or i not in ids or not 0 <= w <= 1 for n, i, w in row["plate_skin"])
            ):
                raise ValueError("硬饰件绑定记录已改变")
            changed.append((row, obj))
            swap(row, obj, enabled)
            row["weights"] = sc._weights_stamp(obj, [*row["groups"], *row["old"]])
            obj.data.update()
        state["plates_enabled"] = bool(enabled)
        root[sc._TAG] = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        for row, obj in changed:
            swap(row, obj, not enabled)
        raise
