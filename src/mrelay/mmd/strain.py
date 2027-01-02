# SPDX-License-Identifier: GPL-3.0-only
"""Read-only limb stress check on the isolated import worker. No CUDA dependency."""

import math

import numpy as np

_EXPECTED = tuple(role + "." + side for side in "LR" for role in ("upper_arm", "forearm", "thigh", "shin"))


def _unavailable(reason):
    from .pose_quality import combo_skipped, skipped

    return dict(
        poses=0,
        backend="",
        edges=0,
        bad_edges=0,
        worst={},
        by_pose={},
        skipped={key: reason for key in _EXPECTED},
        reason=reason,
        quality=skipped(reason),
        combo=combo_skipped(reason),
    )


def _weights(obj, bones, index, tests):
    """Normalized subtree weights, using only Blender deform groups in the denominator."""
    groups = {
        index[g.name]: g.index
        for g in obj.vertex_groups
        if g.name in index and bones[index[g.name]].use_deform
    }
    # Keep non-deforming parents in the hierarchy used by _poses. Only their
    # deforming descendants can influence a vertex in the armature modifier.
    targets = {g: [] for g in groups.values()}
    buckets = [([], []) for _ in tests]
    for bucket, (*_, ids) in zip(buckets, tests):
        for k in set(ids):
            if k in groups:
                targets[groups[k]].append(bucket)
    w = np.zeros((len(obj.data.vertices), len(tests)), dtype=np.float32)
    sums = np.zeros(len(w), dtype=np.float32)

    def flush():
        # np.add.at preserves the original float32 addition order, including
        # repeated influences on one joint. Bound temporary storage per batch.
        for j, (rows, values) in enumerate(buckets):
            if rows:
                np.add.at(w[:, j], np.asarray(rows, dtype=np.intp), np.asarray(values, dtype=np.float32))
                rows.clear()
                values.clear()

    lookup = targets.get
    for i, v in enumerate(obj.data.vertices):
        total = 0.0
        for g in v.groups:
            affected = lookup(g.group)
            if affected is None:
                continue
            value = g.weight
            if not 0.0 < value <= 1.0:
                continue
            total += value
            for rows, values in affected:
                rows.append(i)
                values.append(value)
        sums[i] = total
        if i % 16384 == 16383:
            flush()
    flush()
    np.divide(w, sums[:, None], out=w, where=sums[:, None] > 0.0)
    return w, sums > 0.0


def _include_mmd_followers(arm, bones, index, roles, tests, height):
    """MMD D bones often carry all leg weights on a separate, driven branch."""
    if not arm.pose:
        return
    sources = {bones[roles[key]].name: ids for key, *_, ids in tests}
    for pb in arm.pose.bones:
        con = pb.constraints.get("mmd_additional_rotation")
        info = getattr(pb, "mmd_bone", None)
        if (
            not con
            or con.mute
            or con.influence < 0.99999
            or getattr(con, "target", None) != arm
            or not info
            or not info.has_additional_rotation
            or abs(info.additional_transform_influence - 1.0) > 0.00001
        ):
            continue
        source = info.additional_transform_bone
        if source not in sources:
            continue
        # Partial twists, inverse rotations and distant copies do not rotate
        # as one rigid subtree around the source pivot. Never infer from a suffix.
        if (pb.bone.head_local - bones[index[source]].head_local).length > height * 0.002:
            continue
        branch = {index[b.name] for b in pb.bone.children_recursive}
        branch.add(index[pb.name])
        ids = sources[source]
        ids[:] = sorted(set(ids) | branch)


def evaluate(arm, meshes, accelerate=False, *, probe=None, recognition=None):
    from . import pose_quality, rig, skinning
    from .recognition import _mesh_data

    meshes = list(meshes)
    bones = list(arm.data.bones)
    index = {bone.name: k for k, bone in enumerate(bones)}
    roles = {key: index[b.name] for key, b in rig.map_body(arm).items()}
    if len(roles) < 8:
        from .arp import inspect_rig

        arp = inspect_rig(arm)
        if arp["is_arp"]:
            roles = {k: index[v] for k, v in arp["roles"].items() if v in index}
    head = np.array([b.head_local[:] for b in bones], dtype="f")
    tail = np.array([b.tail_local[:] for b in bones], dtype="f")
    for role in ("thigh", "upper_arm", "shin", "forearm"):
        if role + ".L" in roles and role + ".R" in roles:
            side = skinning._unit(head[roles[role + ".L"]] - head[roles[role + ".R"]])
            if np.linalg.norm(side) > 0.9:
                break
    else:
        return _unavailable("无法定位左右关节")
    tests = skinning._poses(bones, head, tail, roles, side)
    if not tests:
        return _unavailable("未定位关节")
    if sum(len(o.data.edges) for o in meshes) > 1200000:
        return _unavailable("大网格需分批复核")
    # A shared length floor keeps tiny accessories comparable with the body.
    ids = list(roles.values())
    height = max(1e-6, float(np.ptp(np.vstack([head[ids], tail[ids]]), axis=0).max()))
    _include_mmd_followers(arm, bones, index, roles, tests, height)
    extended = tests
    surface = None
    quality = pose_quality.skipped("网格过大，补充试姿需分批复核")
    if sum(len(o.data.vertices) + len(o.data.loop_triangles) for o in meshes) <= 360000:
        extended = tests + pose_quality.additions(bones, index, roles, head, side)
        anchors = {k: head[i] / height for k, i in roles.items()}
        surface = pose_quality.Probe(extended, anchors, side, height, recognition)
    total = bad = excluded = 0
    worst = {}
    backend = set()
    by_pose = {}
    skipped = {key: "未定位关节" for key in _EXPECTED}
    for key, *_ in tests:
        skipped[key] = "无有效蒙皮边"
    start = 0
    for obj in meshes:
        co, edges = _mesh_data(obj, arm)
        offset, start = start, start + len(co)
        if not len(edges):
            continue
        w, valid = _weights(obj, bones, index, extended)
        cache = None
        if surface is not None:
            cache = surface.add(obj, co, edges, w, valid, offset)
            w = w[:, : len(tests)]
        use = valid[edges[:, 0]] & valid[edges[:, 1]]
        edge_ids = np.flatnonzero(use)
        excluded += len(edges) - len(edge_ids)
        if not len(edge_ids):
            continue
        a, b = np.ascontiguousarray(edges[edge_ids].T)
        used = np.zeros(len(co), dtype=bool)
        used[a] = used[b] = True
        active = np.flatnonzero(np.any(w[used] > 0.0, axis=0))
        if not len(active):
            excluded += len(edge_ids)
            continue
        here = [tests[j] for j in active]
        r = np.ascontiguousarray(np.linalg.norm(co[a] - co[b], axis=1) / height, dtype=np.float32)
        poses = np.empty((len(here), len(co), 3), dtype=np.float32)
        for j, (key, pivot, axis, angle, _) in enumerate(here):
            delta = co - pivot
            shift = np.cross(axis, delta) * math.sin(angle) + (np.outer(delta @ axis, axis) - delta) * (
                1.0 - math.cos(angle)
            )
            poses[j] = (co + shift * w[:, active[j], None]) / height
            if cache is not None:
                cache[key] = poses[j]
        if probe is not None:
            probe.measure(obj, poses, here, valid)
        backend.add("NumPy")
        stress = np.array(
            [np.abs(np.linalg.norm(x[a] - x[b], axis=1) - r) / np.maximum(r, 0.003) for x in poses]
        )
        if not np.isfinite(stress).all():
            return _unavailable("变形坐标异常")
        for j, (key, *_) in enumerate(here):
            skipped.pop(key, None)
            by_pose[key] = by_pose.get(key, 0) + int((stress[j] > 0.55).sum())
        bad += int((stress.max(axis=0) > 0.55).sum())
        total += len(a)
        j, k = np.unravel_index(stress.argmax(), stress.shape)
        if float(stress[j, k]) > worst.get("strain", -1):
            worst = dict(
                strain=round(float(stress[j, k]), 4), joint=here[j][0], edge=int(edge_ids[k]), mesh=obj.name
            )
    if surface is not None:
        quality = surface.summary()
    result = dict(
        poses=len(by_pose),
        backend="+".join(sorted(backend)),
        edges=total,
        bad_edges=bad,
        quality=quality,
        combo=surface.combo if surface else pose_quality.combo_skipped(quality["skipped"][0]),
        worst=worst,
        by_pose=by_pose,
        skipped=skipped,
        excluded_edges=excluded,
    )
    if skipped:
        result["reason"] = f"有 {len(skipped)} 个关节未定位或无有效蒙皮边"
    return result
