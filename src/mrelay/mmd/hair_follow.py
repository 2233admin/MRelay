# SPDX-License-Identifier: GPL-3.0-only
"""Conservative chest follow for detached long locks on fresh MRelay bipeds."""

import math

import numpy as np


class _Dense(Exception):
    pass


def _crossings(points, tri, outer, inner):
    """Share the pose inspector's strict transverse contact test and bounds."""
    from .pose_quality import _contacts

    if not len(outer) or not len(inner):
        return np.empty(0, dtype=int)
    hair = points[tri[outer]]
    body = points[tri[inner]]

    def nearby(part, other):
        return (
            (part.max(axis=1) >= other.min(axis=(0, 1))) & (part.min(axis=1) <= other.max(axis=(0, 1)))
        ).all(axis=1)

    outer, inner = outer[nearby(hair, body)], inner[nearby(body, hair)]
    if not len(outer) or not len(inner):
        return np.empty(0, dtype=int)
    if len(outer) * len(inner) > 30_000_000:
        raise _Dense
    hit = _contacts(points, tri, outer, inner)
    if hit is None:
        raise _Dense
    return np.unique(hit)


def adjust(arm, xyz, w, heads, roles, side, slices, locks, tests=()):
    """Only transfer head weight to the chest after testing on private arrays.

    Both drivers are upstream of the arms and legs. Their joint tests are
    invariant, as is a rigid torso bend. No geometry or pose is edited here.
    """
    report = dict(applied=False, vertices=0, before=0, after=0, max_blend=0.0, reason="")

    def skip(reason):
        report["reason"] = reason
        return report

    if not locks:
        return skip("未发现独立后垂长发")
    expected = {"下半身", "上半身", "上半身2", "首", "頭"} | {
        k + s
        for k in ("shoulder", "upper_arm", "forearm", "hand", "thigh", "shin", "foot", "toe")
        for s in (".L", ".R")
    }
    if (
        set(roles) != expected
        or len(arm.data.bones) != 23
        or {b.name for b in arm.data.bones if not b.use_deform} != {"全ての親", "センター"}
    ):
        return skip("保留已有骨骼与发束绑定")
    head, chest = roles["頭"], roles["上半身2"]
    pivot = heads[head]
    if len(xyz) + sum(len(o.data.loop_triangles) for o, _, _ in slices) > 360000:
        return skip("高密度网格需分批复核")
    group = np.zeros(len(xyz), dtype=np.int32)
    for k, ii in enumerate(locks, 1):
        if np.all(w[ii, head] == 1.0) and not np.any(w[ii, chest]):
            group[ii] = k
    if not group.any():
        return skip("保留混合绑定")
    chunks = []
    for obj, start, _ in slices:
        tris = obj.data.loop_triangles
        block = np.empty((len(tris), 3), dtype=np.int32)
        tris.foreach_get("vertices", block.ravel())
        chunks.append(block + start)
    tri = np.concatenate(chunks)
    outer = np.flatnonzero((group[tri] > 0).all(axis=1))
    arm_ids = [roles[k + s] for k in ("upper_arm", "forearm", "hand") for s in (".L", ".R")]
    limb = w[:, arm_ids].sum(axis=1) > 0.60
    inner = np.flatnonzero(limb[tri].all(axis=1))
    if not len(inner) or not len(outer):
        return skip("没有可比较的手臂和发束表面")
    delta = xyz - pivot
    up = np.array([0.0, 0.0, 1.0], dtype=xyz.dtype)

    def pose(axis, angle, weights):
        a = math.radians(angle)
        shift = np.cross(axis, delta) * math.sin(a) + (np.outer(delta @ axis, axis) - delta) * (
            1.0 - math.cos(a)
        )
        return xyz + shift * weights[:, None]

    def contacts(axis, angle, weights, target, rest):
        moved = pose(axis, angle, weights)
        return np.setdiff1d(_crossings(moved, tri, outer, target), rest)

    source = w[:, head]
    try:
        rest = _crossings(xyz, tri, outer, inner)
        lifts = []
        for key, origin, axis, angle, joints in tests:
            if not key.startswith("upper_arm."):
                continue
            influence = w[:, joints].sum(axis=1)
            target = np.flatnonzero((influence[tri] > 0.60).all(axis=1))
            if not len(target):
                continue
            d = xyz - origin
            shift = np.cross(axis, d) * math.sin(angle) + (np.outer(d @ axis, axis) - d) * (
                1.0 - math.cos(angle)
            )
            lifts.append((shift * influence[:, None], target, _crossings(xyz, tri, outer, target)))

        def sample(weights):
            turned = [pose(up, a, weights) for a in (-35, 35)]
            single = [np.setdiff1d(_crossings(p, tri, outer, inner), rest) for p in turned]
            return single + [
                np.setdiff1d(_crossings(p + shift, tri, outer, target), base)
                for shift, target, base in lifts
                for p in turned
            ]

        turns = sample(source)
        count = sum(map(len, turns[:2]))
        report["before"] = report["after"] = count
        combined = sum(map(len, turns[2:]))
        report.update(combo_before=combined, combo_after=combined, attempts=0)
        if max(map(len, turns)) < 3:
            return skip("未见成片转头相交")
        # Limit the adjustment to locks with repeated, newly crossing faces.
        hits = np.bincount(group[tri[np.concatenate(turns), 0]], minlength=len(locks) + 1)
        risky = hits[group] >= 3
        if not risky.any():
            return skip("仅有零散接触")
        # Layered locks can be separate islands yet overlap extensively at
        # rest. Moving just one layer shears the others. Treat intersecting
        # layers of the same bundle as one, leaving detached locks alone.
        at_risk = risky[tri[outer, 0]]
        if not at_risk.all():
            shared = _crossings(xyz, tri, outer[~at_risk], outer[at_risk])
            adjacent = np.bincount(group[tri[shared, 0]], minlength=len(locks) + 1)
            risky |= adjacent[group] >= 3
        # Keep roots fixed. Test progressively stronger falloff on private
        # arrays only; a better average may never hide a worse individual pose.
        t = np.clip(-delta[:, 2] / 0.19, 0.0, 1.0)
        curve = t * t * (3.0 - 2.0 * t)
        best = tuple(map(len, turns))
        chosen = None
        for ceiling in (0.08, 0.13, 0.17, 0.21):
            blend = ceiling * curve
            rows = np.flatnonzero(risky & (blend >= 0.0001))
            candidate = source.copy()
            candidate[rows] = 1.0 - blend[rows]
            trial = sample(candidate)
            report["attempts"] += 1
            score = tuple(map(len, trial))
            if not any(score[i] < best[i] for i in range(len(score))):
                continue
            if any(b > a for a, b in zip(best, score)):
                continue
            # Extra follow must materially improve the pose which still fails.
            if chosen and sum(score[:2]) == sum(best[:2]) and sum(score[2:]) > 0.85 * sum(best[2:]):
                continue
            best = score
            chosen = (rows, candidate, blend, sum(map(len, trial[:2])))
            if not any(best):
                break
        if chosen is None or not (
            (count >= 3 and sum(best[:2]) <= 0.6 * count)
            or (combined >= 3 and sum(best[2:]) <= 0.6 * combined)
        ):
            return skip("转头复测改善不足")
        rows, candidate, blend, after = chosen
        # Check distortion of every touched edge and look for other contacts
        # including collar and back during pitch, roll and intermediate yaw.
        selected = tri[outer[risky[tri[outer, 0]]]]
        pairs = np.stack((selected, np.roll(selected, 1, axis=1)), axis=-1).reshape(-1, 2)
        a, b = pairs.T
        lengths = np.linalg.norm(xyz[a] - xyz[b], axis=1)
        back = np.cross(up, side)
        body = np.flatnonzero(((group == 0) & (source < 0.5))[tri].all(axis=1))
        baseline = _crossings(xyz, tri, outer, body)
        for axis, angle in (
            (up, -35),
            (up, 35),
            (up, -20),
            (up, 20),
            (side, -22),
            (side, 22),
            (back, -20),
            (back, 20),
        ):
            moved = pose(axis, angle, candidate)
            bent = np.linalg.norm(moved[a] - moved[b], axis=1)
            if np.any(np.abs(bent - lengths) > 0.20 * np.maximum(0.003, lengths)):
                return skip("发束边长变化过大")
            new = np.setdiff1d(_crossings(moved, tri, outer, body), baseline)
            if len(new) and len(new) > len(contacts(axis, angle, source, body, baseline)):
                return skip("其他试姿出现新的穿插")
    except _Dense:
        return skip("发束接触区域过密")
    w[rows, head] = candidate[rows]
    w[rows, chest] = 1.0 - candidate[rows]
    report.update(
        applied=True,
        vertices=len(rows),
        after=after,
        combo_after=sum(best[2:]),
        max_blend=round(float(blend[rows].max()), 5),
        reason="转头复测通过",
    )
    return report
