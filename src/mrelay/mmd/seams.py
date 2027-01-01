# SPDX-License-Identifier: GPL-3.0-only
"""Rest boundary correspondence, expression deltas and motion probes. No topology edits."""

import re

import numpy as np

from . import mesh_health as mh
from . import seam_pairs, weight_audit

_FEATURES = re.compile(
    r"まぶた|瞼|睫|まつげ|目|眼|瞳|眉|口|唇|舌|歯|牙|頬|顎|下巴|嘴|eye|lip|lash|mouth|jaw|teeth|tongue|brow",
    re.I,
)


def _whole_segments(groups, candidates):
    """Never weld just one end of a split edge if the other end is protected."""
    remaining = set(candidates)
    if not groups:
        return []
    neighbors = {}
    for row in groups:
        for pair in row:
            neighbors.setdefault(tuple(pair), set()).update(tuple(p) for p in row)
    stop = set(neighbors) - remaining
    while stop:
        skipped = stop.pop()
        for adjacent in neighbors[skipped]:
            if adjacent in remaining:
                remaining.remove(adjacent)
                stop.add(adjacent)
    return sorted(remaining)


def _shape_check(obj, twins, scale):
    keys = obj.data.shape_keys
    drift = np.zeros(len(twins), dtype=bool)
    peak = 0.0
    name = ""
    protected = drift.copy()
    if keys and len(keys.key_blocks) > 1 and len(twins):
        a, b = twins.T
        points = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
        for key in keys.key_blocks:
            if key == keys.reference_key or key.name.lower().startswith("mmd_sdef"):
                continue
            if len(key.data) != len(points):
                return np.ones(len(a), bool), drift, "", 0.0
            key.data.foreach_get("co", points.ravel())
            distance = np.linalg.norm(points[a] - points[b], axis=1) / scale
            if not np.isfinite(distance).all():
                return np.ones(len(a), bool), drift, "", 0.0
            protected |= distance > 1.0e-6
            drift |= distance > 0.00008
            worst = float(distance.max())
            if worst > peak:
                peak, name = worst, key.name
    return protected, drift, name, peak


def _probe(obj, arm, allow_weld=False):
    raw = seam_pairs.find(obj)
    pairs = raw["pairs"]
    row = dict(
        name=obj.name,
        edges=int(raw["edges"]),
        pairs=len(pairs),
        ambiguous=int(raw["ambiguous"]),
        near=int(raw["near"]),
        pose_gaps=0,
        shape_gaps=0,
        protected=0,
        vertices_to_check=[],
        different=0,
    )
    if not pairs:
        return row, [], [], []
    twins = np.asarray(pairs, dtype=np.int32)
    base = mh._read(obj.data.vertices, "co", 3, np.float32)
    scale = max(1e-10, float(np.linalg.norm(np.ptp(base, axis=0))))
    locked, drift, key, peak = _shape_check(obj, twins, scale)
    row["shape_gaps"] = int(drift.sum())
    if row["shape_gaps"]:
        row.update(
            shape_key=key, shape_peak=round(peak, 7), vertices_to_check=twins[drift][:48].ravel().tolist()
        )
    if not arm:
        return row, [], [], []
    special = weight_audit._special_vertices(obj)
    deform = {
        g.index for g in obj.vertex_groups if g.name in arm.data.bones and arm.data.bones[g.name].use_deform
    }
    forbidden = {
        g.index
        for g in obj.vertex_groups
        if (
            g.name in weight_audit._MASKS
            or _FEATURES.search(g.name)
            or (g.index in deform and g.lock_weight)
            or (g.name in arm.data.bones and g.index not in deform)
        )
    }
    verts = obj.data.vertices
    rows = {}
    for i in np.unique(twins).tolist():
        r = {}
        for g in verts[i].groups:
            if g.group in forbidden:
                special[i] = True
            if g.group in deform and g.weight > 0:
                r[g.group] = g.weight
        rows[i] = r
    locked |= special[twins].any(axis=1)
    row["protected"] = int(locked.sum())
    adjust = []
    different = []
    join = []
    for k, (a, b) in enumerate(pairs):
        l, r = rows[a], rows[b]
        both = l.keys() == r.keys()
        same = both and all(abs(l[g] - r[g]) <= 0.00001 for g in l)
        if not same:
            different.append((a, b))
        if locked[k] or not both or not l:
            continue
        if not same and weight_audit._seam_mean([l, r]):
            adjust.append((a, b))
        if allow_weld and same and abs(sum(l.values()) - 1.0) < 0.0001:
            join.append((a, b))
    row["different"] = len(different)
    if allow_weld:
        join = _whole_segments(raw.get("groups"), join)
    return row, adjust, different, join


class Probe:
    def __init__(self, arm, meshes):
        self.rows = {}
        self.plans = {}
        self.tests = {}
        for obj in meshes:
            if not obj.data.polygons:
                continue
            try:
                row, adjust, different, _ = _probe(obj, arm)
            except (ValueError, ArithmeticError, RuntimeError, MemoryError) as ex:
                self.rows[obj] = dict(name=obj.name, skipped=str(ex)[:128] or "接缝检查未完成")
                continue
            self.rows[obj] = row
            if adjust:
                self.plans[obj] = adjust
            if different:
                self.tests[obj] = different

    def measure(self, obj, poses, tests, valid):
        if obj not in self.tests:
            return
        pairs = np.asarray(self.tests[obj], dtype=np.int32)
        pairs = pairs[valid[pairs].all(axis=1)]
        if not len(pairs):
            return
        largest = np.zeros(len(pairs), dtype=np.float32)
        peak = -1.0
        worst = ""
        for pose, (joint, *_) in zip(poses, tests):
            gaps = np.linalg.norm(pose[pairs[:, 0]] - pose[pairs[:, 1]], axis=1)
            if not np.isfinite(gaps).all():
                return
            np.maximum(largest, gaps, out=largest)
            if gaps.max() > peak:
                peak, worst = float(gaps.max()), joint
        ids = np.flatnonzero(largest > 0.00008)
        if not len(ids):
            return
        order = ids[np.argsort(largest[ids])[::-1][:48]]
        info = self.rows[obj]
        info.update(pose_gaps=len(ids), joint=worst, pose_peak=round(peak, 7))
        info["vertices_to_check"] = (pairs[order].ravel().tolist() + info["vertices_to_check"])[:144]

    def summary(self):
        from .diagnostics import joint

        details = list(self.rows.values())
        data = {
            k: sum(int(r.get(k, 0)) for r in details)
            for k in (
                "edges",
                "pairs",
                "ambiguous",
                "near",
                "different",
                "shape_gaps",
                "pose_gaps",
                "protected",
            )
        }
        warnings = []
        tips = []
        for row in details:
            if "skipped" in row:
                warnings.append(row["name"] + " · 未能完成接缝检查")
                continue
            if row["pose_gaps"]:
                warnings.append(
                    f"{row['name']} · 模拟{joint(row['joint'])}时有 {row['pose_gaps']} 对接缝点分离"
                )
            if row["shape_gaps"]:
                warnings.append(
                    f"{row['name']} · {row['shape_gaps']} 对点会随形态键分离，重点看「{row['shape_key']}」"
                )
        if data["shape_gaps"]:
            tips.append("形态键两侧位移不同，检查嘴角和眼睑。保留表情，避免直接焊接。")
        if data["pose_gaps"]:
            tips.append("接缝可能随动作裂开，先检查两侧权重。修复后可对比原权重。")
        if data["near"]:
            tips.append("少量断边彼此接近但位置不同，已保留间隙，建议在局部检查。")
        data.update(
            details=details,
            warnings=warnings,
            tips=tips,
            summary=f"接缝候选 {data['edges']} 对边 · 试姿分离 {data['pose_gaps']} 对点 · 形态键分离 {data['shape_gaps']} 对点",
        )
        return data


def weld_candidates(obj, arm):
    if weight_audit._protection(obj, arm):
        return []
    return _probe(obj, arm, True)[3]
