# SPDX-License-Identifier: GPL-3.0-only
"""Surface checks on synthetic bind-space poses. Never pose the user's rig."""

import math
import re

import numpy as np
from mathutils.bvhtree import BVHTree

from .bind_health import _semantic
from .mesh_health import _components, _read

_REGION = ("关节附近", "头发附近", "裙摆附近", "衣物附近", "配件")
_JOINT = {
    "upper_arm": "抬臂",
    "forearm": "屈肘",
    "thigh": "抬腿",
    "shin": "屈膝",
    "head": "转头",
    "torso": "弯腰",
}
_LABEL = {"stretch": "面积异常增大", "collapse": "明显压扁", "contact": "出现新的相交"}
_JOINT_REGION = {
    "upper_arm": "肩部",
    "forearm": "肘部",
    "thigh": "髋部",
    "shin": "膝部",
    "head": "头颈",
    "torso": "腰部",
}
_CLOTH = re.compile(r"sleeve|jacket|garment|dress|shirt|cloth|costume|衣|袖|服装|上着", re.I)


def _name(key):
    role, _, side = key.partition(".")
    return {"L": "向左" if role == "head" else "左侧", "R": "向右" if role == "head" else "右侧"}.get(
        side, ""
    ) + _JOINT[role]


def skipped(reason):
    return dict(
        summary="补充试姿未完成",
        warnings=[],
        tips=[],
        details=[],
        counts={},
        needs_review=False,
        skipped=[reason],
        poses=0,
    )


def combo_skipped(reason):
    return dict(
        skipped(reason),
        summary="组合试姿未完成",
        contact_tests=0,
        counts=dict.fromkeys(_LABEL, 0),
        novel_contact=0,
        by_pose={},
    )


def additions(bones, index, roles, heads, side):
    """Turn the head in both directions and bend the upper trunk forward."""
    tests = []
    for role, key, degrees, axis in (
        ("spine.006", "head.L", 35, (0, 0, 1)),
        ("spine.006", "head.R", -35, (0, 0, 1)),
        ("spine.001", "torso", 22, side),
    ):
        if role not in roles:
            continue
        j = roles[role]
        ids = [j] + [index[b.name] for b in bones[j].children_recursive]
        tests.append((key, heads[j], np.asarray(axis, dtype="f"), math.radians(degrees), ids))
    return tests


def _label(name):
    kind = _semantic(name)
    return {"hair": 1, "skirt": 2, "prop": 4}.get(kind, 3 if _CLOTH.search(name) else 0)


def _regions(obj, co, edges, tri, rec, start, anchors, side):
    """Prefer the shared MMD scan. Infer only detached, unlabelled panels."""
    tags = np.zeros(len(co), np.int8)
    if rec is not None:
        if rec.influenced is not None:
            for bone, rows in rec.influenced.items():
                kind = rec.labels.get(bone)
                if kind in ("hair", "skirt"):
                    idx = np.asarray(rows, dtype=int) - start
                    tags[idx[(idx >= 0) & (idx < len(co))]] = 1 if kind == "hair" else 2
            if rec.extra.get(obj):
                tags[list(rec.extra[obj])] = 2
        else:
            for i, kind in enumerate(("hair", "skirt"), 1):
                tags[list(rec.mask(obj, kind))] = i
    need_hair, need_skirt = not np.any(tags == 1), not np.any(tags == 2)
    if (need_hair or need_skirt) and all(k in anchors for k in ("thigh.L", "thigh.R", "spine.006", "shin.L")):
        hip = (anchors["thigh.L"] + anchors["thigh.R"]) * 0.5
        head = anchors["spine.006"]
        groups = _components(len(co), edges)
        x = (co - hip) @ side
        y = (co - head) @ np.cross([0.0, 0.0, 1.0], side)
        z = co[:, 2] - hip[2]
        limits = np.full((len(co), 6), -np.inf, dtype=np.float32)
        np.maximum.at(limits, groups, np.column_stack((x, y, z, -x, -y, -z)))
        xmax, ymax, zmax, nx, ny, nz = limits.T
        size = np.bincount(groups, minlength=len(co))
        # A dangling lock starts near the head and extends behind the neck.
        hair = (
            (size >= 12)
            & (zmax > head[2] - hip[2] - 0.035)
            & (ymax > 0.09)
            & (ny < 0.04)
            & (zmax + nz > 0.09)
        )
        # Avoid feet, fitted leggings, narrow belts and fused full bodies.
        skirt = (
            (size >= 16)
            & (zmax < 0.135)
            & (zmax > -0.09)
            & (nz > 0.012)
            & (nz < hip[2] - anchors["shin.L"][2] + 0.02)
            & (zmax + nz > 0.045)
            & (np.maximum(xmax, nx) < 0.31)
            & ((xmax + nx > 0.18) | ((ymax + ny > 0.15) & (xmax + nx > 0.10)))
        )
        unknown = tags == 0
        if need_hair:
            tags[unknown & hair[groups]] = 1
        if need_skirt:
            tags[unknown & skirt[groups]] = 2
    # A majority vote tolerates a narrow blend near the waist or hair root.
    region = np.sort(tags[tri], axis=1)[:, 1]
    slots = np.array([_label(s.name) for s in obj.material_slots] + [0], dtype=np.int8)
    slot = slots[np.minimum(_read(obj.data.loop_triangles, "material_index"), len(slots) - 1)]
    named = _label(obj.name)
    if named:
        slot[slot == 0] = named
    use = (region == 0) | (slot == 4)
    region[use] = slot[use]
    return region


def _cross(p):
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


def _contacts(points, tris, outer, inner):
    """Bound worst-case overlap lists even for duplicate or broken meshes."""

    def tree(t):
        ids, inv = np.unique(t, return_inverse=True)
        return BVHTree.FromPolygons(points[ids].tolist(), inv.reshape(-1, 3).tolist(), all_triangles=True)

    limb_tree = tree(tris[inner])
    step = max(1, 750000 // len(inner))
    found = []
    for start in range(0, len(outer), step):
        batch = outer[start : start + step]
        pairs = tree(tris[batch]).overlap(limb_tree)
        if len(pairs) > 40000:
            return None
        if pairs:
            found.append(_crossings(points, tris, batch, inner, pairs))
    return np.concatenate(found) if found else np.empty(0, dtype=int)


def _crossings(points, tris, outer, inner, pairs):
    """Return outer triangle indices crossing the limb, ignoring grazing faces."""
    i, j = np.asarray(pairs).T
    cloth = points[tris[outer[i]]]
    limb = points[tris[inner[j]]]

    def cuts(a, b):
        normal = _cross(b)
        normal /= np.maximum(1.0e-12, np.linalg.norm(normal, axis=1, keepdims=True))
        d = ((a - b[:, :1]) * normal[:, None, :]).sum(axis=2)
        return (d.min(axis=1) < -0.00025) & (d.max(axis=1) > 0.00025)

    hit = cuts(cloth, limb) & cuts(limb, cloth)
    return np.unique(outer[i[hit]])


class Probe:
    """Reuse the exact weights and limb poses already built by strain.evaluate."""

    def __init__(self, tests, anchors, side, height, rec):
        self.tests, self.height, self.rec = tests, height, rec
        self.anchors, self.side = anchors, side
        self.names, self.arrays, self.notes = [], [], []
        self.details, self.measured = [], set()
        self.counts = dict.fromkeys(_LABEL, 0)
        self.comparisons = 0
        self.size = 0
        self.cached = []
        self.hits = {}
        self.combo = combo_skipped("没有可比较的蒙皮面")

    def add(self, obj, co, edges, weights, valid, start):
        if not obj.data.polygons or not valid.any() or not np.isfinite(co).all():
            return
        if obj.parent_type == "BONE" or any(
            mod.type == "ARMATURE"
            and (mod.use_bone_envelopes or not mod.use_vertex_groups or mod.vertex_group)
            for mod in obj.modifiers
        ):
            self.notes.append(obj.name + " 使用特殊蒙皮，已跳过补充试姿")
            return
        tri = _read(obj.data.loop_triangles, "vertices", 3)
        points = co / self.height
        region = _regions(obj, points, edges, tri, self.rec, start, self.anchors, self.side)
        keep = valid[tri].all(axis=1) & (region != 4)
        if not keep.any():
            return
        owner = np.full(keep.sum(), len(self.names), dtype=np.int32)
        self.names.append(obj.name)
        cache = {}
        self.cached.append(cache)
        self.arrays.append(
            (points, weights, tri[keep] + self.size, region[keep], owner, np.flatnonzero(keep))
        )
        self.size += len(points)
        return cache

    def _record(self, ids, code, key):
        if not len(ids):
            return
        # Do not turn an isolated sliver or a single point contact into a warning.
        groups = self.owner[ids] * len(_REGION) + self.region[ids]
        for group, n in zip(*np.unique(groups, return_counts=True)):
            if n < 3:
                continue
            owner, region = divmod(int(group), len(_REGION))
            idx = ids[groups == group]
            self.counts[code] += int(n)
            label = _REGION[region] if region else _JOINT_REGION[key.split(".")[0]] + "附近"
            if code == "contact":
                label = "头发与手臂之间" if region == 1 else "裙摆与腿部之间"
            self.details.append(
                dict(
                    code=code,
                    joint=key,
                    pose=_name(key),
                    mesh=self.names[owner],
                    region=label,
                    count=int(n),
                    triangles=self.source[idx[:10]].tolist(),
                )
            )

    def _surface(self, points, moved, key, w):
        # Rigidly moving patches preserve area. Skip them before gathering triangles.
        values = w[self.tri]
        spread = np.ptp(values, axis=1)
        ids = np.flatnonzero((spread if w.ndim == 1 else spread.max(axis=1)) > 0.015)
        if not len(ids):
            return
        old = points[self.tri[ids]]
        area = np.linalg.norm(_cross(old), axis=1)
        span2 = np.square(old - np.roll(old, 1, axis=1)).sum(axis=2).max(axis=1)
        valid = (area > 2.0e-6) & (area > span2 * 0.055)
        ids = ids[valid]
        ratio = np.linalg.norm(_cross(moved[self.tri[ids]]), axis=1) / area[valid]
        if w.ndim == 1:
            self._record(ids[ratio > 2.1], "stretch", key)
            self._record(ids[ratio < 0.24], "collapse", key)
        else:
            # Use the dominant weight transition for the anatomical hint.
            # A bend at the knee should not be reported as a hip defect.
            joint = spread[ids].argmax(axis=1)
            for col, single in enumerate(key):
                self._record(ids[(joint == col) & (ratio > 2.1)], "stretch", single)
                self._record(ids[(joint == col) & (ratio < 0.24)], "collapse", single)

    def _contact(self, points, moved, key, w, arms, *, exact=False):
        role = key.split(".")[0]
        if role == "torso":
            return
        leg = role in ("thigh", "shin")
        outer = self.region == (2 if leg else 1)
        if not outer.any():
            return
        # Distinct surfaces only. Exclude common vertices along garment seams.
        inner = (self.region != 1) & (self.region != 2)
        driver = arms if role == "head" else w
        inner &= (driver[self.tri] > 0.60).all(axis=1)
        if not inner.any():
            return
        border = np.zeros(len(points), dtype=bool)
        border[self.tri[outer]] = True
        inner &= ~border[self.tri].any(axis=1)
        a, b = np.flatnonzero(outer), np.flatnonzero(inner)
        if not len(b):
            return
        # AABB rejection before constructing trees includes separate meshes.
        cloth, limb = moved[self.tri[a]], moved[self.tri[b]]

        def nearby(part, other):
            return (
                (part.max(axis=1) >= other.min(axis=(0, 1))) & (part.min(axis=1) <= other.max(axis=(0, 1)))
            ).all(axis=1)

        a, b = a[nearby(cloth, limb)], b[nearby(limb, cloth)]
        if not len(a) or not len(b):
            self.hits[key] = np.empty(0, dtype=int)
            self.comparisons += 1
            return
        if len(a) * len(b) > 30_000_000:
            self.notes.append(_name(key) + "接触区域过密，已跳过相交检查")
            return
        now = _contacts(moved, self.tri, a, b)
        if now is None:
            self.notes.append(_name(key) + "有大量重复接触，请先核对重叠面")
            return
        if not len(now) or (len(now) < 3 and not exact):
            self.hits[key] = now
            self.comparisons += 1
            return
        all_inner = np.flatnonzero(inner)
        if len(now) * len(all_inner) > 30_000_000:
            self.notes.append(_name(key) + "静止接触区域过密，已跳过相交检查")
            return
        rest = _contacts(points, self.tri, now, all_inner)
        if rest is None:
            self.notes.append(_name(key) + "静止接触过密，请先核对重叠面")
            return
        self.comparisons += 1
        self.hits[key] = np.setdiff1d(now, rest)
        self._record(self.hits[key], "contact", key)

    def summary(self):
        if not self.arrays:
            return skipped("、".join(self.notes[:3]) or "没有可比较的蒙皮面")
        points, weights, self.tri, self.region, self.owner, self.source = (
            np.concatenate(chunks) if len(chunks) > 1 else chunks[0] for chunks in zip(*self.arrays)
        )
        arm_ids = [i for i, (key, *_) in enumerate(self.tests) if key.startswith("upper_arm.")]
        arms = weights[:, arm_ids].sum(axis=1)
        used = np.zeros(len(points), dtype=bool)
        used[self.tri] = True
        for j, (key, pivot, axis, angle, _) in enumerate(self.tests):
            w = weights[:, j]
            affected = (w > 0.0) & used
            if not affected.any():
                continue
            if any(key in cache for cache in self.cached):
                chunks = [cache.get(key, data[0]) for cache, data in zip(self.cached, self.arrays)]
                moved = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
            else:
                delta = points[affected] - pivot / self.height
                shift = np.cross(axis, delta) * math.sin(angle) + (np.outer(delta @ axis, axis) - delta) * (
                    1.0 - math.cos(angle)
                )
                moved = points.copy()
                moved[affected] += shift * w[affected, None]
            self.measured.add(key)
            self._surface(points, moved, key, w)
            self._contact(points, moved, key, w, arms)
        if not self.measured:
            return skipped("无有效关节权重，无法估算姿态变化")
        self.combo = self._combined(points, weights)
        self.details.sort(key=lambda d: -d["count"])
        warnings = [
            f"试姿估算 · {d['pose']}时{d['region']}有 {d['count']} 个三角面{_LABEL[d['code']]}"
            for d in self.details[:6]
        ]
        tips = []
        if self.counts["contact"]:
            tips.append("逐侧检查衣摆与腿、发束与手臂的间距，先核对蒙皮，再试播物理。")
        if self.counts["collapse"] or self.counts["stretch"]:
            tips.append("检查异常面周围的关节位置和权重过渡，留意袖口、衣褶和发根。")
        if not self.comparisons:
            self.notes.append("没有可比较的衣摆与腿或发束与手臂表面，未检查相交")
        text = f"{len(self.measured)} 组试姿 · " + ("局部变形需复核" if warnings else "未见成片严重变形")
        return dict(
            summary=text,
            warnings=warnings,
            tips=tips,
            counts=self.counts,
            needs_review=bool(warnings),
            skipped=self.notes[:8],
            details=self.details[:40],
            poses=len(self.measured),
            contact_tests=self.comparisons,
            scope="按静止权重估算，计数按姿势累计，不含物理、约束或完整动画。",
        )

    def _combined(self, points, weights):
        """Measure the six combinations separately from all single poses."""
        lookup = {row[0]: i for i, row in enumerate(self.tests)}
        cases = [("head." + h, "upper_arm." + a) for h in "LR" for a in "LR"]
        cases += [("thigh." + s, "shin." + s) for s in "LR"]
        rows, notes, details, candidates = {}, [], [], []
        total = dict.fromkeys(_LABEL, 0)
        novel = comparisons = 0
        for first, second in cases:
            key = first + "+" + second
            side = "左" if second.endswith(".L") else "右"
            title = (
                _name(first) + "并抬" + side + "臂" if first.startswith("head") else "抬" + side + "腿并屈膝"
            )
            if not {first, second}.issubset(self.measured):
                notes.append(title + "缺少有效关节")
                continue
            i, j = lookup[first], lookup[second]
            leg = first.startswith("thigh")
            wa, wb = weights[:, i], weights[:, j]
            if (leg and np.any(wb > wa + 0.0001)) or (not leg and np.any(wa + wb > 1.0001)):
                notes.append(title + "的骨链关系不明确")
                continue
            moved = _compose(points, self.tests[i], self.tests[j], wa, wb, self.height, leg)
            probe = self._surface_probe()
            # Restrict the contact check to the actively raised limb.
            target, driver = (first, wa) if leg else (second, wb)
            probe._surface(points, moved, (first, second), np.column_stack((wa, wb)))
            probe._contact(points, moved, target, driver, None)
            tested = bool(probe.comparisons)
            comparable = tested and first in self.hits and second in self.hits
            comparisons += int(tested)
            if not tested:
                notes.append(title + " · " + (probe.notes[0] if probe.notes else "未找到可比较的表面"))
            elif not comparable:
                notes.append(title + "缺少完整单姿势参照，未统计组合独有相交")
            extra = None
            if comparable:
                extra = np.setdiff1d(probe.hits[target], np.union1d(self.hits[first], self.hits[second]))
            new_count = 0
            for item in probe.details:
                item.update(joint=key, pose=title)
                if item["code"] == "contact":
                    item["novel_contact"] = None
                    if comparable:
                        unique = extra[self.owner[extra] == self.names.index(item["mesh"])]
                        item["novel_contact"] = len(unique)
                        new_count += len(unique)
                        # A locate request should lead with newly involved faces.
                        if len(unique):
                            item["triangles"] = self.source[unique[:10]].tolist()
                details.append(item)
            novel += new_count
            rows[key] = dict(
                probe.counts, contact_tested=tested, novel_contact=new_count if comparable else None
            )
            if tested and probe.counts["contact"]:
                candidates.append((probe.counts["contact"], key, title, i, j, leg))
            for code in total:
                total[code] += probe.counts[code]
        if not rows:
            return combo_skipped("骨架缺少可组合的关节或有效权重")
        details.sort(key=lambda row: (-(row.get("novel_contact") or 0), -row["count"]))
        warnings = []
        for row in details[:6]:
            suffix = f"，其中 {row['novel_contact']} 个仅在组合时出现" if row.get("novel_contact") else ""
            warnings.append(
                f"组合试姿 · {row['pose']}时{row['region']}有 {row['count']} 个三角面"
                + _LABEL[row["code"]]
                + suffix
            )
        tips = self._trials(points, weights, rows, candidates)
        if total["contact"]:
            tips.append("分别检查单关节和组合试姿，重点查看组合时新出现的接触面。")
        if total["stretch"] or total["collapse"]:
            tips.append("核对复合动作中关节两侧的权重过渡和骨骼轴向。")
        state = "局部需复核" if details else ("部分未测" if notes else "未见成片异常")
        return dict(
            summary=f"{len(rows)} 组组合试姿 · {state}",
            poses=len(rows),
            counts=total,
            novel_contact=novel,
            contact_tests=comparisons,
            by_pose=rows,
            warnings=warnings,
            tips=tips,
            details=details[:40],
            skipped=notes,
            needs_review=bool(details),
            scope="按静止蒙皮权重估算，按姿势累计三角面，不含约束和物理，不驱动场景。",
        )

    def _surface_probe(self):
        other = Probe(self.tests, self.anchors, self.side, self.height, self.rec)
        other.names, other.owner, other.source = self.names, self.owner, self.source
        other.tri, other.region = self.tri, self.region
        return other

    def _trials(self, points, weights, rows, candidates):
        """Two independent half-angle probes per risky pose, never edit animation."""
        limit = 2 if len(self.tri) > 100000 else 4
        choices = []
        for before, key, title, i, j, leg in sorted(candidates, reverse=True)[:limit]:
            first, second = self.tests[i], self.tests[j]
            wa, wb = weights[:, i], weights[:, j]
            target, driver = (first[0], wa) if leg else (second[0], wb)
            row = rows[key]
            row["trials"] = []
            for slot in (0, 1):
                tests = [first, second]
                joint, pivot, axis, angle, ids = tests[slot]
                tests[slot] = (joint, pivot, axis, angle * 0.5, ids)
                moved = _compose(points, *tests, wa, wb, self.height, leg)
                probe = self._surface_probe()
                probe._contact(points, moved, target, driver, None, exact=True)
                if not probe.comparisons:
                    continue
                probe._surface(points, moved, (first[0], second[0]), np.column_stack((wa, wb)))
                # Even isolated contacts count here. Never recommend a change
                # merely because a few faces fell under the reporting cutoff.
                after = len(probe.hits[target])
                original = round(abs(math.degrees(angle)), 2)
                reduced = original * 0.5
                safe = after < before and all(probe.counts[k] <= row[k] for k in ("stretch", "collapse"))
                row["trials"].append(
                    dict(
                        joint=joint,
                        degrees=original,
                        trial_degrees=reduced,
                        contact=after,
                        stretch=probe.counts["stretch"],
                        collapse=probe.counts["collapse"],
                        improved=safe,
                    )
                )
                if safe:
                    fixed = tests[1 - slot]
                    held = abs(math.degrees(fixed[3]))
                    change = _JOINT[joint.split(".")[0]]
                    keep = _JOINT[fixed[0].split(".")[0]]
                    tip = (
                        f"{title}时，保持{keep} {held:g}°，将{change}从 {original:g}° 试调至 "
                        f"{reduced:g}°，估算相交面从 {before} 个降至 {after} 个。"
                        "仅在副本数据上试算，未改真实动作或权重。"
                    )
                    choices.append((before - after, tip))
        return [max(choices)[1]] if choices else []


def _rotate_delta(vectors, axis, angle):
    return np.cross(axis, vectors) * math.sin(angle) + (np.outer(vectors @ axis, axis) - vectors) * (
        1.0 - math.cos(angle)
    )


def _compose(points, first, second, wa, wb, height, leg):
    """LBS on two independent branches, or a nested thigh / shin chain."""
    _, pivot_a, axis_a, angle_a, _ = first
    _, pivot_b, axis_b, angle_b, _ = second
    moved = points.copy()
    a, b = wa > 0.0, wb > 0.0
    moved[a] += _rotate_delta(points[a] - pivot_a / height, axis_a, angle_a) * wa[a, None]
    child = _rotate_delta(points[b] - pivot_b / height, axis_b, angle_b)
    if leg:
        # The shin is already in the thigh subtree. Rotate its incremental
        # displacement in the thigh frame, without weighting the thigh twice.
        child += _rotate_delta(child, axis_a, angle_a)
    moved[b] += child * wb[b, None]
    return moved
