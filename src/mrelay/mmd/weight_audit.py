# SPDX-License-Identifier: GPL-3.0-only
"""Sparse inspection and narrowly scoped edits of an existing MMD skin."""

import hashlib
import json
import math

import numpy as np

from .backend import Model

_TOTALS = (
    "vertices",
    "unweighted",
    "unnormalized",
    "over_limit",
    "invalid",
    "protected",
    "repairable",
    "repaired",
    "seam_repairable",
    "seam_repaired",
)
_MASKS = {"mmd_sdef_mask", "MR • QDEF"}
_MAX_SEAM_CLUSTER = 8


def _protection(obj, arm):
    data = obj.data
    if obj.mode != "OBJECT" or data.is_editmode:
        return "非物体模式"
    if (
        data.users != 1
        or not obj.is_editable
        or not data.is_editable
        or obj.hide_select
        or obj.library
        or obj.override_library
        or data.library
        or data.override_library
    ):
        return "共享或只读网格"
    mods = [m for m in obj.modifiers if m.type == "ARMATURE"]
    if not mods or any(
        m.object != arm
        or not m.use_vertex_groups
        or m.use_bone_envelopes
        or (m.vertex_group and m.vertex_group not in _MASKS)
        for m in mods
    ):
        return "特殊骨架修改器"
    if len(mods) > 1 and not all(m.vertex_group in _MASKS for m in mods):
        return "多重骨架修改器"
    if obj.parent_type == "BONE":
        return "骨骼父级"
    return ""


def _special_vertices(obj):
    """Mirror the importer's SDEF test, including when its driver is muted."""
    data = obj.data
    mask = np.zeros(len(data.vertices), dtype=bool)
    keys = data.shape_keys
    if keys:
        arrays = [keys.key_blocks.get("mmd_sdef_" + suffix) for suffix in ("c", "r0", "r1")]
        if any(arrays):
            if not all(arrays):
                mask[:] = True
                return mask
            basis = np.empty((len(mask), 3), dtype=np.float32)
            coords = np.empty_like(basis)
            data.vertices.foreach_get("co", basis.ravel())
            for key in arrays:
                key.data.foreach_get("co", coords.ravel())
                mask |= (basis != coords).any(axis=1)
    return mask


def _weights(vertex, deform):
    return {g.group: g.weight for g in vertex.groups if g.group in deform and g.weight > 0}


def _fill_holes(data, holes, deform, protected, invalid):
    """Fill at most four connected interior points with a consistent outer ring."""
    edges = np.empty((len(data.edges), 2), dtype=np.int32)
    data.edges.foreach_get("vertices", edges.ravel())
    corners = np.empty(len(data.loops), dtype=np.int32)
    data.loops.foreach_get("edge_index", corners)
    boundary = edges[np.bincount(corners, minlength=len(edges)) != 2]
    excluded = set(np.intersect1d(boundary, holes).tolist())
    neighbors = {int(i): [] for i in holes}
    for ends in (edges, edges[:, ::-1]):
        for i, j in ends[np.isin(ends[:, 0], holes)]:
            neighbors[int(i)].append(int(j))
    unseen = set(neighbors)
    while unseen:
        pending = [unseen.pop()]
        component = set(pending)
        while pending:
            adjacent = unseen.intersection(neighbors[pending.pop()])
            unseen.difference_update(adjacent)
            component.update(adjacent)
            pending.extend(adjacent)
        if len(component) > 4 or component.intersection(excluded):
            continue
        if any(len(neighbors[i]) < 3 or len(set(neighbors[i]) - component) < 2 for i in component):
            continue
        ring = sorted(set().union(*(neighbors[i] for i in component)) - component)
        if len(ring) < (3 if len(component) == 1 else 4) or protected[ring].any() or invalid[ring].any():
            continue
        weights = [_weights(data.vertices[j], deform) for j in ring]
        if any(abs(sum(row.values()) - 1.0) > 0.0001 for row in weights):
            continue
        keys = set(weights[0])
        if len(keys) > 4 or any(row.keys() != keys for row in weights):
            continue
        if any(max(row[k] for row in weights) - min(row[k] for row in weights) > 0.08 for k in keys):
            continue
        if len(component) == 1:
            merged = {k: sum(row[k] for row in weights) for k in keys}
            total = sum(merged.values())
            yield next(iter(component)), {k: v / total for k, v in merged.items()}
            continue
        # Solve a tiny graph Laplace system with the original boundary fixed.
        # No repaired point becomes a source for another patch.
        basis = sorted(keys)
        rows = {i: n for n, i in enumerate(sorted(component))}
        fixed = {i: np.array([w[k] for k in basis]) for i, w in zip(ring, weights)}
        laplace = np.zeros((len(rows), len(rows)))
        rhs = np.zeros((len(rows), len(basis)))
        for i, n in rows.items():
            laplace[n, n] = len(neighbors[i])
            for j in neighbors[i]:
                if j in rows:
                    laplace[n, rows[j]] -= 1.0
                else:
                    rhs[n] += fixed[j]
        solution = np.linalg.solve(laplace, rhs)
        if not np.isfinite(solution).all() or np.any(solution <= 0.0):
            continue
        solution /= solution.sum(axis=1, keepdims=True)
        for i, n in rows.items():
            yield i, dict(zip(basis, solution[n].tolist()))


def _clusters(pairs, count):
    """Collapse repeated and overlapping correspondences before averaging."""
    links = {}
    for a, b in pairs:
        if any(
            isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 0 <= k < count for k in (a, b)
        ):
            raise ValueError("接缝顶点编号已变化，请重新检查")
        a, b = int(a), int(b)
        if a == b:
            continue
        links.setdefault(a, set()).add(b)
        links.setdefault(b, set()).add(a)
    while links:
        start, adjacent = links.popitem()
        component = [start]
        pending = list(adjacent)
        while pending:
            i = pending.pop()
            rest = links.pop(i, None)
            if rest is not None:
                component.append(i)
                pending.extend(rest)
        if len(component) <= _MAX_SEAM_CLUSTER:
            yield sorted(component)


def _seam_mean(rows):
    """Require the same positive bone support and small whole-cluster spread."""
    if all(row == rows[0] for row in rows[1:]):
        return None
    keys = rows[0].keys()
    if not 2 <= len(keys) <= 4 or any(r.keys() != keys or abs(sum(r.values()) - 1.0) > 0.0001 for r in rows):
        return None
    spans = [max(r[k] for r in rows) - min(r[k] for r in rows) for k in keys]
    if not 0.00001 < max(spans) <= 0.0400001 or sum(spans) > 0.0800002:
        return None
    totals = {k: math.fsum(r[k] for r in rows) for k in keys}
    denominator = math.fsum(totals.values())
    return {k: float(np.float32(v / denominator)) for k, v in totals.items()}


def _scan(obj, arm, bone_names, force_skip, clusters=(), seams_only=False):
    data = obj.data
    n = len(data.vertices)
    reason = force_skip or _protection(obj, arm)
    deform = {g.index for g in obj.vertex_groups if g.name in bone_names}
    # The importer locks non-deforming edge-scale and vertex-order metadata
    # on every vertex. These groups are never edited or used as influences.
    controls = {b.name for b in arm.data.bones if not b.use_deform}
    blocked = {
        g.index
        for g in obj.vertex_groups
        if (g.lock_weight and g.index in deform) or g.name in _MASKS or g.name in controls
    }
    protected = np.ones(n, dtype=bool) if reason else _special_vertices(obj)
    invalid = np.zeros(n, dtype=bool)
    sums = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.int32)
    for i, vertex in enumerate(data.vertices):
        total = count = 0
        for group in vertex.groups:
            index = group.group
            if index in blocked:
                protected[i] = True
            if index not in deform:
                continue
            value = group.weight
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                invalid[i] = True
            elif value > 0.0:
                total += value
                count += 1
        sums[i], counts[i] = total, count
    holes = (counts == 0) & ~invalid
    error = np.abs(sums - 1.0)
    drift = (error > 0.0001) & (counts > 0) & ~invalid
    excess = counts > 4
    safe = ~(protected | invalid | excess)
    changes = {}
    # Avoid guessing across entire missing panels, intentionally partial masks
    # or exporters using a different weight convention.
    limit = min(64, max(1, n // 200))
    if not seams_only and int(holes.sum() + drift.sum()) <= limit:
        selected = np.flatnonzero(safe & holes)
        if len(selected):
            changes.update(_fill_holes(data, selected, deform, protected, invalid))
        for i in np.flatnonzero(safe & drift & (error <= 0.01) & (counts >= 2)):
            row = _weights(data.vertices[int(i)], deform)
            changes[int(i)] = {k: float(v / sums[i]) for k, v in row.items()}
    elif not seams_only and not reason:
        reason = "疑似成片缺失或异常，保留原权重"
    seams = []
    ordinary = len(changes)
    if clusters and not reason:
        eligible = safe & (counts >= 2) & ~drift
        for cluster in clusters:
            if not all(eligible[i] for i in cluster):
                continue
            rows = [_weights(data.vertices[i], deform) for i in cluster]
            mean = _seam_mean(rows)
            if mean is None:
                continue
            seams.append(cluster)
            for i, row in zip(cluster, rows):
                if row != mean:
                    changes[i] = mean
    stats = dict(
        name=obj.name,
        vertices=n,
        unweighted=int(holes.sum()),
        unnormalized=int(drift.sum()),
        over_limit=int(excess.sum()),
        invalid=int(invalid.sum()),
        protected=int(protected.sum()),
        repairable=len(changes),
        repaired=0,
        seam_repairable=len(changes) - ordinary,
        seam_repaired=0,
        skip_reason=reason,
    )
    return stats, changes, seams


def _summary(details):
    report = {k: sum(d[k] for d in details) for k in _TOTALS}
    report.update(
        meshes=len(details),
        details=details,
        needs_review=not report["vertices"]
        or any(report[k] for k in ("unweighted", "unnormalized", "over_limit", "invalid", "seam_repairable")),
    )
    return report


def _qdef_reason(root, meshes):
    # Missing QDEF group means the original indices may no longer be valid.
    try:
        qdef = bool(json.loads(root.get("mr_pmx21", "{}")).get("qdef"))
    except (ValueError, TypeError, AttributeError):
        qdef = True
    return (
        "缺少可靠的 QDEF 索引"
        if qdef and (len(meshes) != 1 or "MR • QDEF" not in meshes[0].vertex_groups)
        else ""
    )


def inspect_weights(root, progress=None, *, write=False, capture=None, seam_plans=None, seams_only=False):
    model = Model(root)
    arm = model.armature()
    meshes = list(model.meshes())
    reason = _qdef_reason(root, meshes)
    return inspect_armature(
        arm,
        meshes,
        progress,
        write=write,
        reason=reason,
        capture=capture,
        seam_plans=seam_plans,
        seams_only=seams_only,
    )


def _mesh_signature(obj):
    """Persist rest geometry and index order, not session-only Blender pointers."""
    data = obj.data
    digest = hashlib.blake2b(digest_size=16)
    for seq, attr, width, dtype in (
        (data.vertices, "co", 3, np.float32),
        (data.edges, "vertices", 2, np.int32),
        (data.loops, "vertex_index", 1, np.int32),
        (data.polygons, "loop_total", 1, np.int32),
    ):
        values = np.empty(len(seq) * width, dtype=dtype)
        seq.foreach_get(attr, values)
        digest.update(values)
    return [data.name, len(data.vertices), len(data.edges), len(data.polygons), digest.hexdigest()]


def _deform_row(obj, i, names):
    # Include zero-weight memberships. Removing a zero and adding it back
    # later would otherwise be indistinguishable from an absent group.
    row = {}
    for element in obj.data.vertices[i].groups:
        group = obj.vertex_groups[element.group]
        if group.name in names:
            row[group.name] = element.weight
    return row


def _write(group, i, value):
    if value is None:
        group.remove([i])
    else:
        group.add([i], value, "REPLACE")


def _validate_pair(old, new):
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    if any(type(v) not in (float, int) or not 0.0 <= v <= 1.0 for row in (old, new) for v in row.values()):
        return False
    if not old.keys() <= new.keys() or abs(sum(new.values()) - 1.0) > 0.00001:
        return False
    if not 1 <= sum(v > 0.0 for v in new.values()) <= 4:
        return False
    total = sum(old.values())
    if not total:
        return True
    return (
        old.keys() == new.keys()
        and sum(v > 0.0 for v in old.values()) >= 2
        and 0.0001 < abs(total - 1.0) <= 0.01
        and all(abs(old[k] / total - new[k]) < 1.0e-6 for k in old)
    )


def _validate_seams(patch, rows):
    """Verify recorded seam targets by recomputing their mean from original weights."""
    clusters = patch.get("seams", [])
    if not isinstance(clusters, list):
        raise ValueError("接缝记录格式异常")
    if not clusters:
        return set()
    entries = {}
    for item in rows:
        if not isinstance(item, list) or len(item) != 3 or type(item[0]) is not int:
            raise ValueError("权重记录格式异常")
        entries[item[0]] = item[1:]
    members = set()
    for cluster in clusters:
        if not isinstance(cluster, list) or not 2 <= len(cluster) <= _MAX_SEAM_CLUSTER:
            raise ValueError("接缝记录不完整")
        positive = []
        for i in cluster:
            if type(i) is not int or i in members or i not in entries:
                raise ValueError("接缝顶点重复或缺失")
            members.add(i)
            old, new = entries[i]
            if (
                not isinstance(old, dict)
                or not isinstance(new, dict)
                or any(type(v) not in (int, float) or not 0.0 <= v <= 1.0 for v in old.values())
            ):
                raise ValueError("接缝权重记录格式异常")
            positive.append({k: v for k, v in old.items() if v > 0.0})
        mean = _seam_mean(positive)
        if not mean or any(entries[i][1] != {**entries[i][0], **mean} for i in cluster):
            raise ValueError("接缝两侧权重记录不一致")
    return members


def toggle_patch(arm, meshes, patches, applied):
    """Preflight every complete deform row before writing anything. Return the new state."""
    if (
        type(applied) is not bool
        or not isinstance(patches, dict)
        or patches.get("version") != 2
        or not isinstance(patches.get("meshes"), dict)
        or not patches["meshes"]
    ):
        raise ValueError("旧版或不完整的权重记录，无法安全切换")
    if (
        arm.mode != "OBJECT"
        or not arm.is_editable
        or arm.override_library
        or arm.library
        or not arm.data.is_editable
        or arm.data.library
        or arm.data.override_library
        or arm.hide_select
        or patches.get("arm") != [arm.name, arm.data.name]
    ):
        raise ValueError("骨架已更换、只读或锁定，保留当前权重")
    by_name = {o.name: o for o in meshes}
    if arm.parent and _qdef_reason(arm.parent, list(by_name.values())):
        raise ValueError("QDEF 保护信息不完整，保留当前权重")
    names = {b.name for b in arm.data.bones if b.use_deform}
    controls = {b.name for b in arm.data.bones if not b.use_deform}
    todo = []
    changed = set()
    for name, patch in patches["meshes"].items():
        obj = by_name.get(name)
        if (
            not obj
            or _protection(obj, arm)
            or not isinstance(patch, dict)
            or patch.get("signature") != _mesh_signature(obj)
        ):
            raise ValueError("网格已更换、编辑或受到保护，保留当前权重")
        rows = patch.get("rows")
        if not isinstance(rows, list) or not 1 <= len(rows) <= len(obj.data.vertices):
            raise ValueError("权重记录不完整")
        seam_ids = _validate_seams(patch, rows)
        if len(rows) - len(seam_ids) > 64:
            raise ValueError("权重记录不完整")
        special = _special_vertices(obj)
        seen = set()
        for row in rows:
            if not isinstance(row, list) or len(row) != 3:
                raise ValueError("权重记录格式异常")
            i, old, new = row
            if (
                type(i) is not int
                or i in seen
                or not 0 <= i < len(special)
                or special[i]
                or (i not in seam_ids and not _validate_pair(old, new))
            ):
                raise ValueError("权重记录异常或已启用特殊变形，未切换")
            seen.add(i)
            expected, target = (new, old) if applied else (old, new)
            if _deform_row(obj, i, names) != expected:
                raise ValueError("顶点变形权重已手动编辑，保留当前版本")
            if any(
                obj.vertex_groups[e.group].name in (_MASKS | controls) for e in obj.data.vertices[i].groups
            ):
                raise ValueError("顶点已有特殊变形或控制组，未切换")
            for key in new:
                group = obj.vertex_groups.get(key)
                if key not in names or not group or group.lock_weight:
                    raise ValueError("变形组已锁定或更换，未切换")
                if expected.get(key) != target.get(key):
                    todo.append((group, i, expected.get(key), target.get(key)))
            changed.add(obj)
    rollback = []
    try:
        for group, i, old, value in todo:
            _write(group, i, value)
            rollback.append((group, i, old))
        for obj in changed:
            obj.data.update()
    except Exception:
        for group, i, old in reversed(rollback):
            _write(group, i, old)
        for obj in changed:
            obj.data.update()
        raise
    return not applied


def inspect_armature(
    arm, meshes, progress=None, *, write=False, reason="", capture=None, seam_plans=None, seams_only=False
):
    """Apply the same checks to existing ARP rigs, without requiring an MMD root."""
    notify = progress or (lambda *_: None)
    notify(0.0, "检查已有变形骨骼与保护区域")
    names = {b.name for b in arm.data.bones if b.use_deform}
    meshes = list(meshes)
    plans, details = [], []
    for number, obj in enumerate(meshes):
        pairs = seam_plans.get(obj, ()) if seam_plans is not None else ()
        clusters = list(_clusters(pairs, len(obj.data.vertices))) if seam_plans is not None else []
        stats, changes, seams = _scan(obj, arm, names, reason, clusters, seams_only)
        details.append(stats)
        if changes:
            plans.append((number, obj, changes, clusters, seams))
        notify(0.75 * (number + 1) / len(meshes), "核对权重总和与邻接一致性")
    before = _summary(details)
    report = before.copy()
    if write:
        report["before"] = {k: v for k, v in before.items() if k != "details"}
    if write and plans:
        label = "统一接缝权重" if seams_only else "修复局部漏绑点与细微权重偏差"
        notify(0.8, label)
        rollback = []
        pending = dict(version=2, arm=[arm.name, arm.data.name], meshes={})
        details = list(details)
        try:
            for number, obj, changes, clusters, seams in plans:
                if capture is not None:
                    patch = dict(signature=_mesh_signature(obj), rows=[])
                    pending["meshes"][obj.name] = patch
                    if seams:
                        patch["seams"] = seams
                        # Even a middle vertex already at the target mean must
                        # remain unchanged before toggling the other members.
                        for cluster in seams:
                            for i in cluster:
                                if i not in changes:
                                    guard = _deform_row(obj, i, names)
                                    patch["rows"].append([i, guard, guard])
                for i, row in changes.items():
                    if capture is not None:
                        original = _deform_row(obj, i, names)
                    old = {g.group: g.weight for g in obj.data.vertices[i].groups}
                    for index, value in row.items():
                        group = obj.vertex_groups[index]
                        _write(group, i, value)
                        rollback.append((group, i, old.get(index)))
                    if capture is not None:
                        patch["rows"].append([i, original, _deform_row(obj, i, names)])
                obj.data.update()
                stats, _, _ = _scan(obj, arm, names, reason, clusters, seams_only)
                resolved = sum(details[number][k] - stats[k] for k in ("unweighted", "unnormalized"))
                if seams:
                    deform = {g.index for g in obj.vertex_groups if g.name in names}
                    for cluster in seams:
                        expected = next(changes[i] for i in cluster if i in changes)
                        if any(_weights(obj.data.vertices[i], deform) != expected for i in cluster):
                            raise RuntimeError("接缝复核失败，已撤销修复")
                    stats["seam_repaired"] = details[number]["seam_repairable"]
                    resolved += stats["seam_repaired"]
                if resolved != len(changes):
                    raise RuntimeError("权重复核失败，已撤销修复")
                stats["repaired"] = resolved
                details[number] = stats
            report.update(_summary(details))
            notify(1.0, "权重检查完成")
            if capture is not None:
                capture.update(pending)
        except Exception:
            for group, i, value in reversed(rollback):
                if value is None:
                    group.remove([i])
                else:
                    group.add([i], value, "REPLACE")
            for _, obj, *_ in plans:
                obj.data.update()
            raise
    else:
        notify(1.0, "权重检查完成")
    return report
