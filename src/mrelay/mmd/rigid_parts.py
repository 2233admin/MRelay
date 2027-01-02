# SPDX-License-Identifier: GPL-3.0-only
"""Detached hard-surface attachments on freshly generated upright human skins."""

import math
import re
import zlib

import numpy as np

from . import skinning as sk
from .backend import Model


def _targets(root):
    if not root or not root.get("mr_autobind"):
        return None, []
    model = Model(root)
    arm = model.armature()
    meshes = list(model.meshes())
    count = int(root.get("mr_late_count", 0))
    if count:
        copies = [root.get("mr_late_mesh_%d" % i) for i in range(count)]
        source = [root.get("mr_late_src_%d" % i) for i in range(count)]
        if (
            not all(copies)
            or not all(source)
            or set(copies) != set(meshes)
            or {o.data for o in copies} & {s.data for s in source}
        ):
            return None, []
    elif not str(root.get("mr_source", "")).lower().endswith((".obj", ".fbx", ".glb", ".gltf")):
        return None, []
    if not arm or not meshes or any(o.find_armature() != arm for o in meshes):
        return None, []
    return arm, meshes


def _stamp(obj):
    data = obj.data
    edges = np.empty((len(data.edges), 2), np.int32)
    data.edges.foreach_get("vertices", edges.ravel())
    points = np.empty((len(data.vertices), 3), np.float32)
    data.vertices.foreach_get("co", points.ravel())
    return "%x" % zlib.crc32(points, zlib.crc32(edges))


def indices(root, report, state="corrected"):
    """Resolve saved local vertex IDs only on the same rest geometry."""
    _, meshes = _targets(root)
    out = {}
    for obj in meshes:
        rows = [
            r
            for r in report.get("details", ())
            if r.get("mesh") == obj.name and (state is None or r.get("state") == state)
        ]
        if not rows:
            continue
        stamp = _stamp(obj)
        ii = {
            i
            for row in rows
            if row.get("stamp") == stamp
            for i in row.get("vertices", ())
            if type(i) is int and 0 <= i < len(obj.data.vertices)
        }
        if ii:
            out[obj] = sorted(ii)
    return out


def _facets(xyz, tri, weld):
    """Sharp and coplanar edge fractions after virtual UV seam welding."""
    a, b, c = xyz[tri].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normal, axis=1)
    if np.any(lengths < 1e-11):
        return
    normal /= lengths[:, None]
    edges = np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
    _, inverse, counts = np.unique(
        np.sort(weld[edges], axis=1), axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse.ravel())
    end = np.cumsum(counts)[counts == 2]
    cosine = np.sum(normal[order[end - 2] % len(tri)] * normal[order[end - 1] % len(tri)], axis=1)
    sharp = int((cosine < 0.60).sum())
    flat = int((cosine > 0.997).sum())
    total = len(counts)
    if sharp < 6 or sharp < total * 0.12 or flat < total * 0.15:
        return
    return edges, sharp / total, flat / total, float((counts != 2).mean()), int((counts > 2).sum())


def _trial(xyz, edges, weights, owner, tests):
    """Test maximum edge strain and displacement relative to the unmodified fit."""
    i, j = edges.T
    rest = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    worst = shift = 0.0
    for key, pivot, axis, angle, joints in tests:
        fraction = weights[:, joints].sum(axis=1)
        delta = fraction - float(owner in joints)
        if np.max(np.abs(delta)) < 1e-5:
            continue
        p = xyz - pivot
        motion = np.cross(axis, p) * math.sin(angle) + (np.outer(p @ axis, axis) - p) * (
            1.0 - math.cos(angle)
        )
        shift = max(shift, float(np.max(np.linalg.norm(motion, axis=1) * np.abs(delta))))
        moved = xyz + motion * fraction[:, None]
        error = np.abs(np.linalg.norm(moved[i] - moved[j], axis=1) - rest)
        worst = max(worst, float((error / np.maximum(rest, 0.003)).max()))
    return worst, shift


def _geometry(obj, start, xyz, islands):
    data = obj.data
    data.calc_loop_triangles()
    tri = np.empty((len(data.loop_triangles), 3), np.int32)
    data.loop_triangles.foreach_get("vertices", tri.ravel())
    if not len(tri):
        return
    order = np.argsort(tri[:, 0])
    offsets = np.searchsorted(tri[order, 0], np.arange(len(data.vertices) + 1))
    for ids, part in islands:
        ii = ids - start
        cuts = [order[a:b] for a, b in zip(offsets[ii], offsets[ii + 1]) if b > a]
        if not cuts:
            continue
        faces = np.concatenate(cuts)
        chunk = tri[faces]
        if len(chunk) < 10 or not np.array_equal(np.unique(chunk), ii):
            continue
        patch = xyz[ids]
        center = patch.mean(axis=0)
        s = np.linalg.svd(patch - center, compute_uv=False)
        thickness = float(s[-1] / max(s[0], 1.0e-8))
        if thickness < 0.075:
            continue
        _, weld = np.unique(np.rint(patch * 1e5).astype(np.int64), axis=0, return_inverse=True)
        facets = _facets(patch, np.searchsorted(ii, chunk), weld.ravel())
        if facets is None:
            continue
        edges, sharp, flat, opened, broken = facets
        # Explicit soft labels only veto. Never confer rigidity from a name.
        mids = {data.loop_triangles[int(j)].material_index for j in faces}
        mats = [obj.material_slots[m].material for m in mids if m < len(obj.material_slots)]
        names = " ".join([obj.name] + [m.name for m in mats if m])
        soft = re.search(
            r"hair|skirt|cloth|ribbon|dress|lash|bangs|braid|finger|sleeve|glove|"
            r"髪|发丝|头发|裙|睫|丝带|衣服|袖|手指|スカート|手袋",
            names,
            re.I,
        )
        yield dict(
            obj=obj,
            ii=ii,
            part=part,
            p=patch,
            center=center,
            span=np.ptp(patch, axis=0),
            thickness=thickness,
            edges=edges,
            sharp=sharp,
            flat=flat,
            opened=opened,
            broken=broken,
            soft=bool(soft),
        )


def _mirror(row, rows):
    c = row["center"]
    # A large repeated trim has too many interchangeable matches to treat
    # symmetry as independent evidence. Also bound the pairwise search.
    if abs(c[0]) < 0.025 or len(rows) > 128:
        return False
    for other in rows:
        if (
            len(other["ii"]) != len(row["ii"])
            or other["part"] != row["part"]
            or abs(row["sharp"] - other["sharp"]) > 0.035
        ):
            continue
        if (
            np.linalg.norm(other["center"] - c * [-1, 1, 1]) < 0.011
            and np.linalg.norm(other["span"] - row["span"]) < 0.012
        ):
            return True
    return False


def _review(row, paired, roles, bones, weights, owner, tests, heads, tails):
    part = row["part"]
    if row["soft"] or part in ("skirt", "hair", "head"):
        return "保留裙片、发片或软质附件", 0.0
    if row["broken"]:
        return "多面共边，形状不可靠", 0.0
    if np.linalg.norm(row["span"]) < 0.018:
        return "微小部件，无法可靠区分关节细节", 0.0
    compact = row["thickness"] > 0.23
    closed = not row["opened"]
    # A single smooth closed cuff is not enough. Require angular structure,
    # or independently matching left/right bevels and few open edges.
    solid = closed and compact and row["sharp"] > 0.19 and row["flat"] > 0.21
    paired_plate = paired and row["opened"] < 0.17 and compact and row["sharp"] > 0.135 and row["flat"] > 0.18
    if not (solid or paired_plate):
        return "薄片或开放边较多，硬质证据不足", 0.0
    role = sk._role(bones[owner].name)
    if role.startswith(("hand", "toe", "foot", "thumb", "f_", "palm")) or role in ("頭", "首"):
        return "手脚末端或头颈，保留关节活动", 0.0
    for sign in (".L", ".R"):
        wrist = roles["hand" + sign]
        direction = sk._unit(tails[wrist] - heads[wrist])
        if np.any(
            ((row["p"] - heads[wrist]) @ direction > -0.012)
            & (np.linalg.norm(row["p"] - heads[wrist], axis=1) < 0.125)
        ):
            return "接近手腕或指节，保留关节活动", 0.0
    if weights[:, owner].min() < 0.56 or weights[:, owner].mean() < 0.82:
        return "权重跨关节，跟随骨不唯一", 0.0
    if np.ptp(weights[:, owner]) < 0.0001 and weights[:, owner].min() > 0.99999:
        return "", 0.0
    strain, shift = _trial(row["p"], row["edges"], weights, owner, tests)
    if shift > 0.020:
        return "试姿后可能脱离邻近表面", strain
    if strain < 0.025:
        return "试姿未见明显软变形", strain
    return "", strain


def _assign(obj, indices, groups, weights, owner=None):
    for j, g in enumerate(groups):
        if not g or not np.any(weights[:, j] > 0):
            continue
        if owner is None:
            g.remove(indices)
            for i, value in zip(indices, weights[:, j]):
                if value > 0:
                    g.add([i], float(value), "REPLACE")
        elif j == owner:
            g.add(indices, 1.0, "REPLACE")
        else:
            g.remove(indices)
    obj.data.update()


def apply(root, *, before=None, accept=None):
    """Narrow post-pass for new automatic skins. Never run on imported weights."""
    report = dict(
        summary="没有可安全调整的独立硬质部件",
        checked=0,
        candidates=0,
        corrected=0,
        vertices=0,
        review=0,
        details=[],
        tips=[],
    )
    arm, meshes = _targets(root)
    if not arm or sum(len(m.data.vertices) for m in meshes) > 350000:
        report["summary"] = "非新建人形绑定或网格过大，保留当前权重"
        return report
    bones = [b for b in arm.data.bones if b.use_deform]
    if not 12 <= len(bones) <= 64:
        return report
    heads, tails, origin, scale, side, roles = sk._frame(bones)
    if not all(n in roles for n in ("上半身", "上半身2", "頭", "thigh.L", "thigh.R", "hand.L", "hand.R")):
        return report
    co, edges, slices = sk._geometry(arm, meshes)
    xyz = (co - origin) / scale
    if not np.isfinite(xyz).all():
        return report
    surface = sk._Surface(xyz, edges)
    labels = np.zeros(len(xyz), np.uint8)
    sk._fit_islands(
        xyz, np.zeros((len(xyz), len(bones)), np.float32), surface, heads, tails, roles, side, [], {}, labels
    )
    islands = sk._islands(len(xyz), surface)
    by_obj = {}
    ends = np.array([end for _, _, end in slices])
    for ids in islands:
        if not 8 <= len(ids) <= 1500:
            continue
        part = sk.PARTS[labels[ids[0]]]
        if part in ("head", "hair") or np.max(xyz[ids, 2]) > heads[roles["頭"], 2]:
            continue
        j = np.searchsorted(ends, ids.min(), side="right")
        obj, start, end = slices[j]
        if ids.max() >= end or np.linalg.norm(np.ptp(xyz[ids], axis=0)) > 0.26:
            continue
        report["checked"] += 1
        by_obj.setdefault(obj, []).append((np.sort(ids), part))
    rows = []
    for obj, start, _ in slices:
        if obj in by_obj:
            rows.extend(_geometry(obj, start, xyz, by_obj[obj]))
    tests = sk._poses(bones, heads, tails, roles, side)
    lookup = {b.name: j for j, b in enumerate(bones)}
    for name in ("上半身", "上半身2"):
        j = roles[name]
        chain = [j] + [lookup[b.name] for b in bones[j].children_recursive if b.name in lookup]
        tests.append((name, heads[j], side, math.radians(22), chain))
    plans = []
    stamps = {}
    matches = {}
    for row in rows:
        matches.setdefault((row["part"], len(row["ii"])), []).append(row)
    for row in rows:
        obj = row["obj"]
        ii = row["ii"].tolist()
        groups = [obj.vertex_groups.get(b.name) for b in bones]
        lut = {g.index: j for j, g in enumerate(groups) if g}
        weights = np.zeros((len(ii), len(bones)), np.float32)
        for k, i in enumerate(ii):
            for g in obj.data.vertices[i].groups:
                if g.group in lut:
                    weights[k, lut[g.group]] = g.weight
        if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-4):
            continue
        owner = int(np.argmax(weights.mean(axis=0)))
        paired = _mirror(row, matches[row["part"], len(ii)])
        reason, strain = _review(row, paired, roles, bones, weights, owner, tests, heads, tails)
        if (
            obj.library
            or obj.data.library
            or obj.data.users != 1
            or obj.mode != "OBJECT"
            or any(g and g.lock_weight and weights[:, j].max() > 0 for j, g in enumerate(groups))
        ):
            reason = "共享网格或权重受保护"
        if not reason and obj.data.shape_keys:
            keys = obj.data.shape_keys
            if any(
                (k.data[i].co - keys.reference_key.data[i].co).length > 1e-7
                for k in keys.key_blocks[1:]
                for i in ii
            ):
                reason = "已有形态键控制该部件"
        if obj not in stamps:
            stamps[obj] = _stamp(obj)
        state = "review" if reason else ("corrected" if strain else "rigid")
        detail = dict(
            mesh=obj.name,
            vertices=ii,
            count=len(ii),
            stamp=stamps[obj],
            bone=bones[owner].name,
            state=state,
            reason=reason or "立体硬边且跟随骨明确",
            strain=round(strain, 5),
            part=row["part"],
            paired=paired,
            dominant=round(float(weights[:, owner].mean()), 4),
        )
        report["details"].append(detail)
        report["candidates"] += 1
        if reason:
            report["review"] += 1
        elif strain:
            plans.append((obj, ii, groups, weights, owner))
    done = []
    if plans and before is not None:
        before()
    rejected = False
    try:
        for obj, ii, groups, w, j in plans:
            done.append((obj, ii, groups, w))
            _assign(obj, ii, groups, w, j)
            report["corrected"] += 1
            report["vertices"] += len(ii)
        if done and accept is not None:
            rejected = not accept()
    except Exception:
        for saved in reversed(done):
            _assign(*saved)
        raise
    if rejected:
        for saved in reversed(done):
            _assign(*saved)
        reason = "试姿复核未通过，已恢复原权重"
        for row in report["details"]:
            if row["state"] == "corrected":
                row.update(state="review", reason=reason)
        report["review"] += report["corrected"]
        report.update(corrected=0, vertices=0, reason=reason, summary=reason)
        report["tips"].append("请核对关节弯曲时的衣物接触与硬质部件跟随。")
        return report
    if report["candidates"]:
        report["summary"] = (
            f"硬质跟随 {report['corrected']} 件 · {report['vertices']} 点 · 保留待查 {report['review']} 件"
        )
    if report["review"]:
        report["tips"].append("薄片、跨关节和疑似衣物的部件保留原权重，可定位后试动复查。")
    return report
