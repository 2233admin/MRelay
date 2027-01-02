# SPDX-License-Identifier: GPL-3.0-only
"""Conservative rest-pose fit of a weighted skirt over the upper thighs."""

import json
from hashlib import blake2b

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import backend, motion
from .mesh_health import _components, _read
from .recognition import Recognition

_TAG = "mr_garment_fit"
_NAME = "MR • 裙摆间隙"


def _result(reason, before=0, after=None, *, inspected=False, applied=False, moved=0, key=""):
    return dict(
        inspected=inspected,
        before=before,
        after=before if after is None else after,
        moved=moved,
        applied=applied,
        reason=reason,
        key=key,
    )


def _guard(obj):
    if not obj or obj.type != "MESH" or obj.mode != "OBJECT" or obj.data.is_editmode:
        return "请在物体模式选择角色网格"
    m = obj.data
    if (
        obj.library
        or obj.override_library
        or m.library
        or not obj.is_editable
        or not m.is_editable
        or m.users - int(m.use_fake_user) != 1
        or len(obj.users_scene) > 1
    ):
        return "仅支持独立可编辑的本地网格"
    keys = m.shape_keys
    if any(g.name.lower().startswith(("mmd_sdef", "mr • qdef")) for g in obj.vertex_groups) or (
        keys and any(k.name.lower().startswith("mmd_sdef") for k in keys.key_blocks)
    ):
        return "SDEF 或 QDEF 特殊蒙皮暂不支持裙摆纠偏"
    if keys and (not keys.use_relative or not keys.is_editable or keys.library):
        return "请使用本地可编辑的相对形态键"
    if (
        obj.rigid_body
        or obj.show_only_shape_key
        or any(mod.type != "ARMATURE" for mod in obj.modifiers)
        or any(k in obj for k in ("mr_proxy", "mr_chain", "mr_collision"))
    ):
        return "请在绑定物理、其他修改器和锁定形态键之前处理"
    return ""


def _coords(points):
    return _read(points, "co", 3, np.float32)


def _triangles(mesh):
    return _read(mesh.loop_triangles, "vertices", 3)


def _stamp(mesh, block):
    digest = blake2b(digest_size=16)
    for values in (_triangles(mesh), _coords(mesh.shape_keys.reference_key.data), _coords(block.data)):
        digest.update(values)
    return digest.hexdigest()


def _record(body):
    if not body or _TAG not in body or body.type != "MESH":
        return None
    try:
        state = json.loads(body[_TAG])
        keys = body.data.shape_keys
        block = keys.key_blocks.get(state["key"]) if keys else None
        if (
            not block
            or state.get("v") != 1
            or type(state.get("basis")) != bool
            or not all(type(state.get(k)) == int for k in ("before", "moved"))
            or not block.name.startswith(_NAME)
            or block == keys.reference_key
            or block.relative_key != keys.reference_key
            or block.vertex_group
            or any(k.relative_key == block for k in keys.key_blocks)
            or state["stamp"] != _stamp(body.data, block)
        ):
            return None
        anim = keys.animation_data
        if anim:
            path = block.path_from_id()
            if anim.nla_tracks or any(c.data_path.startswith(path) for c in anim.drivers):
                return None
            if anim.action:
                from bpy_extras.anim_utils import action_get_channelbag_for_slot

                bag = action_get_channelbag_for_slot(anim.action, anim.action_slot)
                if not bag or any(c.data_path.startswith(path) for c in bag.fcurves):
                    return None
        return state, block
    except (TypeError, ValueError, KeyError):
        return None


def can_undo(body):
    return bool(not _guard(body) and _record(body))


def _bvh(points, tris):
    # Compact the trees to avoid rebuilding every vertex of the face and hair.
    ids, indices = np.unique(tris, return_inverse=True)
    return BVHTree.FromPolygons(points[ids].tolist(), indices.reshape(-1, 3).tolist(), all_triangles=True)


def _surfaces(body, arm):
    """Put the selected garment first. Siblings are read-only collision geometry."""
    root = motion.find_root(arm)
    meshes = [body]
    if root:
        members = list(backend.Model(root).meshes())
        if body not in members:
            raise ValueError("所选网格不属于此角色")
        meshes.extend(o for o in members if o != body and o.data.polygons)
    if sum(len(o.data.vertices) + len(o.data.loop_triangles) for o in meshes) > 650000:
        raise ValueError("角色网格过大，请分层复核裙摆")
    coords, faces = [], []
    offset = 0
    if abs(arm.matrix_world.to_3x3().determinant()) < 1.0e-12:
        raise ValueError("骨架缩放无效")
    inverse = arm.matrix_world.inverted()
    for obj in meshes:
        issue = _guard(obj)
        if issue:
            raise ValueError(obj.name + " · " + issue)
        if (
            obj.parent_type == "BONE"
            or len(obj.modifiers) > 1
            or any(
                m.object != arm or m.vertex_group or m.use_bone_envelopes or not m.use_vertex_groups
                for m in obj.modifiers
            )
        ):
            raise ValueError(obj.name + " 使用其他骨架或特殊变形，请手动复核")
        if obj != body and _TAG in obj:
            raise ValueError("同一角色的其他衣层已有纠偏，请先核对原有修正")
        mesh = obj.data
        keys = mesh.shape_keys
        local = _coords(keys.reference_key.data if keys else mesh.vertices)
        transform = np.asarray(inverse @ obj.matrix_world, dtype=np.float64)
        if not np.isfinite(transform).all() or np.linalg.det(transform[:3, :3]) <= 1.0e-12:
            raise ValueError(obj.name + " 坐标系异常或镜像，请先核对缩放")
        points = local @ transform[:3, :3].T + transform[:3, 3]
        if not np.isfinite(points).all():
            raise ValueError(obj.name + " 网格坐标异常")
        if obj == body:
            base, matrix = local, transform
        coords.append(points)
        faces.append(_triangles(mesh) + offset)
        offset += len(points)
    return meshes, base, matrix, np.concatenate(coords), np.concatenate(faces)


def _regions(body, arm, xyz, tris, meshes=None):
    meshes = meshes or [body]
    root = motion.find_root(arm)
    rigids = list(backend.Model(root).rigidBodies()) if root else []
    rec = Recognition(arm, meshes, rigids, dict(skirt="PROXY", hair="SPRING"))
    mask = rec.mask(body, "skirt")
    if not mask and len(meshes) > 1:
        raise ValueError("所选网格未识别到裙摆，请选中要修正的裙面")
    if not mask or not all(k in rec.body for k in ("thigh.L", "thigh.R", "spine")):
        raise ValueError("没有可靠的裙摆或大腿分区，已保留原模型")
    hip = np.array([rec.body["thigh." + s].head_local[:] for s in "LR"])
    center = hip.mean(axis=0)
    height = float(np.ptp(np.percentile(xyz[:, 2], [0.3, 99.7])))
    span = np.linalg.norm(hip[0] - hip[1])
    if not (0.03 * height < span < 0.2 * height) or height < 1e-6:
        raise ValueError("骨架和网格比例异常")
    # MMD models can bind to an independent deformation bone at each hip.
    leg = {
        b.name
        for b in arm.data.bones
        if b.use_deform and np.min(np.linalg.norm(hip - b.head_local[:], axis=1)) < height * 0.008
    }
    leg.update(rec.body["thigh." + s].name for s in "LR")
    weights = np.zeros((len(xyz), 2))
    skirt = np.zeros(len(xyz), bool)
    slots = []
    offset = material = 0
    for obj in meshes:
        ids = {g.index for g in obj.vertex_groups if g.name in leg}
        pelvis = obj.vertex_groups.get(rec.body["spine"].name)
        for v in obj.data.vertices:
            for g in v.groups:
                if g.group in ids:
                    weights[offset + v.index, 0] += g.weight
                elif pelvis and g.group == pelvis.index:
                    weights[offset + v.index, 1] += g.weight
        indices = mask if obj == body else rec.mask(obj, "skirt")
        if indices:
            skirt[np.asarray(list(indices), dtype=int) + offset] = True
        offset += len(obj.data.vertices)
        slot = _read(obj.data.loop_triangles, "material_index")
        slots.append(slot + material)
        material += int(slot.max(initial=0)) + 1
    local = (xyz - center) / height
    band = (local[:, 2] > -0.18) & (local[:, 2] < 0.055) & (np.linalg.norm(local[:, :2], axis=1) < 0.17)
    mat = np.concatenate(slots)
    leg_surface = band & ~skirt & (weights[:, 0] > 0.35)
    # Count unique weighted vertices in each slot, without relying on names.
    rows = np.column_stack((np.repeat(mat, 3), tris.ravel()))
    slots, counts = np.unique(np.unique(rows[leg_surface[rows[:, 1]]], axis=0)[:, 0], return_counts=True)
    slots = slots[counts >= 12]
    if not len(slots):
        raise ValueError("未找到有足够大腿权重的内层表面")
    # A detached belt or accessory may share both pelvis weights and material
    # with the trousers. Require actual connectivity to a leg-weighted patch.
    components = _components(len(xyz), np.concatenate((tris[:, :2], tris[:, 1:])))
    support = np.bincount(components[leg_surface], minlength=len(xyz))
    inner = band & ~skirt & (weights.sum(axis=1) > 0.75) & (support[components] >= 5)
    movable = skirt & band
    movable[len(body.data.vertices) :] = False
    outside = np.flatnonzero(movable[tris].all(axis=1))
    inside = np.flatnonzero(inner[tris].all(axis=1) & np.isin(mat, slots))
    if not len(outside) or not len(inside):
        raise ValueError("未找到可比较的裙摆和上腿区域")
    return outside, inside, center, height, movable


def _piercings(points, cloth, inner, tree, height):
    """Require both triangle interiors to cross. Ignore coincident trim and tangency."""
    raw = tree.overlap(_bvh(points, cloth))
    if not raw:
        return []
    if len(raw) > 10000:
        raise ValueError("重叠面过多，请先检查模型拓扑")
    i, j = np.asarray(raw).T
    a, b = points[cloth[j]], points[inner[i]]

    def cuts(p, q):
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        d = ((p - q[:, :1]) * n[:, None, :]).sum(axis=2)
        tol = np.linalg.norm(n, axis=1) * height * 1.0e-6
        return (d.min(axis=1) < -tol) & (d.max(axis=1) > tol)

    keep = cuts(a, b) & cuts(b, a)
    return sorted(zip(j[keep], i[keep]))


def _fit(points, tris, regions, pairs):
    outside, inside, center, height, movable = regions
    if len(pairs) > 250:
        raise ValueError("相交区域过多，请手动复核裙摆")
    # Require locally outward-facing inner triangles. Every displacement is
    # seeded by an actual intersection, never by visible skin or a low hem.
    hits = np.array(pairs, dtype=np.int32)
    cloth = points[tris[outside[hits[:, 0]]]]
    inner = points[tris[inside[hits[:, 1]]]]
    normal = np.cross(inner[:, 1] - inner[:, 0], inner[:, 2] - inner[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-16)
    radial = (inner.mean(axis=1) - center)[:, :2]
    if np.any((normal[:, :2] * radial).sum(axis=1) < 0.18 * np.linalg.norm(radial, axis=1)):
        raise ValueError("内层表面朝向不明确，请手动复核")
    signed = ((cloth - inner[:, :1]) * normal[:, None, :]).sum(axis=2)
    depth = height * 0.001 - signed.min(axis=1)
    if depth.max() > 0.008 * height:
        raise ValueError("所需偏移过大，保留原有裙型")
    seeds = cloth[np.arange(len(hits)), signed.argmin(axis=1)]
    # A compact spatial kernel moves UV twins together without welding seams.
    ids = np.flatnonzero(movable)
    offsets = np.zeros_like(points)
    for start in range(0, len(ids), 1024):
        batch = ids[start : start + 1024]
        radius = np.linalg.norm(points[batch, None] - seeds, axis=2) / (height * 0.036)
        u = np.maximum(1.0 - radius, 0.0)
        influence = depth * (u * u * (3.0 - 2.0 * u))
        direction = influence**2 @ normal
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-16)
        offsets[batch] = direction * influence.max(axis=1, keepdims=True)
    # A nearby ornament can have the same weights. Only propagate along
    # actual skirt edges reachable from a contact inside the local patch.
    candidates = np.linalg.norm(offsets, axis=1) > height * 1.0e-7
    patch = tris[outside]
    adjacent = {}
    for tri in patch[candidates[patch].any(axis=1)]:
        for i in tri:
            if candidates[i]:
                adjacent.setdefault(i, set()).update(j for j in tri if candidates[j])
    todo = list(set(tris[outside[hits[:, 0]]].ravel()) & adjacent.keys())
    touched = np.zeros(len(points), dtype=bool)
    touched[todo] = True
    for i in todo:
        for j in adjacent[i]:
            if not touched[j]:
                touched[j] = True
                todo.append(j)
    offsets[~touched] = 0.0
    return points + offsets


def _verify(original, fitted, tris, height, inside=None):
    moved = np.linalg.norm(fitted - original, axis=1) > 0.0
    if not moved.any() or moved.sum() > 600:
        raise ValueError("局部调整范围不可靠")
    tree = KDTree(len(original))
    for i, co in enumerate(original):
        tree.insert(co, i)
    tree.balance()
    for i in np.flatnonzero(moved):
        for _, j, _ in tree.find_range(original[i], height * 1.0e-6):
            if i != j and np.linalg.norm(fitted[i] - fitted[j]) > height * 1.0e-6:
                raise ValueError("局部调整可能拆开原有接缝，已保留原状")
    affected = moved[tris].any(axis=1)
    patch = tris[affected]

    def edges(x):
        p = x[patch]
        return np.roll(p, -1, axis=1) - p

    a, b = edges(original), edges(fitted)
    na, nb = np.cross(a[:, 0], a[:, 1]), np.cross(b[:, 0], b[:, 1])
    ratio = np.linalg.norm(b, axis=2) / np.maximum(1e-12, np.linalg.norm(a, axis=2))
    if ((na * nb).sum(axis=1) <= 0).any() or ratio.min() < 0.70 or ratio.max() > 1.30:
        raise ValueError("局部变形过大，保留原有裙褶")
    # No new contacts with a lining, trim or other layers are accepted.
    lo = np.minimum(original[patch].min(axis=(0, 1)), fitted[patch].min(axis=(0, 1)))
    hi = np.maximum(original[patch].max(axis=(0, 1)), fitted[patch].max(axis=(0, 1)))
    nearby = ((original[tris].max(axis=1) >= lo) & (original[tris].min(axis=1) <= hi)).all(axis=1)
    region = tris[nearby]
    if len(region) * len(patch) > 5000000:
        raise ValueError("局部衣层过密，已保留原状")

    def contacts(x):
        return {
            (i, j)
            for i, j in _bvh(x, patch).overlap(_bvh(x, region))
            if not set(patch[i]).intersection(region[j])
        }

    if contacts(fitted) - contacts(original):
        raise ValueError("调整可能碰到其他衣层，已保留原状")
    # The final pose alone misses a complete pass through a thin outer layer.
    # Only the inner surface that was already intersecting may be crossed.
    if inside is not None:
        # A crossing can slide across the one-ring of the same lining
        # while the vertex exits. Never exempt a disconnected outer shell.
        ring = np.zeros(len(original), dtype=bool)
        ring[tris[inside]] = True
        nearby[ring[tris].any(axis=1)] = False
        stationary = tris[nearby & ~affected]
        if len(stationary):
            barrier = _bvh(original, stationary)
            for i in np.flatnonzero(moved):
                delta = fitted[i] - original[i]
                dist = float(np.linalg.norm(delta))
                hit = barrier.ray_cast(original[i], delta / dist, dist)
                if hit[0] is not None:
                    raise ValueError("修正路径会穿过其他衣层，已保留原状")
            initial = set(_bvh(original, patch).overlap(barrier))
            for alpha in (0.25, 0.5, 0.75):
                mid = original + (fitted - original) * alpha
                added = set(_bvh(mid, patch).overlap(barrier)) - initial
                if any(not set(patch[i]).intersection(stationary[j]) for i, j in added):
                    raise ValueError("修正中间状态可能穿过其他衣层，已保留原状")
    return int(moved.sum())


def _check_shapes(meshes, points, fitted, height):
    """Do not create an additive correction through an existing local morph."""
    moved = np.any(points != fitted, axis=1)
    lo = np.minimum(points[moved], fitted[moved]).min(axis=0) - 0.002 * height
    hi = np.maximum(points[moved], fitted[moved]).max(axis=0) + 0.002 * height
    offset = 0
    for obj in meshes:
        xyz = points[offset : offset + len(obj.data.vertices)]
        offset += len(xyz)
        keys = obj.data.shape_keys
        if not keys:
            continue
        close = ((xyz >= lo) & (xyz <= hi)).all(axis=1)
        if not close.any():
            continue
        base = _coords(keys.reference_key.data)[close]
        if any(
            not np.array_equal(_coords(k.data)[close], base)
            for k in keys.key_blocks
            if k != keys.reference_key
        ):
            raise ValueError("局部已有其他形态键变形，已保留原状")


def _run(body, arm, write):
    reason = _guard(body)
    if reason:
        return _result(reason)
    if not arm or arm.type != "ARMATURE" or any(m.object != arm for m in body.modifiers):
        return _result("请核对原始变形骨架")
    record = _record(body)
    if _TAG in body and not record:
        return _result("原纠偏形态键或网格已修改，请手动复核")
    mesh = body.data
    keys = mesh.shape_keys
    try:
        meshes, base, matrix, points, tris = _surfaces(body, arm)
        regions = _regions(body, arm, points, tris, meshes)
        outside, inside, _, height, _ = regions
        if len(outside) * len(inside) > 10000000:
            raise ValueError("裙面与上腿区域过密，请手动复核")
        inner = _bvh(points, tris[inside])

        def overlaps(x):
            return _piercings(x, tris[outside], tris[inside], inner, height)

        pairs = overlaps(points)
    except ValueError as exc:
        return _result(str(exc))
    count = len(pairs)
    if record:
        state, key = record
        value = 0.0 if key.mute else key.value
        adjusted = points.copy()
        adjusted[: len(base)] += (_coords(key.data) - base) @ matrix[:3, :3].T * value
        try:
            after = len(overlaps(adjusted))
        except ValueError as exc:
            return _result(str(exc), count, key=key.name)
        return _result(
            "已有裙摆纠偏，可调节形态键或撤回",
            count,
            after,
            inspected=True,
            moved=state["moved"],
            key=key.name,
        )
    if not count:
        return _result("未检出裙摆与上腿内层相交，保留原有开口", inspected=True)
    if not write:
        return _result(f"静止裙摆与上腿内层相交 {count} 对三角面", count, inspected=True)
    try:
        fitted = _fit(points, tris, regions, pairs)
        delta = fitted[: len(base)] - points[: len(base)]
        output = (base + delta @ np.linalg.inv(matrix[:3, :3]).T).astype(np.float32)
        fitted[: len(base)] = output @ matrix[:3, :3].T + matrix[:3, 3]
        if overlaps(fitted):
            raise ValueError("无法在小幅调整内消除相交，已保留原状")
        contacts = np.unique(inside[[p[1] for p in pairs]])
        moved = _verify(points, fitted, tris, height, contacts)
        _check_shapes(meshes, points, fitted, height)
    except ValueError as exc:
        return _result(str(exc), count, inspected=True)
    index = body.active_shape_key_index
    basis = block = None
    try:
        if not keys:
            basis = body.shape_key_add(name="Basis", from_mix=False)
        block = body.shape_key_add(name=_NAME, from_mix=False)
        block.data.foreach_set("co", output.ravel())
        block.value = 1.0
        mesh.update()
        if not np.array_equal(output, _coords(block.data)):
            raise RuntimeError("写入裙摆形态键失败")
        body[_TAG] = json.dumps(
            dict(v=1, key=block.name, basis=bool(basis), moved=moved, before=count, stamp=_stamp(mesh, block))
        )
        return _result(
            f"已修正 {count} 对相交三角面，可调节或撤回",
            count,
            0,
            inspected=True,
            moved=moved,
            applied=True,
            key=block.name,
        )
    except Exception:
        if block:
            body.shape_key_remove(block)
        if basis:
            body.shape_key_remove(basis)
        raise
    finally:
        body.active_shape_key_index = index


def inspect(body, arm):
    return _run(body, arm, False)


def repair(body, arm):
    return _run(body, arm, True)


def undo(body):
    reason = _guard(body)
    if reason:
        return _result(reason)
    record = _record(body)
    if not record:
        return _result("未找到未修改的裙摆纠偏形态键")
    state, block = record
    keys = body.data.shape_keys
    previous = body.active_shape_key
    remove_basis = state["basis"] and len(keys.key_blocks) == 2 and not keys.animation_data
    if previous == block:
        previous = keys.reference_key
    body.shape_key_remove(block)
    if remove_basis:
        body.shape_key_remove(keys.reference_key)
    elif previous:
        body.active_shape_key_index = keys.key_blocks.find(previous.name)
    del body[_TAG]
    body.data.update()
    return _result("已撤回裙摆纠偏", 0, state["before"], applied=True, inspected=True, moved=state["moved"])
