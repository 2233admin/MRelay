# SPDX-License-Identifier: GPL-3.0-only
"""Conservative facial expression outliers. No mode changes, key creation or welding."""

import json
import re
import unicodedata
from hashlib import blake2b

import bpy
import numpy as np

from .mesh_health import _read
from .rig import map_body

_PATCH = "mr_morph_patch"
_FACE = re.compile(
    r"まばたき|瞬き|笑い|ウィンク(?:2)?(?:右|左)?|ウインク(?:2)?(?:右|左)?|困る|真面目|にこり|"
    r"怒り|びっくり|じと目|にやり|口角上げ|口角下げ|瞳小|あ|い|う|え|お|"
    r"眨眼[左右]?|[左右]?闭眼|张嘴|微笑|"
    r"(?:eyeblink|blink|wink|eyesclosed|browdown|browinnerup|browouterup|"
    r"mouthsmile|mouthfrown|mouthopen|jawopen|smile|frown)(?:left|right|l|r)?"
)


def has_patch(arm):
    return bool(arm and _PATCH in arm)


def _coords(block):
    return _read(block.data, "co", 3, np.float32)


def _fingerprint(*arrays):
    h = blake2b(digest_size=16)
    for array in arrays:
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def _metadata(arm):
    from .motion import find_root

    root = find_root(arm)
    if not root or getattr(root, "mmd_type", "") != "ROOT":
        return {}, set()
    meta = root.mmd_root
    cats = {v.name: v.category for v in meta.vertex_morphs}
    excluded = {
        item.name for group in meta.group_morphs for item in group.data if item.morph_type == "vertex_morphs"
    }
    for field in ("group_morphs", "bone_morphs", "material_morphs", "uv_morphs"):
        excluded.update(v.name for v in getattr(meta, field, ()))
    return cats, excluded


def _editable(owner):
    return bool(owner and owner.is_editable and not owner.library and not owner.override_library)


def _owned(obj, arm):
    if not obj or obj.type != "MESH" or obj.parent_type == "BONE":
        return False
    owners = {m.object for m in obj.modifiers if m.type == "ARMATURE" and m.object}
    return owners == {arm} if owners else obj.find_armature() == arm


def _safe_keys(obj, meta):
    data = obj.data
    keys = data.shape_keys
    if (
        not keys
        or not keys.use_relative
        or data.is_editmode
        or obj.mode != "OBJECT"
        or not all(map(_editable, (obj, data, keys)))
        or obj.hide_select
    ):
        return {}
    if data.users > 1 and any(o != obj and o.type == "MESH" and o.data == data for o in bpy.data.objects):
        return {}
    anim = keys.animation_data
    if anim and (anim.action or anim.nla_tracks):
        return {}
    cats, excluded = meta
    excluded = excluded.copy()
    excluded.update(k.relative_key.name for k in keys.key_blocks if k.relative_key)
    # Any driver on the key itself or a local driver reading it prevents edits.
    if anim:
        for curve in anim.drivers:
            targets = [t for var in curve.driver.variables for t in var.targets if t.id == keys]
            paths = [curve.data_path] + [t.data_path for t in targets]
            for k in keys.key_blocks:
                if any(path.startswith(k.path_from_id()) for path in paths):
                    excluded.add(k.name)
    allowed = {}
    for k in keys.key_blocks:
        name = re.sub("[ ._-]", "", unicodedata.normalize("NFKC", k.name).casefold())
        if (
            k == keys.reference_key
            or k.relative_key != keys.reference_key
            or k.name in excluded
            or k.mute
            or k.vertex_group
            or getattr(k, "lock_shape", False)
            or k.name.startswith("_")
            or not _FACE.fullmatch(name)
        ):
            continue
        if k.name in cats and cats[k.name] not in ("MOUTH", "EYE", "EYEBROW"):
            continue
        allowed[k.name] = k
    return allowed


def _scan(obj, arm, head, body, keys):
    data = obj.data
    base = _coords(data.shape_keys.reference_key)
    if len(base) < 12 or not len(data.edges) or not np.isfinite(base).all():
        return
    transform = np.asarray(arm.matrix_world.inverted_safe() @ obj.matrix_world)
    xyz = base @ transform[:3, :3].T + transform[:3, 3]
    low, top = np.percentile(xyz[:, 2], [0.3, 99.7])
    height = top - low
    if height <= 1.0e-6 or not 0.68 < (head.head_local.z - low) / height < 1.02:
        return
    rel = (xyz - np.asarray(head.head_local[:])) / height
    near = (np.linalg.norm(rel, axis=1) < 0.23) & (rel[:, 2] > -0.085)
    far = (rel[:, 2] < -0.26) & (np.linalg.norm(rel, axis=1) > 0.32)
    if not far.any():
        return
    head_names = {head.name}
    head_names.update(
        b.name
        for b in head.children_recursive
        if re.search("目|眼|瞳|眉|口|唇|顎|eye|jaw|mouth|brow", b.name, re.I)
    )
    limbs = {
        b.name
        for role, b in body.items()
        if role.startswith(("upper_arm.", "hand.", "forearm.", "thigh.", "shin.", "foot.", "toe."))
        or role in ("spine", "spine.001")
    }
    # Semi-standard PMX rigs keep the IK chain unweighted and deform via D bones.
    limbs.update(
        b.name
        for b in arm.data.bones
        if re.fullmatch(r"[左右](?:(?:足|足首|ひざ|膝)D|足先EX)", unicodedata.normalize("NFKC", b.name), re.I)
    )
    if not limbs:
        return
    groups = {
        g.index: 0 if g.name in head_names else 1
        for g in obj.vertex_groups
        if g.name in head_names or g.name in limbs
    }
    weights = np.zeros((len(base), 2), dtype=np.float32)
    for v in data.vertices:
        for g in v.groups:
            if g.group in groups:
                weights[v.index, groups[g.group]] += g.weight
    near &= weights[:, 0] > 0.5
    far &= (weights[:, 1] > 0.8) & (weights[:, 0] < 0.01)
    if not far.any():
        return
    edges = _read(data.edges, "vertices", 2)
    src, dst = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    count = lambda values: np.bincount(src, weights=values[dst], minlength=len(base))
    degree = np.bincount(src, minlength=len(base))
    trusted = far & (degree >= 2) & (count(far) >= 0.66 * degree)
    if not trusted.any():
        return
    scale = max(float(np.linalg.norm(np.ptp(base, axis=0))), 1.0e-8)
    for name, key in keys.items():
        current = _coords(key)
        if current.shape != base.shape or not np.isfinite(current).all():
            continue
        delta = np.linalg.norm(current - base, axis=1) / scale
        moved = delta > 1.0e-7
        hits = np.flatnonzero(moved & trusted)
        if not 0 < len(hits) <= 3:
            continue
        main = moved & near
        # Require a contiguous facial patch and no other moving body parts.
        # Never trim a separate moving island or a second intentional gesture.
        if (
            main.sum() < max(8, 8 * len(hits))
            or moved.sum() != main.sum() + len(hits)
            or (delta[hits] < 1.0e-5).any()
            or (delta[hits] > 0.12).any()
        ):
            continue
        affected = count(moved)
        if (affected[hits] > 0).any() or (main & (affected > 0)).sum() < 0.8 * main.sum():
            continue
        labels = sorted(
            {
                obj.vertex_groups[g.group].name
                for i in hits
                for g in data.vertices[int(i)].groups
                if groups.get(g.group) == 1 and g.weight > 0.2
            }
        )
        yield dict(
            mesh=obj.name,
            key=name,
            count=len(hits),
            vertices=hits.tolist(),
            region="、".join(labels[:3]) or "远离头部的身体区域",
            face_vertices=int(main.sum()),
            max_distance=round(float(delta[hits].max()), 7),
        )


def inspect(arm, meshes):
    """Read-only diagnostics. All indices refer to the original mesh and key."""
    details = []
    tips = []
    warnings = []
    checked = 0
    body = map_body(arm) if arm and arm.type == "ARMATURE" else {}
    head = body.get("spine.006")
    if head:
        meta = _metadata(arm)
        for obj in dict.fromkeys(meshes):
            if not _owned(obj, arm):
                continue
            keys = _safe_keys(obj, meta)
            if keys:
                checked += len(keys)
                details.extend(_scan(obj, arm, head, body, keys))
    count = sum(r["count"] for r in details)
    if count:
        summary = f"表情检查 · {len(details)} 个键有 {count} 个疑似误动点"
        warnings = [
            f"{r['mesh']} 的「{r['key']}」带动{r['region']}附近 {r['count']} 个孤立点" for r in details[:6]
        ]
        tips.append("逐个预览这些表情。确认后可仅将误动点恢复到相对基准，保留原表情键。")
    elif not checked:
        summary = "表情检查 · 缺少可靠头骨或可独立检查的面部键"
    else:
        summary = f"表情检查 · {checked} 个候选键，未发现高置信误动点"
    if count or not checked:
        tips.append("仅检查有头部和身体权重证据的常见表情。组合、依赖、驱动及特殊键不自动修复。")
    return dict(
        summary=summary, warnings=warnings, tips=tips, details=details, repairable=count, checked=checked
    )


def _topology(data):
    return _fingerprint(
        _read(data.edges, "vertices", 2),
        _read(data.loops, "vertex_index"),
        _read(data.polygons, "loop_start"),
    )


def _make_patch(arm, meshes):
    report = inspect(arm, meshes.values())
    if not report["repairable"]:
        raise ValueError("没有可安全修复的表情误动点")
    rows = []
    for item in report["details"]:
        obj = meshes[item["mesh"]]
        keys = obj.data.shape_keys
        block = keys.key_blocks[item["key"]]
        points = _coords(block)
        ref = _coords(block.relative_key)
        indices = item["vertices"]
        row = dict(
            mesh=obj.name,
            data=obj.data.name,
            key=block.name,
            base=block.relative_key.name,
            topology=_topology(obj.data),
            basis=_fingerprint(ref),
            indices=indices,
            original=points[indices].tolist(),
            before=_fingerprint(points),
        )
        points[indices] = ref[indices]
        row["after"] = _fingerprint(points)
        rows.append(row)
    return dict(version=1, applied=False, rows=rows)


def toggle(arm, meshes):
    """All-or-nothing sparse coordinate updates. Refuse stale patches in either direction."""
    if not _editable(arm) or arm.mode != "OBJECT":
        raise ValueError("请在物体模式选择可编辑的角色")
    objects = {o.name: o for o in meshes if o and o.type == "MESH"}
    existing = has_patch(arm)
    if existing:
        patch = json.loads(arm[_PATCH])
    else:
        patch = _make_patch(arm, objects)
    if patch.get("version") != 1 or not patch.get("rows") or type(patch.get("applied")) != bool:
        raise ValueError("表情修复记录无法核对，已停止")
    undo = patch["applied"]
    if existing and not undo:
        # Recheck anatomical evidence after edits to skin weights or rest bones.
        current = {(r["mesh"], r["key"]): r["vertices"] for r in inspect(arm, objects.values())["details"]}
        if any(current.get((r["mesh"], r["key"])) != r["indices"] for r in patch["rows"]):
            raise ValueError("原误动点不再满足安全修复条件，已保留后续编辑")
    meta = _metadata(arm)
    writes = []
    seen = set()
    for row in patch["rows"]:
        obj = objects.get(row["mesh"])
        if not _owned(obj, arm) or obj.data.name != row["data"] or _topology(obj.data) != row["topology"]:
            raise ValueError("网格已变化，保留后续编辑")
        key = _safe_keys(obj, meta).get(row["key"])
        if not key or key.relative_key.name != row["base"] or (obj.name, key.name) in seen:
            raise ValueError("表情键或其依赖已变化，保留后续编辑")
        seen.add((obj.name, key.name))
        values = _coords(key)
        ref = _coords(key.relative_key)
        if _fingerprint(ref) != row["basis"] or _fingerprint(values) != row["after" if undo else "before"]:
            raise ValueError("表情或基准已编辑，保留后续修改")
        ids = row["indices"]
        if (
            not 1 <= len(ids) <= 3
            or len(set(ids)) != len(ids)
            or any(type(i) != int or not 0 <= i < len(values) for i in ids)
        ):
            raise ValueError("误动点索引无效，已停止")
        old = values[ids].copy()
        original = np.asarray(row["original"], dtype=np.float32)
        if original.shape != old.shape or not np.isfinite(original).all():
            raise ValueError("表情修复记录无效，已停止")
        values[ids] = original if undo else ref[ids]
        expected = row["before" if undo else "after"]
        if _fingerprint(values) != expected:
            raise ValueError("修复记录与当前表情不一致，已停止")
        writes.append((obj, key, ids, old, values[ids].copy(), expected))
    patch["applied"] = not undo
    encoded = json.dumps(patch, ensure_ascii=False, allow_nan=False)
    touched = []
    try:
        for obj, key, ids, old, new, expected in writes:
            touched.append((obj, key, ids, old))
            for i, co in zip(ids, new):
                key.data[i].co = co
            obj.data.update()
            if _fingerprint(_coords(key)) != expected:
                raise ValueError("表情坐标回读校验失败")
        arm[_PATCH] = encoded
    except Exception:
        for obj, key, ids, old in reversed(touched):
            for i, co in zip(ids, old):
                key.data[i].co = co
            obj.data.update()
        raise
    return ("已恢复原始表情" if undo else "已修复表情孤立误动点") + f" · {sum(len(r[2]) for r in writes)} 点"
