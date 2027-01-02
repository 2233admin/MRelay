# SPDX-License-Identifier: GPL-3.0-only
"""Reversible auxiliary bones for detached long locks and flared skins on MRelay copies."""

import json
import math
import zlib
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Vector

from . import rig
from . import skinning as sk
from .rigid_parts import _stamp, _targets

_TAG = "mr_sway_chains"
_PARENT = {"hair": "頭", "skirt": "下半身"}
_PREFIX = "MRK."


def _ease(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _paths(points, levels, fractions):
    """Fit a regularized path through the centre of each height band."""
    weights = np.exp(-0.5 * ((levels[:, None] - fractions[None, :]) / 0.088) ** 2)
    path = weights.T @ points / np.maximum(1.0e-8, weights.sum(axis=0)[:, None])
    path[1:-1] = 0.25 * path[:-2] + 0.5 * path[1:-1] + 0.25 * path[2:]
    return path


def _rows(ii, t, influence, bones, index, across=None):
    # Interpolate between adjacent chain levels, then around the skirt ring.
    layers = len(bones[0])
    u = np.clip(t * layers - 0.5, 0, layers - 1)
    if across is not None:
        # The top band hands off from the pelvis to the two nearest roots
        # before vertical interpolation begins. Retain the original leg support.
        u = np.clip((t - 0.28) * (layers - 1) / 0.65, 0, layers - 1)
    a = np.floor(u).astype(int)
    b = np.minimum(a + 1, layers - 1)
    m = u - a
    if across is None:
        across = np.zeros(len(ii))
    for row, i in enumerate(ii.tolist()):
        w = {}
        # Continuous interpolation on triangles uses at most three sway
        # bones instead of four, leaving room for original thigh weights.
        c = index[row]
        d = (c + 1) % len(bones)
        r, s = across[row], m[row]
        for col, j, v in (
            (c, a[row], 1.0 - r - s),
            (d, b[row], r + s - 1.0),
            (c, b[row], min(s, 1.0 - r)),
            (d, a[row], min(r, 1.0 - s)),
        ):
            if v > 1.0e-5:
                name = bones[col][j]
                w[name] = w.get(name, 0.0) + float(v)
        if w and influence[row] > 0.00001:
            factor = float(influence[row]) / sum(w.values())
            yield i, {k: v * factor for k, v in w.items()}


def _names(kind, n, size):
    return [[f"MRK.{kind[0].upper()}{chain:02d}.{j:02d}" for j in range(size)] for chain in range(n)]


def _hair(p, eligible, graph):
    # Keep hair cards in one lock together, including duplicated UV seams.
    groups = {-1: [], 0: [], 1: []}
    for ii in sk._islands(len(p), graph):
        if len(ii) < 10 or not eligible[ii].all():
            continue
        x, y, z = p[ii].T
        if (
            z.min() > -0.125
            or z.max() < -0.045
            or np.ptp(z) < 0.12
            or np.median(y) < 0.038
            or y.min() < -0.045
            or np.max(abs(x)) > 0.46
        ):
            continue
        sign = 1 if x.min() > 0.002 else -1 if x.max() < -0.002 else 0
        groups[sign].append(ii)
    # A broad, continuous mass is one chain. Do not split through shared faces.
    paths = []
    pieces = []
    for islands in groups.values():
        if not islands:
            continue
        ii = np.concatenate(islands)
        points = p[ii]
        hi = min(0.087, np.percentile(points[:, 2], 98))
        lo = np.percentile(points[:, 2], 2)
        if hi < -0.014 or hi - lo < 0.14 or len(ii) < 40:
            continue
        t = np.clip((hi - points[:, 2]) / (hi - lo), 0, 1)
        layers = np.linspace(0, 1, 6)
        path = _paths(points, t, layers)
        path[:, 2] = hi - layers * (hi - lo)
        if np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) > 0.23:
            continue
        pieces.append((ii, t))
        paths.append(path)
    names = _names("hair", len(paths), 5)
    rows = {}
    for i, (ii, t) in enumerate(pieces):
        rows.update(_rows(ii, t, 0.94 * _ease(t / 0.33), names, np.full(len(ii), i, dtype=int)))
    return names, paths, rows


def _skirt(p, eligible):
    # Demand coverage of the entire ring. A belt, leg strap or open coat
    # should not acquire a bridge across empty space.
    empty = ([], [], {})
    ii = np.flatnonzero(eligible)
    if len(ii) < 100:
        return empty
    x, y, z = p[ii].T
    low, high = np.percentile(z, [3, 93])
    if high - low < 0.063 or low > -0.06:
        return empty
    center = np.percentile(p[ii, :2], [6, 94], axis=0).mean(axis=0)
    if np.linalg.norm(center) > 0.125:
        return empty
    x, y = (p[ii, :2] - center).T
    radius = np.hypot(x, y)
    angle = np.arctan2(x, -y) % math.tau
    order = np.sort(angle[(radius > 0.055) & (z < high)])
    if len(order) < 60 or np.max(np.diff(order, append=order[0] + math.tau)) > 1.08:
        return empty
    t = np.clip((high - z) / (high - low), 0, 1)
    levels = np.linspace(0, 1, 5)
    size = 10
    paths = []
    for k in range(size):
        theta = k * math.tau / size
        delta = np.arccos(np.clip(np.cos(angle - theta), -1.0, 1.0))
        angular = np.exp(-0.5 * (delta / 0.34) ** 2)
        weights = angular[:, None] * np.exp(-0.5 * ((t[:, None] - levels[None, :]) / 0.22) ** 2)
        if np.min(weights.sum(axis=0)) < 0.15:
            return empty
        r = np.average(np.broadcast_to(radius[:, None], weights.shape), axis=0, weights=weights)
        r[1:-1] = 0.25 * r[:-2] + 0.5 * r[1:-1] + 0.25 * r[2:]
        if r.min() < 0.035 or r.max() > 0.4:
            return empty
        paths.append(
            np.column_stack(
                (
                    center[0] + r * math.sin(theta),
                    center[1] - r * math.cos(theta),
                    high - (high - low) * levels,
                )
            )
        )
    names = _names("skirt", size, 4)
    u = angle * size / math.tau
    frac = u - np.floor(u)
    blend = _ease(t / 0.28) * _ease((radius - 0.043) / 0.053)
    rows = dict(
        _rows(
            ii,
            t * (_ease((radius - 0.043) / 0.053) > 0.99999),
            blend,
            names,
            np.floor(u).astype(int) % size,
            frac,
        )
    )
    return names, paths, rows


@contextmanager
def _editing(arm):
    ctx = bpy.context
    selected = list(ctx.selected_objects)
    active = ctx.view_layer.objects.active
    hidden = arm.hide_get()
    try:
        rig.activate(arm)
        if ctx.active_object != arm or not arm.select_get():
            raise ValueError("无法进入变形骨架")
        if "FINISHED" not in bpy.ops.object.mode_set(mode="EDIT"):
            raise ValueError("无法编辑变形骨架，已保留现有权重")
        try:
            yield arm.data.edit_bones
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
    finally:
        bpy.ops.object.select_all(action="DESELECT")
        arm.hide_set(hidden)
        for obj in selected:
            obj.select_set(True)
        ctx.view_layer.objects.active = active
        ctx.view_layer.update()


def _check(root):
    arm, meshes = _targets(root)
    if (
        not arm
        or not meshes
        or root.get("mr_late_original")
        or bpy.context.mode != "OBJECT"
        or any(
            o.data.users != 1
            or o.library
            or o.data.library
            or o.override_library
            or not o.is_editable
            or not o.data.is_editable
            for o in (arm, *meshes)
        )
        or arm.hide_select
        or arm.hide_viewport
    ):
        raise ValueError("需要可编辑的本地自动绑定副本")
    return arm, meshes


def _remove(arm, items, names):
    # Entering edit mode may fail for a rig excluded from the view layer.
    # Never destroy the verified groups before this operation succeeds.
    if names:
        with _editing(arm) as eb:
            for name in reversed(names):
                if name in eb:
                    eb.remove(eb[name])
    for obj, groups, old in items:
        for parent, values in old.items():
            group = obj.vertex_groups[parent]
            for i, value in values:
                group.add([i], value, "REPLACE")
        for name in reversed(groups):
            vg = obj.vertex_groups.get(name)
            if vg:
                obj.vertex_groups.remove(vg)


def _weights_stamp(obj, names):
    # Group indices may be reordered. Hash by the names in the original plan.
    ids = {obj.vertex_groups[n].index: i for i, n in enumerate(names)}
    rows = [(v.index, ids[g.group], g.weight) for v in obj.data.vertices for g in v.groups if g.group in ids]
    return "%x" % zlib.crc32(np.asarray(sorted(rows), dtype="<f4"))


def _rest_state(arm, names):
    rows = []
    for n in names:
        b = arm.data.bones[n]
        rows.append(
            [
                b.parent.name if b.parent else "",
                b.use_connect,
                b.use_deform,
                [*b.head_local, *b.tail_local, *b.x_axis],
            ]
        )
    return rows


def build(root, kinds=("hair", "skirt")):
    """Return actual deform chains in rig space, no controls on the Rigify armature."""
    arm, meshes = _check(root)
    if _TAG in root:
        raise ValueError("已存在物理骨链，请先恢复")
    if not kinds or set(kinds) - set(_PARENT):
        raise ValueError("需要指定发束或裙摆")
    if sum(len(o.data.vertices) for o in meshes) > 250000:
        raise ValueError("网格过密，已保留原绑定")
    bones = [b for b in arm.data.bones if b.use_deform]
    if (
        not 21 <= len(bones) <= 64
        or any(b.name.startswith(_PREFIX) for b in bones)
        or not all(n in arm.data.bones for n in _PARENT.values())
    ):
        raise ValueError("请使用原有的人形自动绑定副本")
    heads, tails, origin, scale, side, roles = sk._frame(bones)
    co, edges, slices = sk._geometry(arm, meshes)
    xyz = (co - origin) / scale
    if not np.isfinite(xyz).all() or side[0] < 0.95:
        raise ValueError("无法确定角色朝向")
    graph = sk._Surface(xyz, edges)
    labels = np.zeros(len(co), np.uint8)
    sk._fit_islands(
        xyz, np.zeros((len(co), len(bones)), dtype="f"), graph, heads, tails, roles, side, [], {}, labels
    )
    info = {"hair": [], "skirt": []}
    plans = []
    changes = {}
    for kind, parent in _PARENT.items():
        if kind not in kinds:
            continue
        mask = labels == sk.PARTS.index(kind)
        if not mask.any():
            continue
        origin_bone = np.array(arm.data.bones[parent].head_local)
        p = (co - origin_bone) / scale
        chains, paths, rows = _hair(p, mask, graph) if kind == "hair" else _skirt(p, mask)
        if not rows:
            continue
        info[kind] = chains
        for chain, path in zip(chains, paths):
            plans.append((parent, chain, origin_bone + path * scale))
        for i, weights in rows.items():
            changes[i] = (parent, weights)
    if not plans:
        raise ValueError("没有可安全添加链骨的独立发束或环形裙摆")
    names = [n for _, chain, _ in plans for n in chain]
    if any(n in arm.data.bones or any(n in obj.vertex_groups for obj in meshes) for n in names):
        raise ValueError("已有同名骨骼或顶点组，已保留原绑定")
    batches = []
    for obj, start, end in slices:
        names_by_id = {g.index: g.name for g in obj.vertex_groups}
        old = {}
        writes = []
        for i in range(start, end):
            if i not in changes:
                continue
            parent, weights = changes[i]
            v = obj.data.vertices[i - start]
            allowed = {parent, "上半身2"} if parent == "頭" else {parent, "左足", "右足"}
            current = {
                names_by_id[g.group]: g.weight for g in v.groups if names_by_id[g.group] in arm.data.bones
            }
            value = current.get(parent, 0.0)
            if value < 0.5 or set(current) - allowed or obj.vertex_groups[parent].lock_weight:
                raise ValueError("检测到手调或锁定的权重，已保留原绑定")
            # A few central vertices already share both thighs. Keep both
            # supports unchanged and cap only the newly added influences.
            total = sum(weights.values())
            room = 5 - len(current) - int(total < 0.99999)
            if len(weights) > room:
                kept = sorted(weights, key=weights.get, reverse=True)[:room]
                mass = sum(weights[k] for k in kept)
                weights = {k: weights[k] * total / mass for k in kept}
            old.setdefault(parent, []).append((v.index, value))
            writes.append((v.index, parent, value, weights))
        if writes:
            batches.append((obj, old, writes))
    added = []
    items = []
    state = {"chains": info, "meshes": []}
    try:
        with _editing(arm) as eb:
            for parent, chain, path in plans:
                prev = eb[parent]
                for j, name in enumerate(chain):
                    b = eb.new(name)
                    added.append(b.name)
                    if b.name != name:
                        raise ValueError("链骨名称冲突")
                    b.parent = prev
                    b.head = Vector(path[j])
                    b.tail = Vector(path[j + 1])
                    b.use_connect = j > 0
                    b.use_deform = True
                    b.bbone_x = b.bbone_z = b.length * 0.11
                    prev = b
        for obj, old, writes in batches:
            groups = {}
            items.append((obj, groups, old))
            for i, parent, value, weights in writes:
                remain = 1.0 - sum(weights.values())
                if remain > 0.00001:
                    obj.vertex_groups[parent].add([i], value * remain, "REPLACE")
                else:
                    obj.vertex_groups[parent].remove([i])
                for n, w in weights.items():
                    if n not in groups:
                        groups[n] = obj.vertex_groups.new(name=n)
                    groups[n].add([i], float(value * w), "REPLACE")
            state["meshes"].append(
                dict(
                    name=obj.name,
                    stamp=_stamp(obj),
                    groups=list(groups),
                    old=old,
                    weights=_weights_stamp(obj, [*groups, *old]),
                )
            )
        state["bones"] = _rest_state(arm, names)
        root[_TAG] = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
        bpy.context.view_layer.update()
    except Exception:
        _remove(arm, items, added)
        if _TAG in root:
            del root[_TAG]
        raise
    return info


def drape(root, chains, poses, environment):
    """Release residual torso support at the ends of inverted auto-bound locks.

    Delay this optional pass until sampling has established that the character
    actually inverts. Keep the existing binding and snapshot on upright clips.
    """
    from .recognition import _mesh_data

    down = environment.get("gravity")
    hair = chains.get("hair")
    head = poses.get(_PARENT["hair"])
    if down is None or not hair or head is None:
        return False
    axis = head[:, 1] - head[:, 0]
    if not np.any(axis @ down > 0.28 * np.linalg.norm(axis, axis=1)):
        return False
    state = json.loads(root[_TAG])
    if state.get("drape"):
        return False
    if state["chains"].get("hair") != hair:
        raise ValueError("发束链已变化，请先核对绑定")
    arm, items, _ = _checked_state(root)
    segments = {}
    for run in hair:
        top = arm.data.bones[run[0]].head_local.z
        span = top - arm.data.bones[run[-1]].tail_local.z
        if span > 1.0e-6:
            for name in run:
                segments[name] = (top, span)
    writes = []
    for row, (obj, groups, _) in zip(state["meshes"], items):
        dynamic = {obj.vertex_groups[n].index: segments[n] for n in groups if n in segments}
        if not dynamic:
            continue
        coords, _ = _mesh_data(obj, arm)
        parents = {g.index: g.name for g in obj.vertex_groups if g.name in ("頭", "上半身2")}
        for i, _ in row["old"].get("頭", ()):
            weights = {
                g.group: g.weight
                for g in obj.data.vertices[i].groups
                if g.group in dynamic or g.group in parents
            }
            active = dynamic.keys() & weights.keys()
            total = sum(weights[k] for k in active)
            if total < 0.01:
                continue
            top, span = dynamic[next(iter(active))]
            u = float(_ease(((top - coords[i, 2]) / span - 0.37) / 0.4))
            if not u:
                continue
            # Keep the relative blend of adjacent dynamic groups and the
            # original weight sum. No new vertex memberships are introduced.
            released = u * sum(weights[k] for k in weights if k in parents)
            if released <= 0.0:
                continue
            for k, w in weights.items():
                group = obj.vertex_groups[k]
                if group.lock_weight:
                    raise ValueError("发束或身体权重已锁定，已保留原绑定")
                if parents.get(k) == "上半身2":
                    row["old"].setdefault("上半身2", []).append((i, w))
                value = w * (1.0 - u) if k in parents else w * (1.0 + released / total)
                writes.append((group, i, w, value))
                row.setdefault("drape_swap", {}).setdefault(group.name, []).append((i, w))
    if not writes:
        return False
    state["drape"] = True
    state["drape_enabled"] = True
    _commit_drape(root, state, items, writes)
    return True


def _commit_drape(root, state, items, writes):
    # Commit the replacement snapshot only after all memberships have been
    # written. The caller may then safely remove the original auto-binding.
    applied = 0
    try:
        for group, i, _, value in writes:
            group.add([i], value, "REPLACE")
            applied += 1
        for row, (obj, groups, _) in zip(state["meshes"], items):
            row["weights"] = _weights_stamp(obj, [*groups, *row["old"]])
        root[_TAG] = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        for group, i, w, _ in writes[:applied]:
            group.add([i], w, "REPLACE")
        raise


def toggle_drape(root, enabled):
    """Swap tip support between gravity and pre-gravity weights, atomically."""
    if _TAG not in root:
        return False
    state = json.loads(root[_TAG])
    if not state.get("drape") or state.get("drape_enabled", True) == enabled:
        return False
    _, items, _ = _checked_state(root)
    hair = {n for run in state["chains"]["hair"] for n in run}
    writes = []
    for row, (obj, groups, old) in zip(state["meshes"], items):
        allowed = (hair & set(groups)) | ({"頭", "上半身2"} & set(old))
        affected = {i for i, _ in old.get("頭", ())}
        swap = row.get("drape_swap", {})
        for name, values in swap.items():
            if name not in allowed:
                raise ValueError("发束过渡权重记录已变化")
            group = obj.vertex_groups[name]
            reverse = []
            for i, value in values:
                if i not in affected or not 0.0 <= value <= 1.0:
                    raise ValueError("发束过渡权重记录无效")
                current = group.weight(i)
                writes.append((group, i, current, value))
                reverse.append((i, current))
            swap[name] = reverse
    if not writes:
        raise ValueError("未找到发束过渡快照，请先核对回摆轨道")
    state["drape_enabled"] = bool(enabled)
    _commit_drape(root, state, items, writes)
    return True


def _check_usage(root, arm, names):
    """Keep newly authored rig dependencies intact, including muted channels."""
    names = set(names)
    refs = tuple(f'bones["{n}"]' for n in names)
    uid = json.loads(root.get("mr_kawaii", "{}")).get("uid")
    owned = False

    def mentions(path):
        return _PREFIX in path and any(ref in path for ref in refs)

    def check_action(owner, allow_strip=False):
        nonlocal owned
        action = getattr(owner, "action", None)
        if action and allow_strip and uid and action.get("mr_sway_id") == uid:
            if owned:
                raise ValueError("检测到重复的物理轨道，已保留骨链")
            owned = True
        elif action:
            slot = getattr(owner, "action_slot", None)
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in getattr(strip, "channelbags", ()):
                        if slot and bag.slot_handle != slot.handle:
                            continue
                        if any(mentions(c.data_path) for c in bag.fcurves):
                            raise ValueError("物理骨链已用于其他动作，已保留手动关键帧")
        for strip in getattr(owner, "strips", ()):
            check_action(strip, allow_strip)

    def check_constraints(owner):
        for c in owner.constraints:
            if (
                (getattr(c, "target", None) == arm and getattr(c, "subtarget", "") in names)
                or (getattr(c, "pole_target", None) == arm and getattr(c, "pole_subtarget", "") in names)
                or any(t.target == arm and t.subtarget in names for t in getattr(c, "targets", ()))
            ):
                raise ValueError("有约束指向物理骨链，已保留现有绑定")

    # Include references from other rigs, objects, shape keys and other IDs.
    targets = {arm, arm.data}
    users = set(targets)
    for ids in bpy.data.user_map(subset=targets).values():
        users.update(ids)
    for obj in users:
        ad = getattr(obj, "animation_data", None)
        if ad:
            if obj in targets:
                check_action(ad)
                for track in ad.nla_tracks:
                    check_action(track, obj == arm)
            for fc in ad.drivers:
                if (obj in targets and mentions(fc.data_path)) or any(
                    t.id in targets and (t.bone_target in names or mentions(t.data_path))
                    for v in fc.driver.variables
                    for t in v.targets
                ):
                    raise ValueError("物理骨链关联了驱动器，已保留现有绑定")
        if not isinstance(obj, bpy.types.Object):
            continue
        if obj.parent == arm and obj.parent_bone in names:
            raise ValueError("物理骨链上有挂件，已保留父子关系")
        if any(
            getattr(m, "object", None) == arm and getattr(m, "subtarget", "") in names for m in obj.modifiers
        ):
            raise ValueError("有修改器引用物理骨链，已保留现有绑定")
        check_constraints(obj)
        if obj.pose:
            for pb in obj.pose.bones:
                if obj == arm and pb.name in names and (pb.constraints or pb.custom_shape):
                    raise ValueError("物理骨链已有约束或自定义控制器，已保留手动设置")
                check_constraints(pb)


def _checked_state(root):
    arm, meshes = _check(root)
    state = json.loads(root[_TAG])
    names = [n for chains in state["chains"].values() for chain in chains for n in chain]
    names.extend(state.get("plate_bones", ()))
    if not names or any(
        not n.startswith(_PREFIX)
        or n not in arm.data.bones
        or any(c.name not in names for c in arm.data.bones[n].children)
        for n in names
    ):
        raise ValueError("链骨已被修改，保留当前设置")
    rest = state.get("bones", [])
    if len(rest) != len(names) or any(
        a[:3] != b[:3] or not np.allclose(a[3], b[3], rtol=1e-6, atol=1e-6)
        for a, b in zip(rest, _rest_state(arm, names))
    ):
        raise ValueError("物理骨链的朝向、坐标或父子关系已改变，保留手动调整")
    _check_usage(root, arm, names)
    if not state.get("meshes"):
        raise ValueError("缺少权重记录，无法还原链骨")
    items = []
    for row in state["meshes"]:
        obj = next((o for o in meshes if o.name == row["name"]), None)
        if not obj or _stamp(obj) != row["stamp"]:
            raise ValueError("网格已更改，无法还原链骨")
        groups = row["groups"]
        old = row["old"]
        allowed = set(_PARENT.values())
        if state.get("drape"):
            allowed.add("上半身2")
        if state.get("plate_bones"):
            allowed.update(("左足", "右足"))
        if (
            set(groups) - set(names)
            or set(old) - allowed
            or any(not obj.vertex_groups.get(n) or obj.vertex_groups[n].lock_weight for n in [*groups, *old])
            or any(
                not 0 <= i < len(obj.data.vertices) or not 0 <= v <= 1
                for values in old.values()
                for i, v in values
            )
        ):
            raise ValueError("顶点组已改变，无法还原链骨")
        if _weights_stamp(obj, [*groups, *old]) != row.get("weights"):
            raise ValueError("检测到手动修改后的物理权重，已保留当前设置")
        items.append((obj, groups, old))
    return arm, items, names


def verify(root):
    """Read-only preflight. Raise before callers detach animation or remove tracks."""
    if _TAG not in root:
        raise ValueError("未找到自动生成的物理骨链")
    _checked_state(root)
    return True


def restore(root):
    """Restore the recorded parent weights, ignoring any unrelated vertex groups."""
    if _TAG not in root:
        return False
    arm, items, names = _checked_state(root)
    _remove(arm, items, names)
    del root[_TAG]
    return True
