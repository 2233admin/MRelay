# SPDX-License-Identifier: GPL-3.0-only
"""Independent simulation meshes, never replace the render mesh's topology."""

import json
import math

import bmesh
import bpy
from mathutils.kdtree import KDTree

from .backend import Model
from .rig import activate


def skirt_surface(obj, mask):
    """Fit a smooth non-circular surface to the actual weighted skirt."""
    import numpy as np

    xyz = np.array([obj.data.vertices[i].co[:] for i, w in mask.items() if w > 0.18])
    if len(xyz) < 24 or not np.isfinite(xyz).all():
        raise ValueError("裙摆顶点太少")
    low, high = np.percentile(xyz[:, 2], [2, 99])
    if high - low < 0.00001:
        raise ValueError("裙摆高度不足")
    # A single low hem sample can be just the rear points of a tilted skirt.
    # Check coverage across a substantial height before expanding thin slices.
    lo, hi = np.percentile(xyz[:, :2], [3, 97], axis=0)
    span = hi - lo
    center_xy = (lo + hi) * 0.5
    if min(span) < max(high - low, max(span)) * 0.06:
        raise ValueError("裙片过薄，无法确认环形截面")
    lower_half = xyz[xyz[:, 2] <= low + 0.55 * (high - low), :2]
    if len(lower_half) < 8:
        raise ValueError("下摆取样不足")
    relative = (lower_half - center_xy) / span
    angles = np.sort(np.arctan2(relative[:, 1], relative[:, 0]))
    gap = np.diff(angles, append=angles[0] + math.tau).max()
    # Do not bridge a persistent opening into a closed tube. Be more
    # conservative for long skirts, which often have a deliberate slit.
    if gap > math.radians(48 if high - low > span[0] else 75):
        raise ValueError("裙片可能开衩或缺面，跳过封闭代理")
    rows, count = 11, 32
    angles = np.arange(count) * math.tau / count
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    sections = []
    for z in np.linspace(high, low, rows):
        dist = abs(xyz[:, 2] - z)
        nearest = np.partition(dist, 19)[19]
        # A flared hem needs broader support than its narrower waistband.
        coverage = span * (0.22 if z < (low + high) * 0.5 else 0.15)
        for k in range(1, 8):
            sample = xyz[dist <= max(k * 0.115 * (high - low), nearest), :2]
            lower, upper = np.percentile(sample, [3, 97], axis=0)
            if np.all(lower < center_xy - coverage) and np.all(upper > center_xy + coverage):
                break
        else:
            raise ValueError("仅识别到单侧裙片")
        center = (lower + upper) * 0.5
        axes = (upper - lower) * 0.5
        if min(axes) <= (high - low) * 0.014:
            raise ValueError("裙摆截面不完整")
        local = (sample - center) / axes
        radius = np.linalg.norm(local, axis=1)
        cosine = (local / np.maximum(radius[:, None], 1.0e-6)) @ rays.T
        radial = np.array(
            [np.percentile(radius[c > 0.96], 60) if (c > 0.96).sum() >= 3 else 1.0 for c in cosine.T]
        )
        radial = np.clip(radial, 0.72, 1.25)
        radial = (np.roll(radial, 1) + 2 * radial + np.roll(radial, -1)) / 4
        sections.append(np.column_stack((center + rays * axes * radial[:, None], np.full(count, z))))
    cage = np.array(sections)
    for _ in range(2):
        cage[1:-1] = (cage[:-2] + 2 * cage[1:-1] + cage[2:]) / 4
    faces = []
    for row in range(1, rows):
        for j in range(count):
            a = row * count + j
            b = row * count + (j + 1) % count
            faces.extend([(a, b, b - count), (a, b - count, a - count)])
    return cage.reshape(-1, 3).tolist(), faces


def tune_skirt(mod, height, width):
    # Short, flared skirts need stronger shape retention than long narrow fabric.
    stiff = min(1.0, max(0.0, width / max(height, 0.00001) - 0.6))
    st = mod.settings
    st.quality = 8
    st.mass = 0.012
    st.use_dynamic_mesh = True
    st.tension_stiffness = st.compression_stiffness = 32 + 16 * stiff
    st.shear_stiffness = 15 + 12 * stiff
    st.bending_stiffness = 0.75 + 2.75 * stiff
    st.air_damping = 3
    st.effector_weights.gravity = 0.42 - 0.19 * stiff
    mod.collision_settings.distance_min = min(0.005, max(0.001, 0.008 * height))


def support(depth):
    t = min(1.0, max(0.0, (depth - 0.12) / 0.48))
    return (1.0 - t) ** 2


def islands(obj, movable):
    from collections import defaultdict

    links = defaultdict(list)
    touching = set()
    for edge in obj.data.edges:
        a, b = edge.vertices
        if a in movable and b in movable:
            links[a].append(b)
            links[b].append(a)
        elif a in movable:
            touching.add(a)
        elif b in movable:
            touching.add(b)
    left = set(movable)
    while left:
        group = [left.pop()]
        for i in group:
            for j in links[i]:
                if j in left:
                    left.remove(j)
                    group.append(j)
        yield group, not touching.isdisjoint(group)


def anchor_islands(obj, pin, chosen, rigid_limit=48):
    for ids, touches in islands(obj, set(chosen)):
        if not touches and max(pin.weight(i) for i in ids) < 0.98:
            lo, hi = min(obj.data.vertices[i].co.z for i in ids), max(obj.data.vertices[i].co.z for i in ids)
            anchor = (
                ids
                if len(ids) < rigid_limit
                else [i for i in ids if obj.data.vertices[i].co.z >= hi - (hi - lo) * 0.17]
            )
            pin.add(anchor, 1, "REPLACE")


def needs_cage(obj, mask):
    # Very small floating decorations cannot drape independently. A bound
    # support surface lets them follow the skirt instead of dropping away.
    moving = {i for i, w in mask.items() if w > 0.1}
    if len(moving) < 48:
        return False
    top = max(obj.data.vertices[i].co.z for i in moving)
    height = top - min(obj.data.vertices[i].co.z for i in moving)
    loose = [
        ids
        for ids, touches in islands(obj, moving)
        if not touches and max(obj.data.vertices[i].co.z for i in ids) < top - height * 0.14
    ]
    if sum(map(len, loose)) >= max(8, int(len(moving) * 0.01)):
        return True
    # A steeply tilted hem can collapse a short, flared skirt during the
    # first gravity step. Only switch if a closed surface can be fitted.
    import numpy as np

    xyz = np.array([obj.data.vertices[i].co[:] for i in moving])
    lo, hi = np.percentile(xyz, [2, 98], axis=0)
    span = hi - lo
    if span[2] <= 1e-6 or span[0] < 1.35 * span[2]:
        return False
    hem = xyz[xyz[:, 2] <= lo[2] + 0.115 * span[2], :2]
    return len(hem) >= 8 and bool(np.any(np.ptp(hem, axis=0) < 0.35 * span[:2]))


def extract(obj, mask, simplify):
    faces = [list(p.vertices) for p in obj.data.polygons if all(i in mask for i in p.vertices)]
    if not faces:
        raise ValueError("没有完整的布料面")
    used = sorted(set(i for f in faces for i in f))
    lookup = {old: new for new, old in enumerate(used)}
    bm = bmesh.new()
    try:
        verts = [bm.verts.new(obj.data.vertices[i].co) for i in used]
        for f in faces:
            try:
                bm.faces.new([verts[lookup[i]] for i in f])
            except ValueError:
                continue
        if simplify:
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0002)
            bmesh.ops.dissolve_limit(
                bm, angle_limit=0.065, verts=list(bm.verts), edges=list(bm.edges), delimit={"NORMAL"}
            )
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.verts.index_update()
        return [tuple(v.co) for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces]
    finally:
        bm.free()


def proxy(root, obj, kind, mask, record=None):
    if not mask:
        raise ValueError("未识别到对应权重")
    coords, faces = (
        skirt_surface(obj, mask) if kind == "skirt" and record is None else extract(obj, mask, not record)
    )
    if not faces:
        raise ValueError("没有可绑定面")
    arm = Model(root).armature()
    name = "MR • " + kind
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(coords, [], faces)
    mesh.update()
    proxy = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(proxy)
    proxy["mr_owner"] = root
    proxy["mr_proxy"] = kind
    if kind == "skirt" and record is None:
        proxy["mr_fitted_skirt"] = True
    proxy.hide_render = True
    proxy.display_type = "WIRE"
    proxy.matrix_world = obj.matrix_world
    proxy.parent = root
    proxy.matrix_parent_inverse = root.matrix_world.inverted_safe()
    mask_group = obj.vertex_groups.new(name=name + " • Mask")
    deform = None
    try:
        for i, w in mask.items():
            mask_group.add([i], w, "REPLACE")
        tree = KDTree(len(mask))
        for i in mask:
            tree.insert(obj.data.vertices[i].co, i)
        tree.balance()
        groups = {
            g.index: proxy.vertex_groups.new(name=g.name)
            for g in obj.vertex_groups
            if g.name in arm.data.bones
        }
        pin = proxy.vertex_groups.new(name="MR • Pin")
        high = max(p[2] for p in coords)
        height = max(0.0001, high - min(p[2] for p in coords))
        pins = set(record["pins"]) if record else set()
        anchors = {index: rid for rid, index, _ in record["anchors"]} if record else {}
        rigid = {o.get("mr_rigid_index"): o for o in Model(root).rigidBodies()} if anchors else {}
        for j, co in enumerate(coords):
            _, i, _ = tree.find(co)
            for g in obj.data.vertices[i].groups:
                if g.group in groups:
                    groups[g.group].add([j], g.weight, "REPLACE")
            fixed = (i in pins or i in anchors) if record else (high - co[2]) <= height * 0.13
            weight = (
                1.0
                if fixed
                else (support((high - co[2]) / height) if kind == "skirt" and not record else 0.0)
            )
            if weight or (not record and kind != "skirt"):
                pin.add([j], weight, "REPLACE")
        if not record and kind != "skirt":
            # Each independent hair/ribbon patch needs its own attachment.
            # Preserve authored PMX pins, even for an intentionally free body.
            anchor_islands(proxy, pin, range(len(coords)), rigid_limit=4)
        skin = proxy.modifiers.new("Follow • Rig", "ARMATURE")
        skin.object = arm
        for i, rid in anchors.items():
            if i not in mask or rid not in rigid:
                continue
            indices = [v.index for v in mesh.vertices if (v.co - obj.data.vertices[i].co).length < 0.00001]
            if not indices:
                continue
            hook = proxy.modifiers.new("Anchor • " + str(i), "HOOK")
            hook.object = rigid[rid]
            hook.matrix_inverse = hook.object.matrix_world.inverted_safe() @ proxy.matrix_world
            hook.vertex_indices_set(indices)
        cloth = proxy.modifiers.new("MRelay • Cloth", "CLOTH")
        st = cloth.settings
        st.vertex_group_mass = pin.name
        st.quality = 7
        st.mass = 0.04
        st.bending_stiffness = 0.4
        cloth.collision_settings.distance_min = 0.003
        if not record and kind == "skirt":
            tune_skirt(cloth, height, max(p[0] for p in coords) - min(p[0] for p in coords))
        if record:
            st.mass = max(0.001, record["mass"] / max(1, len(coords)))
            st.quality = max(3, min(20, record["iterations"][1]))
            st.air_damping = max(0, min(10, record["config"][1] * 10))
            st.tension_stiffness = max(0.1, record["stiffness"][0] * 30)
            st.bending_stiffness = max(0.01, record["stiffness"][1] * 4)
            st.use_pressure = bool(record["config"][4] and record["shape"] == 0)
            if st.use_pressure:
                st.uniform_pressure_force = record["config"][4]
            if record["shape"] == 1:
                st.bending_stiffness = 0.01
                st.shear_stiffness = 0.01
            cloth.collision_settings.distance_min = max(0.001, min(0.03, record["margin"] * 0.08))
        activate(obj)
        deform = obj.modifiers.new(name + " • Surface", "SURFACE_DEFORM")
        deform.target = proxy
        deform.vertex_group = mask_group.name
        deform.use_sparse_bind = True
        bpy.context.view_layer.update()
        result = bpy.ops.object.surfacedeform_bind(modifier=deform.name)
        if "FINISHED" not in result or not deform.is_bound:
            raise ValueError("表面绑定失败")
        proxy.hide_set(True)
        return proxy
    except Exception:
        if deform:
            obj.modifiers.remove(deform)
        obj.vertex_groups.remove(mask_group)
        bpy.data.objects.remove(proxy, do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        raise


def apply(root, obj, opts, notes, recognition, *, strict=False):
    from .convert import PARTS

    part = recognition.kind
    bound = set()
    occupied = set()
    for rec in json.loads(root.get("mr_pmx21", "{}")).get("soft", []) if opts["soft"] else ():
        mask = {i: 1.0 for p in obj.data.polygons if p.material_index == rec["material"] for i in p.vertices}
        try:
            if rec["shape"] == 1:
                notes.append("绳状软体使用低弯曲阻力网格近似")
            proxy(root, obj, rec["name"] or "Soft", mask, rec)
            occupied.update(mask)
            if recognition.extra.get(obj, set()).intersection(mask):
                bound.add("skirt")
            bound.update(
                part(g.name)
                for g in obj.vertex_groups
                if part(g.name) in PARTS
                and any(
                    w.group == g.index and w.weight > 0.2 for i in mask for w in obj.data.vertices[i].groups
                )
            )
        except (RuntimeError, ValueError) as exc:
            if strict and mask:
                raise ValueError("软体 " + rec["name"] + " 建立失败 • " + str(exc)) from exc
            notes.append("软体 " + rec["name"] + " • " + str(exc))
    for key in PARTS:
        automatic = key == "skirt" and opts[key] == "CLOTH"
        if opts[key] != "PROXY" and not automatic:
            continue
        mask = {i: w for i, w in recognition.mask(obj, key).items() if i not in occupied}
        if not mask or (automatic and not needs_cage(obj, mask)):
            continue
        try:
            proxy(root, obj, key, mask)
            if automatic:
                notes.append("检测到悬空裙片或高低下摆，改用贴合裙面的代理布料")
            bound.add(key)
            occupied.update(mask)
        except (RuntimeError, ValueError) as exc:
            if strict and not automatic:
                raise ValueError(key + " 代理建立失败 • " + str(exc)) from exc
            fallback = "尝试直接布料" if automatic else "保留原绑定"
            notes.append(key + " 代理未建立，" + fallback + " • " + str(exc))
    return bound


def diagnose(root):
    """Inspect the current model without seeking, baking or changing selection."""
    from .physics_audit import inspect_model

    report = inspect_model(root)
    if "mr_kawaii" in root:
        report["blockers"] = [*report["blockers"], "请先在动画页撤下 Kawaii 轨道"]
        report["can_rebuild"] = False
    return report


def require_rebuild_safe(root):
    """Call before removing any generated objects or cleaning rigid bodies."""
    report = diagnose(root)
    if not report["can_rebuild"]:
        raise ValueError("已保留现有物理设置。" + "、".join(report["blockers"]))
