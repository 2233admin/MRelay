# SPDX-License-Identifier: GPL-3.0-only
"""Read-only MRelay physics inventory and rebuild preflight."""

from collections import Counter

import bpy

from .backend import Model


def shared_world(scene):
    """A duplicated scene can share an unlinked rigid-body collection."""
    world = scene.rigidbody_world
    if not world:
        return False
    groups = {g for g in (world.collection, world.constraints) if g}
    if not groups:
        return False
    for other in bpy.data.scenes:
        if other == scene:
            continue
        other_world = other.rigidbody_world
        if other_world and groups.intersection((other_world.collection, other_world.constraints)):
            return True
        if not groups.isdisjoint(other.collection.children_recursive):
            return True
    return False


def inspect_model(root):
    scene = bpy.context.scene
    model = Model(root)
    meshes = set(model.meshes())
    generated = {
        o
        for o in scene.objects
        if o.get("mr_owner") == root and any(k in o for k in ("mr_proxy", "mr_chain", "mr_collision"))
    }
    proxies = {o for o in generated if "mr_proxy" in o}
    colliders = {o for o in generated if "mr_collision" in o}
    chains = {o for o in generated if "mr_chain" in o}
    attached = set()
    blockers, warnings = [], []
    tips = []
    missing_pins = Counter()
    disabled = Counter()
    cloth = springs = baked = 0

    def cache_check(cache):
        nonlocal baked
        if cache.is_baked:
            baked += 1
            blockers.append("已有烘焙缓存，请先在副本中解除烘焙")
        elif cache.use_external:
            blockers.append("模拟使用外部缓存，请在副本中检查缓存设置")

    world = scene.rigidbody_world
    bodies = set(model.rigidBodies())
    arm = model.armature()
    paused = bool(world and root.mmd_root.is_built and not world.enabled)
    if paused:
        warnings.append("刚体世界已暂停")
        tips.append("保留当前暂停状态，需要检查刚体运动时在独立副本中试播。")
    from .seam_weld import active as has_weld

    if any(has_weld(obj) for obj in meshes):
        blockers.append("请先在对应网格撤回接缝连接，再调整布料或物理")
    primary = {root, arm} | meshes
    if root.get("mr_rig"):
        primary.add(root["mr_rig"])
    if any(obj.library or obj.override_library or not obj.is_editable for obj in primary):
        blockers.append("角色有链接或只读对象，请先建立本地副本")
    if any(
        obj.data and (obj.data.library or obj.data.users - int(obj.data.use_fake_user) > 1)
        for obj in meshes | {arm}
    ):
        blockers.append("网格或骨架数据被共享，请先创建独立副本")
    if len(bpy.data.scenes) > 1:
        members = primary | generated | bodies | set(model.joints()) | set(model.temporaryObjects())
        if any(not members.isdisjoint(other.objects) for other in bpy.data.scenes if other != scene):
            blockers.append("角色或物理物体被多个场景共用，请先创建独立副本")
        groups = {c for c in bpy.data.collections if c.get("mr_collision_owner") == root}
        if groups and any(
            not groups.isdisjoint(s.collection.children_recursive) for s in bpy.data.scenes if s != scene
        ):
            blockers.append("碰撞集合被多个场景共用")
    if world and (root.mmd_root.is_built or bodies):
        cache_check(world.point_cache)
        if shared_world(scene):
            blockers.append("刚体集合被多个场景共用，已阻止重建")
    for obj in sorted(meshes | generated, key=lambda o: o.name):
        for mod in obj.modifiers:
            if mod.type == "SURFACE_DEFORM" and mod.target in proxies:
                if not mod.vertex_group.startswith("MR • "):
                    blockers.append("其他表面变形修改器正在使用该角色的代理")
                if mod.is_bound and mod.vertex_group in obj.vertex_groups:
                    attached.add(mod.target)
                if not mod.show_viewport or mod.strength <= 0.0:
                    disabled[mod.target.get("mr_proxy", "other")] += 1
                    warnings.append("代理表面变形未启用或强度为零")
                continue
            if mod.type not in {"CLOTH", "SOFT_BODY"}:
                continue
            managed = mod.type == "CLOTH" and mod.name.startswith("MRelay • Cloth")
            if obj not in generated and not managed:
                continue
            cache_check(mod.point_cache)
            region = obj.get("mr_proxy") or obj.get("mr_region") or "other"
            if mod.type == "CLOTH":
                cloth += 1
                pin = mod.settings.vertex_group_mass
                if obj in meshes and not pin.startswith("MR • Pin"):
                    blockers.append("存在同名布料修改器或自定义固定组")
                if not pin or pin not in obj.vertex_groups:
                    warnings.append("布料缺少固定组")
                    missing_pins[region] += 1
                elif obj.get("mr_fitted_skirt"):
                    group_id = obj.vertex_groups[pin].index
                    if not any(
                        g.group == group_id and g.weight >= 0.95 for v in obj.data.vertices for g in v.groups
                    ):
                        warnings.append("裙摆代理没有牢固的固定点")
                        missing_pins[region] += 1
                if mod.collision_settings.use_collision:
                    group = mod.collision_settings.collection
                    if not group or group.get("mr_collision_owner") != root:
                        warnings.append("布料没有独立碰撞集合")
                    elif any(o not in colliders for o in group.all_objects):
                        warnings.append("碰撞集合中有其他角色或场景物体")
            elif obj in chains:
                springs += 1
                if not mod.settings.use_goal or mod.settings.vertex_group_goal not in obj.vertex_groups:
                    warnings.append("弹簧链缺少目标固定组")
                    missing_pins[region] += 1
                group = mod.settings.collision_collection
                if not group or group.get("mr_collision_owner") != root:
                    warnings.append("弹簧没有独立碰撞集合")
            if not mod.show_viewport:
                warnings.append("部分物理修改器已在视图中关闭")
                disabled[region] += 1
    if disabled:
        tips.append("检查修改器视图开关和表面变形强度，有意关闭的部件不必重建。")
    if missing_pins:
        tips.append(
            f"有 {sum(missing_pins.values())} 处固定组异常，请先核对发根或裙腰权重，保留其他物理设置。"
        )
    if proxies - attached:
        warnings.append("存在未成功绑定的代理")
    if springs < len(chains):
        warnings.append("部分弹簧链缺少模拟修改器")
    if cloth and root.mrmd_settings.collision and not colliders:
        warnings.append("开启了碰撞，但未建立身体碰撞体")
    contacts = sum(o.get("mr_contact_remaining", 0) for o in colliders)
    if contacts:
        warnings.append("裙摆代理与腿部碰撞体间隙不足")
        tips.append(f"有 {contacts} 个采样点与腿部间隙不足，请复核碰撞体范围和初始裙型。")

    blockers = list(dict.fromkeys(blockers))
    warnings = list(dict.fromkeys(blockers + warnings))
    return {
        "cloth": cloth,
        "proxies": len(proxies),
        "springs": springs,
        "spring_regions": dict(Counter(o.get("mr_region", "other") for o in chains)),
        "proxy_regions": dict(Counter(o.get("mr_proxy", "other") for o in proxies)),
        "missing_pins": dict(missing_pins),
        "disabled_regions": dict(disabled),
        "paused": paused,
        "tips": tips,
        "colliders": len(colliders),
        "baked": baked,
        "adjusted_colliders": sum("mr_contact_samples" in o for o in colliders),
        "contact_risks": contacts,
        "warnings": warnings,
        "blockers": blockers,
        "can_rebuild": not blockers,
        "summary": f"布料 {cloth}，代理 {len(proxies)}，弹簧链 {springs}，碰撞体 {len(colliders)}"
        + ("。" + warnings[0] if warnings else ""),
    }
