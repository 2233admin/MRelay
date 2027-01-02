# SPDX-License-Identifier: GPL-3.0-only
import re
import unicodedata

import bpy

from .backend import Model
from .rig import activate

PARTS = {
    "skirt": r"スカート|裙|skirt|ドレス|ひらひら|(?<![a-z])(?:qun|qunbai|qunzi)(?![a-z])",
    "ribbon": r"リボン|ribbon|マント|披风|披風|飘带|飄帶|絲帶|丝带|cape|ネクタイ|necktie|领带|領帶",
    "hair": r"髪|髮|发(?!光|射|动机)|辫|辮|呆毛|鬓|鬢|刘海|瀏海|ヘア|ツイン|(?:サイド|ロング|ツー)テール|おさげ|ポニ|[アあ][ホほ]毛|もみあげ|モミアゲ|三つ編|触角毛|ハネ毛|(?<![a-z])(?:mawei|liuhai|toufa|houfa|bianzi)(?![a-z])|hair|ahoge|side[ _-]?(?:burn|lock)|bangs?|fringe|braid|(?:twin|pig|pony)[ _-]?tail|머리카락|앞머리|옆머리",
    "bust": r"胸(?!飾|饰|骨|椎|鎧|甲|元|板|腔|アクセ)|breast(?![ ._-]?(?:plate|bone))|bust(?!er)|おっぱい|乳房|가슴",
}


def part(name):
    name = unicodedata.normalize("NFKC", name)
    return next((key for key, pat in PARTS.items() if re.search(pat, name, re.I)), "other")


def material(obj, kind):
    for i, src in enumerate(list(obj.data.materials)):
        if not src:
            continue
        mat = bpy.data.materials.new(src.name + " • " + kind)
        mat["mr_original"] = src
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        # Only rebuild this fresh material. Default node names are localized.
        nodes.clear()
        output = nodes.new("ShaderNodeOutputMaterial")
        output.location = (330, 150)
        shader = nodes.new("ShaderNodeBsdfToon" if kind == "TOON" else "ShaderNodeBsdfPrincipled")
        shader.location = (-30, 150)
        links.new(shader.outputs[0], output.inputs["Surface"])
        if kind == "TOON":
            shader.inputs["Size"].default_value = 0.8
            shader.inputs["Smooth"].default_value = 0.04
        color = shader.inputs["Color" if kind == "TOON" else "Base Color"]
        color.default_value = src.diffuse_color
        if src.node_tree:
            images = [
                n
                for n in src.node_tree.nodes
                if n.type == "TEX_IMAGE"
                and n.image
                and not any(k in n.name.lower() for k in ("toon", "sphere"))
            ]
            if images:
                tex = nodes.new("ShaderNodeTexImage")
                tex.location = (-410, 150)
                tex.image = images[0].image
                links.new(tex.outputs["Color"], color)
                if kind == "PBR":
                    links.new(tex.outputs["Alpha"], shader.inputs["Alpha"])
        obj.data.materials[i] = mat


def reweight(obj, arm, kind, notes):
    # Work on a mesh copy. Keep the original groups and mesh on a hidden backup.
    saved = obj.copy()
    saved.name = "MR • Original weights"
    bpy.context.collection.objects.link(saved)
    saved.parent = None
    saved.hide_viewport = saved.hide_render = True
    obj["mr_weights"] = saved
    obj.data = obj.data.copy()
    activate(obj)
    arm.hide_set(False)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    try:
        for group in obj.vertex_groups:
            if arm.data.bones.get(group.name):
                group.remove(list(range(len(obj.data.vertices))))
        bpy.ops.object.parent_set(type="ARMATURE_AUTO" if kind == "AUTO" else "ARMATURE_ENVELOPE")
        indices = {g.index for g in obj.vertex_groups if arm.data.bones.get(g.name)}

        def covered(v):
            return any(g.group in indices and g.weight > 0.0001 for g in v.groups)

        if not indices or any(
            covered(src) and not covered(dst) for src, dst in zip(saved.data.vertices, obj.data.vertices)
        ):
            raise ValueError("没有可用权重")
    except Exception:
        obj.data = saved.data.copy()
        notes.append("自动绑定失败，已恢复原始权重")


def cloth(obj, parts, notes, recognition, reuse=None):
    free = {}
    region = {}
    for key in sorted(parts):
        for i, w in recognition.mask(obj, key).items():
            if w > 0.1 and w > free.get(i, 0):
                free[i] = w
                region[i] = key
    chosen = list(free)
    if not chosen or (len(chosen) > 0.9 * len(obj.data.vertices) and not recognition.extra.get(obj)):
        notes.append("布料范围不明确，已跳过")
        return False
    bounds = {}
    for key in set(region.values()):
        z = [obj.data.vertices[i].co.z for i in chosen if region[i] == key]
        bounds[key] = (max(z), max(0.001, max(z) - min(z)))
    from .physics import support, tune_skirt

    pin = obj.vertex_groups.new(name="MR • Pin")
    pin.add(list(range(len(obj.data.vertices))), 1, "REPLACE")
    for i in chosen:
        top, span = bounds[region[i]]
        depth = (top - obj.data.vertices[i].co.z) / span
        hold = support(depth) if region[i] == "skirt" else min(1, max(0, 1.5 - depth * 10))
        pin.add([i], max(1 - min(free[i], 1), hold), "REPLACE")
    # Separate ornaments and disconnected panels must have their own support.
    from .physics import anchor_islands

    anchor_islands(obj, pin, chosen)
    if reuse:
        mod, name = reuse
        mod.name = name
        mod.show_viewport = True
    else:
        mod = obj.modifiers.new("MRelay • Cloth", "CLOTH")
        if not mod:
            obj.vertex_groups.remove(pin)
            raise ValueError("网格已有其他布料修改器，无法添加直接布料")
    mod.settings.vertex_group_mass = pin.name
    mod.settings.quality = 6
    mod.settings.mass = 0.22
    mod.settings.use_dynamic_mesh = True
    mod.collision_settings.distance_min = 0.003
    mod.collision_settings.use_self_collision = False
    if "skirt" in bounds:
        x = [obj.data.vertices[i].co.x for i in chosen if region[i] == "skirt"]
        tune_skirt(mod, bounds["skirt"][1], max(x) - min(x))
    return set(bounds)


def collisions(root, arm, mapped):
    for name, b in mapped.items():
        if not name.startswith(("thigh", "shin")):
            continue
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8)
        proxy = bpy.context.object
        proxy.name = "MR • Collision " + name
        proxy.location = (0, 0, 0)
        proxy.rotation_euler = (0, 0, 0)
        proxy["mr_owner"] = root
        proxy["mr_collision"] = True
        proxy.display_type = "WIRE"
        proxy.hide_render = True
        follow = proxy.constraints.new("COPY_TRANSFORMS")
        follow.target = arm
        follow.subtarget = b.name
        follow.head_tail = 0.5
        follow.mix_mode = "BEFORE_FULL"
        r = b.length * (0.117 if name.startswith("thigh") else 0.091)
        proxy.scale = (r, b.length * 0.51, r)
        proxy.modifiers.new("MRelay • Collision", "COLLISION")
        proxy.collision.thickness_outer = max(0.001, min(0.005, r * 0.05))
        proxy.collision.thickness_inner = proxy.collision.thickness_outer
        proxy.hide_set(True)


def configure(root, opts, notes, physics_only=False, *, reuse_cloth=None):
    rig = Model(root)
    arm = rig.armature()
    parts = {k for k in (*PARTS, "other") if opts[k] == "CLOTH"}
    from . import physics

    has_cloth = set()
    meshes = list(rig.meshes())
    for obj in meshes:
        if physics_only:
            pass
        elif opts["weight"] != "KEEP":
            reweight(obj, arm, opts["weight"], notes)
        else:
            from .vendor.core.sdef import FnSDEF

            if FnSDEF.has_sdef_data(obj):
                if bpy.context.preferences.filepaths.use_scripts_auto_execute:
                    FnSDEF.bind(obj, bulk_update=True)
                else:
                    notes.append("SDEF 数据已保留，未启用脚本驱动")
        if not physics_only and opts["material"] != "MMD":
            material(obj, opts["material"])
    from .recognition import Recognition

    bodies = list(rig.rigidBodies())
    recognition = Recognition(arm, meshes, bodies, opts)
    recognition.report(root)
    for obj in meshes:
        taken = physics.apply(root, obj, opts, notes, recognition, strict=physics_only)
        has_cloth.update(taken)
        if parts - taken:
            has_cloth.update(
                cloth(obj, parts - taken, notes, recognition, (reuse_cloth or {}).get(obj)) or ()
            )
    if parts - has_cloth:
        notes.append("未识别的布料部位保留原物理")
    if "skirt" in has_cloth and opts["collision"]:
        collisions(root, arm, recognition.body)
    activate(root)
    from . import dynamics

    springs = dynamics.build(root, arm, meshes, bodies, opts, notes, has_cloth, recognition)
    active = has_cloth | {recognition.kind(name) for name in springs}
    if physics_only:
        # A preset may already request hair/skirt on a character without them.
        # Only reject missing regions that were explicitly changed or active.
        import json

        old = json.loads(root.get("mr_settings", "{}"))
        for key in PARTS:
            if opts[key] in ("PROXY", "CLOTH", "SPRING") and key not in active and old.get(key) != opts[key]:
                raise ValueError("没有可用于所选物理的部位 • " + key)
    for ob in bodies:
        rb = ob.mmd_rigid
        region = recognition.kind(rb.bone)
        if region == "other" and rb.bone not in recognition.blocked:
            region = part(ob.name)
        choice = opts[region]
        if choice == "OFF" or region in has_cloth or rb.bone in springs:
            if "mr_original_type" not in ob:
                ob["mr_original_type"] = rb.type
            rb.type = "0"
        elif choice == "DAMPED" and ob.rigid_body:
            if "mr_damping" not in ob:
                ob["mr_damping"] = [ob.rigid_body.angular_damping, ob.rigid_body.linear_damping]
            ob.rigid_body.angular_damping = 0.85
            ob.rigid_body.linear_damping = 0.65
    if opts["simulate"] and any(o.mmd_rigid.type != "0" for o in bodies):
        dynamics.remember_rigid_ik(root, arm, bodies)
        had_world = bpy.context.scene.rigidbody_world is not None
        rig.build()
        if not physics_only or not had_world:
            bpy.context.scene.rigidbody_world.enabled = True
    if not physics_only and opts["face"] == "MMD":
        rig.morph_slider.bind()
    if hasattr(root, "mrmd_settings"):
        from .studio import tune

        tune(root)
    activate(root)
    return active
