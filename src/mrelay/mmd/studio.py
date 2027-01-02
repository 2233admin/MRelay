# SPDX-License-Identifier: GPL-3.0-only
import json
import traceback

import bpy

from . import convert, face, motion, native, physics, retarget, rig, workflow
from .backend import Model

PHYS = ["skirt", "hair", "bust", "ribbon", "other"]
FLAGS = ["soft", "simulate", "collision", "fill_missing"]
TUNING = ["strength", "stiffness", "damping", "gravity", "self_collision", "warmup"]


class MRMD_Settings(bpy.types.PropertyGroup):
    script_text: bpy.props.StringProperty(
        name="动作描述",
        description="本机支持转头、歪头、回正、点头、摇头、鞠躬、停顿，以及单个镜头",
        default="向左看，点头两次，半身镜头慢慢推进",
        maxlen=420,
    )
    directory: bpy.props.StringProperty(name="输出目录", subtype="DIR_PATH", default="")
    rename: bpy.props.BoolProperty(name="转移至 DEF 命名骨骼", default=True)
    show: bpy.props.BoolProperty(name="调整物理")
    show_output: bpy.props.BoolProperty(name="独立输出")
    show_skin: bpy.props.BoolProperty(name="材质与权重")
    strength: bpy.props.FloatProperty(name="弹簧影响", min=0, max=1, default=0.75)
    warmup: bpy.props.IntProperty(name="预热帧数", min=0, max=240, default=0)
    self_collision: bpy.props.BoolProperty(name="布料自碰撞")
    soft: bpy.props.BoolProperty(name="PMX 软体", default=True)
    simulate: bpy.props.BoolProperty(name="构建刚体")
    collision: bpy.props.BoolProperty(name="身体碰撞", default=True)
    fill_missing: bpy.props.BoolProperty(
        name="补胸部物理",
        default=False,
        description="启用刚体模拟时，仅为缺少动态刚体的胸部变形骨链补弹簧。选关闭时不补",
    )
    stiffness: bpy.props.FloatProperty(name="弹性恢复", min=0, max=0.999, default=0.7)
    damping: bpy.props.FloatProperty(name="弹簧阻尼", min=0, max=50, default=5)
    gravity: bpy.props.FloatProperty(name="弹簧重力", min=0, max=1, default=0.05)


for k in PHYS + ["material"]:
    title, opts = workflow.OPTIONS[k]
    MRMD_Settings.__annotations__[k] = bpy.props.EnumProperty(
        name=title, items=[(key, v, "") for key, v in opts.items()]
    )


def init(root, opts):
    if hasattr(root, "mrmd_settings"):
        opts = workflow.validated(opts)
        for option in PHYS + FLAGS + ["material"]:
            setattr(root.mrmd_settings, option, opts[option])
        root["mr_physics_tuning"] = json.dumps({k: getattr(root.mrmd_settings, k) for k in TUNING})


def _helpers(root):
    return {
        o
        for o in bpy.context.scene.objects
        if o.get("mr_owner") == root and any(k in o for k in ("mr_chain", "mr_proxy", "mr_collision"))
    }


def _drop_helpers(objects, groups):
    for ob in objects:
        data = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if data and data.users == 0:
            bpy.data.meshes.remove(data)
    for group in groups:
        if not group.objects and not group.children:
            bpy.data.collections.remove(group)


class _PhysicsSwap:
    """Keep the old cloth bindings and chains alive until their replacements work."""

    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.arm = model.armature()
        self.meshes = list(model.meshes())
        self.objects = _helpers(root)
        self.groups = {c for c in bpy.data.collections if c.get("mr_collision_owner") == root}
        self.mods = []
        self.pins = []
        self.constraints = []
        self.reuse_cloth = {}
        self.cloth_values = []
        self.before = {
            o: ({m.as_pointer() for m in o.modifiers}, {g.as_pointer() for g in o.vertex_groups})
            for o in self.meshes
        }
        self.built = root.mmd_root.is_built
        self.ik = {
            (pb.name, c.name): c.mute for pb in self.arm.pose.bones for c in pb.constraints if c.type == "IK"
        }
        self.metadata = {
            k: root.get(k)
            for k in ("mr_recognition", "mr_spring_ik", "mr_rigid_muted", "mr_settings", "mr_physics_tuning")
        }
        self.rigids = {
            o: (
                o.mmd_rigid.type,
                (o.rigid_body.angular_damping, o.rigid_body.linear_damping) if o.rigid_body else None,
                "mr_original_type" in o,
                "mr_damping" in o,
            )
            for o in model.rigidBodies()
        }
        self.active = {o.get("mr_region") or o.get("mr_proxy") for o in self.objects}
        self.started = False

    def hold(self):
        from . import dynamics

        for mesh in self.meshes:
            for mod in mesh.modifiers:
                if mod.type == "SURFACE_DEFORM" and mod.target in self.objects:
                    name = mod.vertex_group
                elif mod.type == "CLOTH" and mod.name.startswith("MRelay • Cloth"):
                    name = mod.settings.vertex_group_mass
                    # Blender permits a single cloth modifier on each mesh.
                    # Preserve the exact fields modified by configure and tune.
                    self.reuse_cloth[mesh] = (mod, mod.name)
                    for owner, props in (
                        (
                            mod.settings,
                            "vertex_group_mass quality mass use_dynamic_mesh tension_stiffness "
                            "compression_stiffness shear_stiffness bending_stiffness air_damping",
                        ),
                        (mod.settings.effector_weights, "gravity"),
                        (mod.collision_settings, "distance_min use_collision use_self_collision collection"),
                        (mod.point_cache, "frame_start frame_end"),
                    ):
                        for key in props.split():
                            self.cloth_values.append((owner, key, getattr(owner, key)))
                else:
                    continue
                self.mods.append((mesh, mod, mod.name, mod.show_viewport))
                mod.show_viewport = False
                mod.name = "_MR_previous"
                pin = mesh.vertex_groups.get(name)
                if pin and name.startswith("MR •"):
                    self.pins.append((mesh, pin, name))
                    # Old masks must not enter a second round of recognition.
                    pin.name = "_MR_previous"
        for pb in self.arm.pose.bones:
            for c in pb.constraints:
                if c.name.startswith("MR Spring") and c.target in self.objects:
                    name = c.name
                    c.name = "_MR_previous"
                    self.constraints.append((pb.name, c.name, name, c.mute))
                    c.mute = True
        for ob in self.objects:
            del ob["mr_owner"]
        self.started = True
        if self.built:
            self.model.clean()
        dynamics.restore_ik(self.root, self.arm)
        for ob in self.rigids:
            if "mr_original_type" in ob:
                ob.mmd_rigid.type = ob["mr_original_type"]
            if ob.rigid_body and "mr_damping" in ob:
                ob.rigid_body.angular_damping, ob.rigid_body.linear_damping = ob["mr_damping"]

    def finish(self):
        for bone, key, _, _ in self.constraints:
            pb = self.arm.pose.bones[bone]
            pb.constraints.remove(pb.constraints[key])
        for mesh, mod, name, _ in self.mods:
            if mod.type != "CLOTH" or mod.name != name:
                mesh.modifiers.remove(mod)
        for mesh, pin, _ in self.pins:
            mesh.vertex_groups.remove(pin)
        _drop_helpers(self.objects, self.groups)

    def rollback(self):
        if self.started:
            fresh = _helpers(self.root)
            for pb in self.arm.pose.bones:
                for c in list(pb.constraints):
                    if c.name.startswith("MR Spring") and c.target in fresh:
                        pb.constraints.remove(c)
            for mesh, (mods, groups) in self.before.items():
                for mod in list(mesh.modifiers):
                    if mod.as_pointer() not in mods and mod.type in ("SURFACE_DEFORM", "CLOTH"):
                        mesh.modifiers.remove(mod)
                for g in list(mesh.vertex_groups):
                    if g.as_pointer() not in groups and g.name.startswith("MR •"):
                        mesh.vertex_groups.remove(g)
            _drop_helpers(
                fresh,
                [
                    g
                    for g in bpy.data.collections
                    if g.get("mr_collision_owner") == self.root and g not in self.groups
                ],
            )
        for ob in self.objects:
            ob["mr_owner"] = self.root
        for mesh, pin, name in self.pins:
            pin.name = name
        for mesh, mod, name, visible in self.mods:
            mod.name = name
            mod.show_viewport = visible
        for owner, key, value in self.cloth_values:
            setattr(owner, key, value)
        for bone, key, name, mute in self.constraints:
            c = self.arm.pose.bones[bone].constraints[key]
            c.name = name
            c.mute = mute
        if not self.started:
            return
        try:
            if self.root.mmd_root.is_built:
                self.model.clean()
            for ob, (kind, damping, had_type, had_damping) in self.rigids.items():
                ob.mmd_rigid.type = kind
                if damping and ob.rigid_body:
                    ob.rigid_body.angular_damping, ob.rigid_body.linear_damping = damping
                if not had_type:
                    ob.pop("mr_original_type", None)
                if not had_damping:
                    ob.pop("mr_damping", None)
            if self.built:
                self.model.build()
        finally:
            for k, v in self.metadata.items():
                if v is None:
                    self.root.pop(k, None)
                else:
                    self.root[k] = v
            for (name, key), mute in self.ik.items():
                self.arm.pose.bones[name].constraints[key].mute = mute


def rebuild(root):
    """Rebuild one model and restore session state even on a failed bind."""
    physics.require_rebuild_safe(root)
    settings = root.mrmd_settings
    previous = workflow.validated(json.loads(root["mr_settings"]))
    tuning = json.loads(root.get("mr_physics_tuning", "{}"))
    options = dict(previous, **{k: getattr(settings, k) for k in PHYS + FLAGS})
    scene = bpy.context.scene
    view = bpy.context.view_layer
    world = scene.rigidbody_world
    enabled = world.enabled if world else None
    frame, sub = scene.frame_current, scene.frame_subframe
    layer = view.active_layer_collection
    selected = [o.name for o in bpy.context.selected_objects]
    active = view.objects.active.name if view.objects.active else None
    swap = _PhysicsSwap(root, Model(root))
    notes = []
    try:
        # Avoid creating new helpers in an unrelated active collection shared
        # by other scenes. Always start from the same pose for panel and agent.
        view.active_layer_collection = view.layer_collection
        scene.frame_set(scene.frame_start)
        rig.activate(root)
        swap.hold()
        active_regions = convert.configure(
            root, options, notes, physics_only=True, reuse_cloth=swap.reuse_cloth
        )
        for kind in swap.active.intersection(PHYS):
            if options[kind] in ("CLOTH", "PROXY", "SPRING") and kind not in active_regions:
                raise ValueError("无法恢复原有物理部位 • " + kind)
        if world and not enabled and root.mmd_root.is_built:
            notes.append("刚体世界仍处于暂停状态")
        root["mr_settings"] = json.dumps(options)
        root["mr_physics_tuning"] = json.dumps({k: getattr(settings, k) for k in TUNING})
    except Exception:
        for k in PHYS + FLAGS:
            setattr(settings, k, previous[k])
        for k in TUNING:
            setattr(settings, k, tuning.get(k, settings.bl_rna.properties[k].default))
        try:
            swap.rollback()
        except Exception as recovery:
            raise RuntimeError("物理重建失败，旧模拟未能完整恢复，请撤销并检查副本") from recovery
        raise
    else:
        swap.finish()
        return notes
    finally:
        if world and world.enabled != enabled:
            world.enabled = enabled
        scene.frame_set(frame, subframe=sub)
        view.active_layer_collection = layer
        for o in list(bpy.context.selected_objects):
            o.select_set(False)
        for name in selected:
            if name in view.objects:
                view.objects[name].select_set(True)
        view.objects.active = view.objects.get(active) if active else None


def tune(root):
    prefs = root.mrmd_settings
    model = Model(root)
    scene = bpy.context.scene
    for pb in model.armature().pose.bones:
        for c in pb.constraints:
            if c.name.startswith("MR Spring") and c.target and c.target.get("mr_owner") == root:
                c.influence = prefs.strength * c.target.get("mr_response", 1.0)
    for ob in list(model.meshes()) + [o for o in scene.objects if o.get("mr_owner") == root]:
        for mod in ob.modifiers:
            if mod.type not in ("CLOTH", "SOFT_BODY") or not mod.name.startswith(("MR •", "MRelay •")):
                continue
            mod.point_cache.frame_end = scene.frame_end
            mod.point_cache.frame_start = max(-1048574, scene.frame_start - prefs.warmup)
            if mod.type == "SOFT_BODY" and "mr_chain" in ob:
                st = mod.settings
                st.goal_spring = prefs.stiffness
                st.goal_friction = prefs.damping
                st.effector_weights.gravity = prefs.gravity * ob.get("mr_gravity", 1.0)
            if mod.type == "CLOTH":
                mod.collision_settings.use_self_collision = prefs.self_collision


def local_weights(obj, model):
    if obj not in list(model.meshes()):
        raise ValueError("请先在模型编辑模式选择顶点，再切回物体模式")
    chosen = {v.index for v in obj.data.vertices if v.select}
    if not chosen or len(chosen) == len(obj.data.vertices):
        raise ValueError("需选择一部分顶点，不能全选或留空")
    arm = model.armature()
    groups = {g.index: g for g in obj.vertex_groups if g.name in arm.data.bones and not g.lock_weight}
    locked = {g.index for g in obj.vertex_groups if g.name in arm.data.bones and g.lock_weight}
    visible = arm.hide_get()
    tmp = obj.copy()
    tmp.data = obj.data.copy()
    bpy.context.collection.objects.link(tmp)
    try:
        for group in tmp.vertex_groups:
            if group.name in arm.data.bones:
                group.remove(list(range(len(tmp.data.vertices))))
        rig.activate(tmp)
        arm.hide_set(False)
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        edits = {}
        for idx in chosen:
            available = max(0, 1 - sum(g.weight for g in obj.data.vertices[idx].groups if g.group in locked))
            candidates = [
                (obj.vertex_groups.get(tmp.vertex_groups[g.group].name), g.weight)
                for g in tmp.data.vertices[idx].groups
            ]
            change = [(group, w) for group, w in candidates if group and group.index in groups and w > 1e-6]
            total = sum(w for group, w in change)
            if total and available:
                edits[idx] = [(group, available * w / total) for group, w in change]
        # Bone Heat may return FINISHED after a partial solve. Fill only
        # unsolved vertices using the source's 1-ring, never bleed across seams.
        fallback = 0
        missing = chosen - set(edits)
        if missing:
            from collections import defaultdict

            neighbors = defaultdict(list)
            for edge in obj.data.edges:
                i, j = edge.vertices
                if i in missing:
                    neighbors[i].append(j)
                if j in missing:
                    neighbors[j].append(i)
            for idx, ring in neighbors.items():
                orig = obj.data.vertices[idx]
                available = max(0, 1 - sum(g.weight for g in orig.groups if g.group in locked))
                totals = defaultdict(float)
                for nb in [idx, *ring]:
                    for g in obj.data.vertices[nb].groups:
                        if g.group in groups:
                            totals[g.group] += g.weight
                total = sum(totals.values())
                if total and available:
                    edits[idx] = [(groups[k], available * v / total) for k, v in totals.items()]
                    fallback += 1
        if not edits:
            raise ValueError("选区没有可用骨骼权重，已保留原权重")
        if not obj.get("mr_weights"):
            backup = obj.copy()
            backup.data = obj.data.copy()
            backup.parent = None
            backup.name = "MR • Original weights"
            bpy.context.collection.objects.link(backup)
            backup.hide_viewport = backup.hide_render = True
            obj["mr_weights"] = backup
        for group in groups.values():
            group.remove(list(edits))
        for idx, change in edits.items():
            for group, w in change:
                group.add([idx], w, "REPLACE")
        return f"已调整 {len(edits)} / {len(chosen)} 个选中顶点，其中 {fallback} 个使用相邻权重平滑"
    finally:
        data = tmp.data
        bpy.data.objects.remove(tmp, do_unlink=True)
        if not data.users:
            bpy.data.meshes.remove(data)
        arm.hide_set(visible)
        rig.activate(obj)


def restore_weights(obj):
    saved = obj.get("mr_weights")
    if not saved:
        return
    if len(saved.data.vertices) != len(obj.data.vertices):
        raise ValueError("拓扑已改变，无法按原索引恢复")
    arm = obj.find_armature()
    if not arm:
        raise ValueError("找不到绑定骨架")
    indices = list(range(len(obj.data.vertices)))
    for group in obj.vertex_groups:
        if group.name in arm.data.bones:
            group.remove(indices)
    table = {
        g.index: obj.vertex_groups.get(g.name) or obj.vertex_groups.new(name=g.name)
        for g in saved.vertex_groups
        if g.name in arm.data.bones
    }
    for v in saved.data.vertices:
        for g in v.groups:
            if g.group in table:
                table[g.group].add([v.index], g.weight, "REPLACE")
    del obj["mr_weights"]
    data = saved.data
    bpy.data.objects.remove(saved, do_unlink=True)
    if not data.users:
        bpy.data.meshes.remove(data)


class MRELAY_OT_mmd_tools(bpy.types.Operator):
    bl_idname = "mrelay.mmd_tools"
    bl_label = "MRelay • MMD Studio"
    bl_options = {"UNDO"}
    command: bpy.props.StringProperty()

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(context.active_object)

    def execute(self, context):
        root = motion.find_root(context.active_object)
        if not root or "mr_settings" not in root:
            return {"CANCELLED"}
        prefs = root.mrmd_settings
        cmd = self.command
        notes = []
        try:
            if cmd == "REBUILD":
                notes = rebuild(root)
            elif cmd == "FACE":
                face.build(root)
                bpy.ops.object.mode_set(mode="POSE")
            elif cmd == "RESET_FACE":
                for pb in root["mr_face"].pose.bones:
                    pb.location = (0, 0, 0)
            elif cmd == "LOCAL":
                notes = [local_weights(context.active_object, Model(root))]
            elif cmd == "MATERIAL":
                for obj in Model(root).meshes():
                    for i, mat in enumerate(obj.data.materials):
                        if mat and mat.get("mr_original"):
                            obj.data.materials[i] = mat["mr_original"]
                    if prefs.material != "MMD":
                        convert.material(obj, prefs.material)
            elif cmd == "RIGIFY":
                if not root.get("mr_rig"):
                    rig.controls(root, "BLENDER", notes)
                    if root.get("mr_rig"):
                        opts = json.loads(root["mr_settings"])
                        opts["mode"] = "BLENDER"
                        root["mr_settings"] = json.dumps(opts)
                        root["mr_mode"] = "BLENDER"
                if root.get("mr_rig") and root.get("mr_mode") == "BLENDER":
                    notes.append(f"已转译 {retarget.transfer(root)} 个采样时刻")
            elif cmd in ("CACHE", "BAKE"):
                if not prefs.directory:
                    raise ValueError("请先指定输出目录")
                scene = context.scene
                start, end = scene.frame_start, scene.frame_end
                if scene.use_preview_range:
                    start, end = scene.frame_preview_start, scene.frame_preview_end
                path = native.bake(context, root, cmd == "CACHE", prefs.directory, start, end, prefs.rename)
                root["mr_last_export"] = str(path)
                notes.append(str(path))
            elif cmd == "WARM":
                s = context.scene
                for f in range(s.frame_start - prefs.warmup, s.frame_start + 1):
                    s.frame_set(f)
            if notes:
                self.report({"INFO"}, " • ".join(notes))
            return {"FINISHED"}
        except Exception as ex:
            traceback.print_exc()
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}


def panel(l, root):
    if "mr_settings" not in root:
        return
    settings = root.mrmd_settings

    def action(row, cmd, label):
        row.operator("mrelay.mmd_tools", text=label).command = cmd

    if not root.get("mr_rig"):
        action(l, "RIGIFY", "生成 Rigify 并转译动作")
    elif root.get("mr_mode") == "BLENDER":
        action(l, "RIGIFY", "重新转译到 FK 控制器")
    row = l.row(align=True)
    action(row, "FACE", "面部控制器")
    if root.get("mr_face"):
        action(row, "RESET_FACE", "归零控制器")

    def section(prop):
        l.prop(settings, prop, icon="TRIA_DOWN" if getattr(settings, prop) else "TRIA_RIGHT", emboss=False)
        return getattr(settings, prop)

    if section("show"):
        box = l.box()
        for name in (
            PHYS + FLAGS + ["strength", "stiffness", "damping", "gravity", "self_collision", "warmup"]
        ):
            box.prop(settings, name)
        box.label(text="重建会清除当前角色模拟缓存")
        action(box, "REBUILD", "应用物理设置")
        if settings.warmup:
            action(box, "WARM", "预热至起始帧")
    if section("show_skin"):
        box = l.box()
        box.prop(settings, "material")
        action(box, "MATERIAL", "切换材质")
        action(box, "LOCAL", "仅重算选中顶点权重")
    if section("show_output"):
        box = l.box()
        box.prop(settings, "directory")
        box.prop(settings, "rename")
        box.label(text="优先使用预览范围，否则用场景帧范围")
        action(box, "BAKE", "导出骨骼与表情 .blend")
        action(box, "CACHE", "导出逐帧网格 .blend")
        if root.get("mr_last_export"):
            box.label(text=root["mr_last_export"])
