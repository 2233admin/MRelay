# SPDX-License-Identifier: GPL-3.0-only
import json
import traceback
from pathlib import Path

import bpy

from . import (
    arp,
    assistant,
    backend,
    care,
    dialog,
    motion,
    rig,
    seam_weld,
    staging,
    studio,
    visual_review,
    workbench,
)
from . import workflow as w

if "." in __package__:
    from . import agent_ops

    agent_ops.register()


def prefs_file():
    return Path(bpy.utils.user_resource("CONFIG")) / "mrelay_mmd.json"


def prefs():
    try:
        saved = json.loads(prefs_file().read_text(encoding="utf8"))
        if "wait_ai" not in saved and not saved.get("remember"):
            saved["wait_ai"] = True
        return w.validated(saved)
    except (ValueError, OSError, AttributeError, TypeError):
        return dict(w.DEFAULTS, wait_ai=True)


def save(opts):
    f = prefs_file()
    f.parent.mkdir(exist_ok=True, parents=True)
    tmp = f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(w.validated(opts)), encoding="utf8")
    tmp.replace(f)
    workbench.invalidate()


def snapshot():
    return {
        item
        for prop in bpy.data.bl_rna.properties
        if prop.type == "COLLECTION"
        for item in getattr(bpy.data, prop.identifier)
        if isinstance(item, bpy.types.ID)
    }


class MRELAY_OT_mmd_import(bpy.types.Operator):
    bl_idname = "mrelay.mmd_import"
    bl_label = "MRelay • 导入 MMD"
    bl_options = {"UNDO"}
    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN", "SKIP_SAVE"})
    directory: bpy.props.StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})
    files: bpy.props.CollectionProperty(
        type=bpy.types.OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"}
    )
    filter_glob: bpy.props.StringProperty(
        default="*.pmx;*.pmd;*.vmd;*.vpd;*.obj;*.glb;*.gltf;*.fbx", options={"HIDDEN"}
    )
    options_json: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    ask: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    def prepare(self, context):
        self._paths = w.paths(self)
        self._models = [p for p in self._paths if p.suffix.lower() in w.MODEL]
        self._entries = [motion.parse(p) for p in self._paths if p.suffix.lower() in w.MOTION]
        self._opts = w.validated(json.loads(self.options_json)) if self.options_json else prefs()
        self._static = any(p.suffix.lower() in w.STATIC for p in self._models)
        if self._static and not self.options_json:
            w.preset(self._opts, "HYBRID")
            self._opts.update(mode="BLENDER", weight="KEEP", face="KEYS", material="MMD", remember=False)
        needs = any(set(labels) & {"动作", "姿势", "表情", "显示与 IK"} for _, labels in self._entries)
        self._targets = (self._models or motion.roots(context)) if needs else []
        if needs and not self._targets:
            raise ValueError("请先导入角色，可与动作一起拖入")
        selected = motion.find_root(context.active_object)
        self._index = self._targets.index(selected) if selected in self._targets else 0
        labels = list(dict.fromkeys(label for _, names in self._entries for label in names))
        if self._models:
            labels.insert(0, str(len(self._models)) + " 个模型")
        self._summary = " · ".join(labels) + "   /   " + self._paths[0].name
        if len(self._paths) > 1:
            self._summary += " 等 " + str(len(self._paths)) + " 个文件"

    def invoke(self, context, event):
        if not context.area or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "请从 3D 视图启动 MMD 导入")
            return {"CANCELLED"}
        if staging.active:
            self.report({"WARNING"}, "角色预处理正在运行")
            return {"CANCELLED"}
        self._interactive = True
        if not self.filepath and not self.files:
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}
        try:
            self.prepare(context)
            if not self.ask and self._opts["remember"] and len(self._targets) < 2:
                result = self.execute(context)
                if "RUNNING_MODAL" in result:
                    context.window_manager.modal_handler_add(self)
                return result
            return dialog.start(self, context)
        except Exception as ex:
            traceback.print_exc()
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}

    def cancel(self, context):
        dialog.close(self)
        if getattr(self, "_task", None):
            self._task.close()
            self._task = None

    def modal(self, context, event):
        task = getattr(self, "_task", None)
        if task:
            try:
                action = task.handle(context, event)
                if action == "commit":
                    self._ready = True
                    try:
                        return self.execute(context)
                    finally:
                        self.cancel(context)
                if action == "cancel":
                    self.cancel(context)
                    return {"CANCELLED"}
                return {"RUNNING_MODAL"} if action == "fold" else {"PASS_THROUGH"}
            except Exception as ex:
                traceback.print_exc()
                self.cancel(context)
                self.report({"WARNING"}, str(ex))
                return {"CANCELLED"}
        if event.type.startswith("TIMER") or event.type in {
            "WINDOW_DEACTIVATE",
            "WINDOW_ACTIVATE",
            "INBETWEEN_MOUSEMOVE",
        }:
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RIGHTMOUSE"} or self._draw not in dialog.handles:
            self.cancel(context)
            return {"CANCELLED"}
        if event.type == "MOUSEMOVE":
            self._hot = next(
                (
                    t
                    for x, y, x2, y2, t in self._hits
                    if x <= (event.mouse_x - self._origin[0]) <= x2
                    and y <= (event.mouse_y - self._origin[1]) <= y2
                ),
                None,
            )
            context.area.tag_redraw()
        if event.type not in {"MOUSEMOVE", "LEFTMOUSE", "RET", "NUMPAD_ENTER"}:
            return {"PASS_THROUGH"}
        if event.value != "PRESS":
            return {"RUNNING_MODAL"}
        if event.type in {"RET", "NUMPAD_ENTER"}:
            key, val = "ok", None
        elif event.type == "LEFTMOUSE":
            key, val = next(
                (
                    t
                    for x, y, x2, y2, t in self._hits
                    if x <= (event.mouse_x - self._origin[0]) <= x2
                    and y <= (event.mouse_y - self._origin[1]) <= y2
                ),
                (None, None),
            )
        else:
            return {"RUNNING_MODAL"}
        if key in ("ok", "cancel"):
            dialog.close(self)
            if key == "ok":
                return self.execute(context)
            return {"CANCELLED"}
        if key == "toggle":
            self._opts[val] = not self._opts[val]
            if val == "remember" and not self._opts[val] and prefs()["remember"]:
                self._forget = True
        elif key == "mode":
            w.preset(self._opts, val)
        elif key == "cycle":
            self._index = (self._index + 1) % len(self._targets)
        elif key:
            self._opts[key] = val
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if (
            not hasattr(self, "_paths")
            and (self.ask or getattr(self, "_interactive", False))
            and not self.options_json
            and not bpy.app.background
        ):
            return bpy.ops.mrelay.mmd_import(
                "INVOKE_DEFAULT",
                directory=self.directory,
                filepath=self.filepath,
                files=[{"name": f.name} for f in self.files],
                ask=True,
            )
        scene = context.scene
        old_camera, old_end, frame, sub = (
            scene.camera,
            scene.frame_end,
            scene.frame_current,
            scene.frame_subframe,
        )
        old_world = scene.rigidbody_world
        enabled = old_world.enabled if old_world else None
        selected = context.active_object
        selection = list(context.selected_objects)
        before = None
        actions = {}
        try:
            if not hasattr(self, "_paths"):
                self.prepare(context)
            if context.mode != "OBJECT":
                raise ValueError("请在物体模式下导入")
            if (
                getattr(self, "_interactive", False)
                and not getattr(self, "_ready", False)
                and len(self._paths) == 1
                and self._models
                and not bpy.app.background
            ):
                self._task = staging.Interactive(context, self._models[0], self._opts)
                return {"RUNNING_MODAL"}
            target = self._targets[self._index] if self._targets else None
            before = snapshot()
            actions = {
                o: (o.animation_data.action, set(o.animation_data.nla_tracks))
                for o in before
                if isinstance(o, (bpy.types.Object, bpy.types.Key)) and o.animation_data
            }
            from .progress import Meter

            if getattr(self, "_ready", False):
                notes = self._task.job.commit(context)
                self._task.card(1.0, "角色已就绪")
            else:
                with Meter(context, opts=self._opts) as progress:
                    notes = w.run(context, self._paths, self._opts, target, self._entries, progress=progress)
        except Exception as ex:
            traceback.print_exc()
            if before is not None:
                if context.mode != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
                scene.camera, scene.frame_end = old_camera, old_end
                if old_world:
                    old_world.enabled = enabled
                elif scene.rigidbody_world and bpy.ops.rigidbody.world_remove.poll():
                    bpy.ops.rigidbody.world_remove()
                for obj, (action, tracks) in actions.items():
                    anim = obj.animation_data
                    if anim:
                        for tr in list(anim.nla_tracks):
                            if tr not in tracks:
                                anim.nla_tracks.remove(tr)
                        anim.action = action
                fresh = snapshot() - before
                staging.discard(context, fresh)
                if set(selection) != set(context.selected_objects):
                    for obj in context.selected_objects:
                        obj.select_set(False)
                    for obj in selection:
                        obj.select_set(True)
                context.view_layer.objects.active = selected
                if (frame, sub) != (scene.frame_current, scene.frame_subframe):
                    scene.frame_set(frame, subframe=sub)
            self.report({"ERROR"}, "MMD 导入失败 • " + (str(ex) or type(ex).__name__))
            return {"CANCELLED"}
        if (
            not bpy.app.background
            and not self.options_json
            and not self._static
            and (self._opts["remember"] or getattr(self, "_forget", False))
        ):
            try:
                save(self._opts)
            except OSError:
                notes.append("无法保存导入设置")
        self.report(
            {"WARNING"} if notes else {"INFO"},
            "已导入 " + self._summary + "  " + "；".join(dict.fromkeys(notes)),
        )
        return {"FINISHED"}


class MRELAY_FH_mmd(bpy.types.FileHandler):
    bl_idname = "MRELAY_FH_mmd"
    bl_label = "MRelay • MMD / 人形自动绑定"
    bl_import_operator = "mrelay.mmd_import"
    bl_file_extensions = ".pmx;.pmd;.vmd;.vpd;.obj;.glb;.gltf;.fbx"

    @classmethod
    def poll_drop(cls, context):
        return bool(context.area and context.area.type == "VIEW_3D" and context.mode == "OBJECT")


class MRELAY_OT_mmd_control(bpy.types.Operator):
    bl_idname = "mrelay.mmd_control"
    bl_label = "MMD 控制"
    bl_options = {"UNDO"}
    command: bpy.props.StringProperty()

    def execute(self, context):
        if self.command == "ASK":
            settings = prefs()
            settings["remember"] = False
            save(settings)
            self.report({"INFO"}, "已恢复每次导入时选择方案")
            return {"FINISHED"}
        root = motion.find_root(context.active_object)
        if not root:
            return {"CANCELLED"}
        model = backend.Model(root)
        arm = model.armature()
        if self.command == "PHYSICS":
            rig.activate(root)
            from . import dynamics

            if root.mmd_root.is_built:
                model.clean()
                dynamics.restore_ik(root, arm, springs=False)
            else:
                dynamics.remember_rigid_ik(root, arm, model.rigidBodies())
                model.build()
                if context.scene.rigidbody_world:
                    context.scene.rigidbody_world.enabled = True
        elif self.command == "FACE":
            target = model.morph_slider.placeholder() or next(
                (m for m in model.meshes() if m.data.shape_keys), None
            )
            if not target:
                return {"CANCELLED"}
            rig.activate(target)
        elif self.command == "RESTORE":
            for mesh in list(model.meshes()):
                saved = mesh.get("mr_weights")
                if saved:
                    studio.restore_weights(mesh)
                for i, mat in enumerate(mesh.data.materials):
                    if mat and mat.get("mr_original"):
                        mesh.data.materials[i] = mat["mr_original"]
        elif root.get("mr_rig"):
            mode = self.command
            if mode == "RIG":
                mode = root.get("mr_control_kind", json.loads(root["mr_settings"])["mode"])
            rig.modes(root, mode)
            if mode == "BLENDER" and not getattr(root["mr_rig"].animation_data, "action", None):
                studio.retarget.transfer(root)
        return {"FINISHED"}


class MRELAY_PT_mmd(bpy.types.Panel):
    bl_label = "MMD Studio"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"

    def draw(self, context):
        l = self.layout
        l.operator("mrelay.mmd_import", text="导入模型 / 动作 / 姿势", icon="IMPORT").ask = True
        l.operator("mrelay.mmd_control", text="恢复拖入时询问").command = "ASK"
        root = motion.find_root(context.active_object)
        care.panel(l, context, root)
        if not root:
            return
        l.label(text=root.name + " · " + root.get("mr_mode", "MMD"))
        if root.get("mr_rig"):
            row = l.row(align=True)
            for name, cmd in (
                [("原始", "MMD"), ("Rigify", "BLENDER"), ("混合", "HYBRID")]
                if root.get("mr_control_kind")
                else [("原始绑定", "MMD"), ("Rigify", "RIG")]
            ):
                row.operator("mrelay.mmd_control", text=name).command = cmd
        l.operator(
            "mrelay.mmd_control", text="解除刚体模拟" if root.mmd_root.is_built else "构建刚体模拟"
        ).command = "PHYSICS"
        l.operator("mrelay.mmd_control", text="选择表情形态键").command = "FACE"
        l.operator("mrelay.mmd_control", text="恢复原始权重与材质").command = "RESTORE"
        studio.panel(l, root)
        model = backend.Model(root)
        mesh = model.morph_slider.placeholder() or next(
            (m for m in model.meshes() if m.data.shape_keys), None
        )
        if mesh and mesh.data.shape_keys:
            box = l.box()
            box.label(text="表情")
            box.template_list(
                "MESH_UL_shape_keys",
                "mr",
                mesh.data.shape_keys,
                "key_blocks",
                mesh,
                "active_shape_key_index",
                rows=5,
            )


classes = (
    (
        studio.MRMD_Settings,
        assistant.MRELAY_OT_mmd_agent_task,
        care.MRELAY_OT_mmd_care,
        studio.MRELAY_OT_mmd_tools,
        MRELAY_OT_mmd_import,
        MRELAY_OT_mmd_control,
        MRELAY_PT_mmd,
        MRELAY_FH_mmd,
    )
    + arp.classes
    + visual_review.classes
)
_registered = []


def register():
    try:
        backend.register()
        staging.register()
        if seam_weld.guard_mask not in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.append(seam_weld.guard_mask)
        for cls in classes:
            bpy.utils.register_class(cls)
            _registered.append(cls)
        bpy.types.Object.mrmd_settings = bpy.props.PointerProperty(type=studio.MRMD_Settings)
    except Exception:
        traceback.print_exc()
        unregister()
        raise


def unregister():
    if seam_weld.guard_mask in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(seam_weld.guard_mask)
    staging.unregister()
    visual_review.cleanup()
    workbench.invalidate()
    dialog.cleanup()
    if hasattr(bpy.types.Object, "mrmd_settings"):
        del bpy.types.Object.mrmd_settings
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
    backend.unregister()
