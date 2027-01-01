# SPDX-License-Identifier: GPL-3.0-only
"""Hidden Blender import with explicit cancellation, isolated user dirs and guarded commit."""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import bpy

from . import backend, rig

active = None


def source_stamp(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def scene_settings(scene):
    world = scene.rigidbody_world
    return dict(
        fps=[scene.render.fps, scene.render.fps_base],
        frames=[scene.frame_start, scene.frame_end],
        gravity=list(scene.gravity),
        use_gravity=scene.use_gravity,
        scale=scene.unit_settings.scale_length,
        world=dict(
            enabled=world.enabled,
            substeps_per_frame=world.substeps_per_frame,
            solver_iterations=world.solver_iterations,
            time_scale=world.time_scale,
            frames=[world.point_cache.frame_start, world.point_cache.frame_end],
        )
        if world
        else None,
    )


def _can_add_physics(scene):
    from .physics_audit import shared_world

    world = scene.rigidbody_world
    if world:
        if world.point_cache.is_baked or world.point_cache.use_external:
            raise ValueError("刚体缓存已烘焙或外部管理，未合并新角色")
        if shared_world(scene) or any(
            g and (not g.is_editable or g.library or g.override_library)
            for g in (world.collection, world.constraints)
        ):
            raise ValueError("刚体集合跨场景共用或只读，请在独立场景中导入")


def _update_names(report, names):
    for section, prop in (
        ("geometry", "name"),
        ("weights", "name"),
        ("health", "mesh"),
        ("seams", "name"),
        ("expressions", "mesh"),
    ):
        for item in report.get(section, {}).get("details", []):
            if item.get(prop) in names:
                item[prop] = names[item[prop]]
    item = report.get("stress", {}).get("worst") or {}
    if item.get("mesh") in names:
        item["mesh"] = names[item["mesh"]]
    for item in report.get("stress", {}).get("quality", {}).get("details", []):
        if item.get("mesh") in names:
            item["mesh"] = names[item["mesh"]]
    for section in (
        report.get("stress", {}).get("combo", {}),
        report.get("initial_fit", {}).get("rigid_parts", {}),
        report.get("initial_fit", {}).get("collar", {}),
    ):
        for item in section.get("details", []):
            if item.get("mesh") in names:
                item["mesh"] = names[item["mesh"]]
    return report


def discard(context, fresh):
    """Unregister with the physics world before freeing newly created data."""
    keep = (bpy.types.Screen, bpy.types.WorkSpace, bpy.types.WindowManager)
    fresh = [o for o in fresh if not isinstance(o, keep)]
    bodies = [
        o
        for o in fresh
        if isinstance(o, bpy.types.Object)
        and (o.rigid_body or o.rigid_body_constraint)
        and o.name in context.scene.objects
    ]
    if bodies:
        # object.delete can free some Blender IDs even with fake users. Do not
        # hand invalidated RNA references to batch_remove. Resolve survivors
        # from Blender's live main database by session UID instead.
        fresh_uids = {o.session_uid for o in fresh}
        for o in bodies:
            o.use_fake_user = True
        with context.temp_override(selected_objects=bodies, active_object=bodies[0]):
            bpy.ops.object.delete()
        from . import snapshot

        fresh = [o for o in snapshot() if o.session_uid in fresh_uids]
    if fresh:
        bpy.data.batch_remove(ids=fresh)


class Job:
    def __init__(self, ctx, path, opts):
        self.path = path.resolve()
        self.options = opts.copy()
        self.stamp = source_stamp(self.path)
        self.start = time.monotonic()
        scene = ctx.scene
        self.scene_uid = scene.session_uid
        self.view_layer = ctx.view_layer.name
        self.temp = tempfile.TemporaryDirectory(prefix="mrelay-mmd-", ignore_cleanup_errors=True)
        self.folder = Path(self.temp.name)
        self.process = None
        self.state = {"label": "启动隔离处理", "progress": 0.01}
        self.mtime = None
        self.cfg = dict(
            source=str(self.path),
            options=opts,
            libraries=[
                p for p in sys.path if p and Path(p).name == "site-packages" and ".local" in Path(p).parts
            ],
            **scene_settings(scene),
        )
        ext = (
            Path(__file__).resolve().parents[3]
            / ".local/lib"
            / ("python%d.%d" % sys.version_info[:2])
            / "site-packages"
        )
        if ext.is_dir() and str(ext) not in self.cfg["libraries"]:
            self.cfg["libraries"].append(str(ext))
        (self.folder / "job.json").write_text(json.dumps(self.cfg), encoding="utf8")
        from ..core import procenv

        env = {}
        for key, part in [
            ("RESOURCES", ""),
            ("CONFIG", "config"),
            ("SCRIPTS", "scripts"),
            ("EXTENSIONS", "extensions"),
        ]:
            env["BLENDER_USER_" + key] = str(self.folder / part)
        env["PYTHONUTF8"] = "1"
        # Blender's --threads does not cap nested BLAS/OpenMP thread pools.
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = "1"
        args = [
            bpy.app.binary_path,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--offline-mode",
            "--threads",
            "3",
            "--python-exit-code",
            "7",
            "--python",
            str(Path(__file__).with_name("worker.py")),
            "--",
            self.temp.name,
        ]
        policy = procenv.Policy(programs=frozenset({Path(bpy.app.binary_path)}))
        self.process = procenv.spawn(
            policy, args, feature="mmd.import", cwd=self.folder, env_extra=env, quiet=True
        )

    def poll(self):
        path = self.folder / "progress.json"
        try:
            stamp = path.stat().st_mtime_ns
            if self.mtime != stamp:
                self.state = json.loads(path.read_text(encoding="utf8"))
                self.mtime = stamp
        except (OSError, ValueError):
            pass
        code = self.process.poll()
        if code is None:
            if time.monotonic() - self.start > 1800:
                raise RuntimeError("后台预处理超时，未改动场景")
            return False
        if code or not (self.folder / "done.json").is_file():
            file = self.folder / "error.txt"
            raise RuntimeError(
                file.read_text(encoding="utf8") if file.exists() else "后台处理异常，原场景未改动"
            )
        return True

    def commit(self, ctx):
        from . import assistant, studio

        if not self.poll():
            raise RuntimeError("后台尚未就绪")
        scene = ctx.scene
        if (
            self.scene_uid != scene.session_uid
            or self.view_layer != ctx.view_layer.name
            or ctx.mode != "OBJECT"
        ):
            raise ValueError("场景、视图层或模式已切换，已取消导入")
        if self.stamp != source_stamp(self.path):
            raise ValueError("源文件已修改，请重新导入")
        payload = json.loads((self.folder / "done.json").read_text(encoding="utf8"))
        if any(self.cfg[key] != value for key, value in scene_settings(scene).items()):
            raise ValueError("单位、时间或物理设置已变更，已取消导入")
        if payload["has_physics"]:
            _can_add_physics(scene)
        report = payload["report"]
        if report.get("rigify"):
            from ..infheart.src.studio.scene_actions.rigify_convert import ensure_rigify

            ensure_rigify()
        with bpy.data.libraries.load(str(self.folder / "model.blend"), link=False) as (src, dst):
            if payload["collection"] not in src.collections:
                raise ValueError("缺少角色集合")
            dst.collections = [payload["collection"]]
        # Appended materials/images may have a weak reuse reference to the
        # transient worker .blend. Drop only that path, never the texture path.
        origin = os.path.normcase(str(self.folder / "model.blend"))
        for store in (
            bpy.data.materials,
            bpy.data.images,
            bpy.data.node_groups,
            bpy.data.textures,
            bpy.data.actions,
            bpy.data.collections,
            bpy.data.meshes,
            bpy.data.armatures,
            bpy.data.objects,
            bpy.data.shape_keys,
            bpy.data.curves,
            bpy.data.texts,
        ):
            for item in store:
                ref = item.library_weak_reference
                if ref and os.path.normcase(ref.filepath) == origin:
                    ref.filepath = ""
        for lib in list(bpy.data.libraries):
            if os.path.normcase(lib.filepath) == origin and not lib.users_id:
                bpy.data.libraries.remove(lib)
        col = dst.collections[0]
        objects = list(col.all_objects)
        if len(objects) != payload["objects"]:
            raise ValueError("角色对象数量与预处理不符")
        selected = root = None
        names = {}
        hidden = []
        members = []
        for obj in objects:
            if obj.pop("mr_stage_hide", False):
                hidden.append(obj)
            if obj.pop("mr_stage_select", False):
                selected = obj
            if obj.pop("mr_stage_root", False):
                root = obj
            if "mr_stage_name" in obj:
                names[obj.pop("mr_stage_name")] = obj.name
            for flag, prop in (("mr_stage_body", "collection"), ("mr_stage_joint", "constraints")):
                if obj.pop(flag, False):
                    members.append((obj, prop))
        if bool(members) != payload["has_physics"]:
            raise ValueError("物理对象不匹配")
        if not report:
            for obj in objects:
                if not obj.get("mr_last_check"):
                    continue
                checked = _update_names(json.loads(obj["mr_last_check"]), names)
                checked["name"] = obj.name
                obj["mr_last_check"] = json.dumps(checked, ensure_ascii=False)
        scene.collection.children.link(col)
        ctx.view_layer.update()
        for obj in hidden:
            if obj.name in ctx.view_layer.objects:
                obj.hide_set(True)
        if report:
            if root is None:
                raise ValueError("缺少角色根对象")
            m = backend.Model(root)
            arm = m.armature()
            meshes = list(m.meshes())
            if (
                not arm
                or len(arm.data.bones) != report["bones"]
                or sum(len(o.data.vertices) for o in meshes) != report["vertices"]
                or sum(max(0, len(o.data.shape_keys.key_blocks) - 1) for o in meshes if o.data.shape_keys)
                != report["shape_keys"]
                or bool(root.get("mr_rig")) != report["rigify"]
            ):
                raise ValueError("绑定、表情或顶点数量与预处理不符，已停止写入")
            if ctx.preferences.filepaths.use_scripts_auto_execute:
                from .vendor.core.sdef import FnSDEF

                for obj in meshes:
                    if FnSDEF.has_sdef_data(obj):
                        FnSDEF.bind(obj, bulk_update=True)
                payload["notes"] = [s for s in payload["notes"] if not s.startswith("SDEF ")]
            studio.tune(root)
            if root.get("mr_patch"):
                patch = json.loads(root["mr_patch"])
                patch["arm"] = [arm.name, arm.data.name]
                patched = {}
                for old, row in patch["meshes"].items():
                    obj = next(m for m in meshes if m.name == names.get(old, old))
                    row["signature"][0] = obj.data.name
                    patched[obj.name] = row
                patch["meshes"] = patched
                root["mr_patch"] = json.dumps(patch, ensure_ascii=False)
            _update_names(report, names)
            if root.get("mr_skin_report"):
                fit = json.loads(root["mr_skin_report"])
                for part in ("rigid_parts", "collar"):
                    for item in fit.get(part, {}).get("details", []):
                        if item.get("mesh") in names:
                            item["mesh"] = names[item["mesh"]]
                root["mr_skin_report"] = json.dumps(fit, ensure_ascii=False)
            report["name"] = root.name
            report["notes"] = payload["notes"]
            if root.mmd_root.is_built and scene.rigidbody_world and not scene.rigidbody_world.enabled:
                payload["notes"].append("当前场景暂停了刚体世界，已保留原设置")
            assistant.record(root, report)
            root["mr_preflight"] = json.dumps(report, ensure_ascii=False)
        if members:
            if not scene.rigidbody_world:
                bpy.ops.rigidbody.world_add()
                scene.rigidbody_world.enabled = payload["world"]
            world = scene.rigidbody_world
            for obj, prop in members:
                group = getattr(world, prop)
                if not group:
                    group = bpy.data.collections.new("MR • " + prop)
                    setattr(world, prop, group)
                if obj.name not in group.objects:
                    group.objects.link(obj)
        if selected:
            rig.activate(selected)
        for obj in objects:
            if obj.pop("mr_stage_static", False) and obj.visible_get() and not obj.hide_select:
                obj.select_set(True)
        ctx.view_layer.update()
        return payload["notes"]

    def close(self):
        if self.process and self.process.poll() is None:
            from ..core import procenv

            procenv.stop(self.process)
        self.temp.cleanup()


class Interactive:
    """Commit in one undoable operator call only after the user-visible worker succeeds."""

    def __init__(self, context, source, options):
        global active
        from .progress import Meter

        if active:
            raise ValueError("已有一个角色正在后台处理")
        self.job = Job(context, source, options)
        self.timer = None
        self.last_tick = 0.0
        self.wm = context.window_manager
        self.card = Meter(context, opts=options, interactive=True)
        self.area = context.area
        self.closed = False
        try:
            self.card.__enter__()
            self.timer = self.wm.event_timer_add(0.06 if self.card.animate else 0.22, window=context.window)
        except Exception:
            self.close()
            raise
        active = self

    def close(self):
        global active
        if self.closed:
            return
        self.closed = True
        if active is self:
            active = None
        try:
            if self.timer:
                self.wm.event_timer_remove(self.timer)
        except (ReferenceError, RuntimeError):
            pass
        try:
            self.card.__exit__(None, None, None)
        finally:
            self.job.close()

    def handle(self, context, event):
        if self.closed:
            return "cancel"
        if context.scene.session_uid != self.job.scene_uid or (
            event.type == "ESC" and event.value == "PRESS"
        ):
            return "cancel"
        if event.type == "TIMER":
            timer = getattr(event, "timer", None)
            now = time.monotonic()
            if (timer and timer != self.timer) or now - self.last_tick < (
                0.045 if self.card.animate else 0.16
            ):
                return "pass"
            self.last_tick = now
            if self.area.type != "VIEW_3D":
                return "cancel"
            ready = self.job.poll()
            state = self.job.state
            self.card.state = state
            self.card(state["progress"], state["label"])
            self.area.tag_redraw()
            if ready:
                if context.mode != "OBJECT":
                    self.card(0.99, "完成后请回到物体模式")
                    return "pass"
                return "commit"
        elif event.type in {"MOUSEMOVE", "LEFTMOUSE"}:
            hit = self.card.event(event)
            if hit:
                self.area.tag_redraw()
                return hit
        return "pass"


@bpy.app.handlers.persistent
def cleanup(*unused):
    if active:
        active.close()


def register():
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre):
        if cleanup not in handlers:
            handlers.append(cleanup)


def unregister():
    cleanup()
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre):
        if cleanup in handlers:
            handlers.remove(cleanup)
