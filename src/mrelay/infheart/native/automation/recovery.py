# SPDX-License-Identifier: GPL-3.0-only
"""Resume interrupted model assembly from a validated, project-local demo checkpoint."""

import json
import shutil
import uuid
from pathlib import Path
import bpy
from .. import automation as run


def resume(ctx, source, animate=True):
    if run.active or ctx.mode != "OBJECT" or ctx.window_manager.mr_studio.busy:
        raise ValueError("请先结束当前任务并切换到物体模式")
    root = run.project(ctx.window_manager.mrelay).resolve()
    folder = Path(source).resolve()
    if (
        folder.parent != root / "runs"
        or len(folder.name) != 32
        or not all(c in "0123456789abcdef" for c in folder.name)
    ):
        raise ValueError("请选择当前项目 runs 下的任务目录")

    def local(name):
        p = folder / name
        if p.resolve() != p or not p.is_file():
            raise ValueError("检查点文件缺失或路径无效")
        return p

    data = json.loads(local("run.json").read_text(encoding="utf8"))
    plan = data["plan"]
    run.validate(plan)
    ck = data.get("checkpoint")
    if not ck or ck["outcome"] or ck["manual"] or not plan.get("assignments"):
        raise ValueError("仅可续做中断的自动分件建模演示")
    rows = plan["assignments"]
    names = {row["agent_name"] for row in rows}
    i = data["index"]
    steps = data["steps"]
    # Never restore export paths or execute an export from a checkpoint.
    if (
        not 0 <= i < len(rows)
        or set(steps[: len(rows)]) != names
        or set(steps[len(rows) :]) - {"灯光", "摄影", "复核", "导出", "预览"}
    ):
        raise ValueError("非建模阶段")
    steps = steps[: len(rows)] + run.schedule(plan, False, False)[len(rows) :]
    n = ck["frames"]
    if not 2 <= n <= 257 or len(ck["objects"]) != n - 1 or len(set(ck["objects"])) != n - 1:
        raise ValueError("快照数量不符")
    frames = json.loads(local("replay/frames.json").read_text(encoding="utf8"))[:n]
    if len(frames) != n or any(f["file"] != f"{k:04}.blend" for k, f in enumerate(frames)):
        raise ValueError("回放索引不完整")
    paths = [local("replay/" + f["file"]) for f in frames]
    if not set(ck["partial"]).issubset(steps[i : len(rows)]):
        raise ValueError("进度异常")
    original = ctx.window.scene
    with bpy.data.libraries.load(str(paths[-1]), link=False) as (src, dst):
        dst.scenes = [frames[-1]["scene"]]
    scene = dst.scenes[0]
    if not scene:
        raise ValueError("未找到制作场景")
    dest = root / "runs" / uuid.uuid4().hex
    try:
        ctx.window.scene = scene
        objects = [scene.objects[name] for name in ck["objects"]]
        for row in rows:
            role = row["agent_name"]
            size = row["end"] - row["start"]
            count = size if role in steps[:i] else ck["partial"].get(role, 0)
            if (
                not 0 <= count <= size
                or (role not in steps[:i] and count == size)
                or sum(o.get("mrelay_agent") == row["agent_id"] for o in objects) != count
            ):
                raise ValueError("分件进度与快照不匹配")
        for ob in list(ctx.selected_objects):
            ob.select_set(False)
        for ob in objects:
            ob.select_set(True)
        ctx.view_layer.objects.active = objects[0]
        ctx.view_layer.update()
        center, radius = run.shots._bounds(ctx)
        job = dict(
            plan=plan,
            scene=scene.name,
            window=ctx.window,
            folder=dest,
            steps=steps,
            index=i,
            events=[],
            files=[],
            paused=False,
            objects=objects,
            frame=scene.frame_current,
            root=root,
            revision=data["revision"],
            awaiting=False,
            brief=data["brief"],
            usd=False,
            preview=False,
            assembly_origin=tuple(ck["origin"]),
            partial=ck["partial"],
            center=center,
            radius=radius,
            recording=True,
            snapshots=frames,
        )
        replay = dest / "replay"
        replay.mkdir(parents=True)
        for path in paths:
            shutil.copyfile(path, replay / path.name)
        (replay / "frames.json").write_text(json.dumps(frames), encoding="utf8")
        st = ctx.window_manager.mr_studio
        st.team = st.demo = True
        st.speed = ck["speed"]
        st.brief = job["brief"]
        job.update(mesh_gate=data.get('mesh_gate',False),mesh_closed=data.get('mesh_closed',True))
        run.stage.begin(ctx, job)
        run.log(job, "恢复自 " + folder.name)
        ctx.window_manager.mr_run.destination = str(dest)
        from .transport import player
        player.bind(job)
        run.active = job
        if animate and not bpy.app.timers.is_registered(run.tick):
            bpy.app.timers.register(run.tick, first_interval=0.35)
        return job
    except Exception:
        run.active = None
        ctx.window.scene = original
        bpy.data.scenes.remove(scene)
        raise


class MR_OT_resume_assembly(bpy.types.Operator):
    bl_idname = "mrelay.resume_assembly"
    bl_label = "从演示断点续做建模"
    directory: bpy.props.StringProperty(subtype="DIR_PATH")

    def invoke(self, ctx, event):
        try:
            self.directory = str(run.project(ctx.window_manager.mrelay) / "runs") + "/"
        except ValueError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        ctx.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, ctx):
        try:
            resume(ctx, self.directory)
        except Exception as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


def register():
    bpy.utils.register_class(MR_OT_resume_assembly)


def unregister():
    bpy.utils.unregister_class(MR_OT_resume_assembly)
