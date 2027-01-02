# SPDX-License-Identifier: GPL-3.0-only
"""One isolated import. The parent appends only this job's collection on success."""

import json
import os
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np


def main(folder):
    assert bpy.app.background and not bpy.app.online_access
    cfg = json.loads((folder / "job.json").read_text(encoding="utf8"))
    addon = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(addon.parent), *cfg["libraries"]]
    # Import the packaged service adapters without registering the full Studio or its timers.

    # PMX/PMD need only this add-on module and Blender's built-in Rigify.
    # Keep the original Studio import adapters for the remaining formats.
    if Path(cfg["source"]).suffix.lower() in (".pmx", ".pmd"):
        sys.path.insert(0, str(addon))
        import mmd
        from mmd import diagnostics
        from mmd import simcheck as sim
    else:
        from mrelay import mmd
        from mrelay.mmd import diagnostics
        from mrelay.mmd import simcheck as sim
    mmd.register()
    if not hasattr(bpy.types.Object, "mrmd_settings"):
        raise RuntimeError("无法准备 MRelay 后台环境")
    api = mmd.assistant
    from time import monotonic

    state = {"label": "准备本地处理", "count": 0}
    last = 0.0

    def update(p, label, **kw):
        nonlocal last
        stamp = monotonic()
        p = max(state.get("progress", 0.0), min(0.99, float(p)))
        if not kw and p < 0.99 and stamp - last < 0.065 and state["label"] == label:
            return
        last = stamp
        state.update(kw, progress=p, label=label)
        tmp = folder / "progress.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf8")
        try:
            os.replace(tmp, folder / "progress.json")
        except PermissionError:
            pass

    update(0.025, "读取模型文件")
    ctx = bpy.context
    scene = ctx.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.render.fps, scene.render.fps_base = cfg["fps"]
    scene.frame_start, scene.frame_end = cfg["frames"]
    scene.frame_set(scene.frame_start)
    scene.gravity = cfg["gravity"]
    scene.use_gravity = cfg["use_gravity"]
    scene.unit_settings.scale_length = cfg["scale"]
    if cfg["world"]:
        bpy.ops.rigidbody.world_add()
        world = scene.rigidbody_world
        for key, value in cfg["world"].items():
            if key != "frames":
                setattr(world, key, value)
        world.point_cache.frame_start, world.point_cache.frame_end = cfg["world"]["frames"]
    path = Path(cfg["source"])
    options = cfg["options"]

    def shape():
        chunks = []
        for obj in scene.objects:
            if obj.type != "MESH" or getattr(obj, "mmd_type", "NONE") not in ("NONE", "MESH"):
                continue
            n = len(obj.data.vertices)
            if not n:
                continue
            pts = np.empty((n, 3), dtype="f")
            obj.data.vertices.foreach_get("co", pts.ravel())
            transform = np.asarray(obj.matrix_world, dtype="f")
            chunks.append((pts[:: max(1, n // 3500)] @ transform[:3, :3].T + transform[:3, 3])[:, [0, 2]])
            state["count"] += n
        if chunks:
            coords = np.concatenate(chunks)
            coords = coords[np.isfinite(coords).all(axis=1)]
            if len(coords):
                lo, hi = np.percentile(coords, [0.1, 99.9], axis=0)
                points = (coords - (hi + lo) * 0.5) / max(1e-6, float(max(hi - lo))) + 0.5
                dots = np.unique(np.clip(points * 55, 0, 55).astype(int), axis=0)
                state["dots"] = dots[:: max(1, len(dots) // 900)].tolist()

    def status(value, label):
        if value >= 0.08 and "dots" not in state and not state["count"]:
            shape()
        update(0.04 + 0.47 * value, "完成预处理" if value >= 1 else label)

    notes = mmd.workflow.run(ctx, [path], options, progress=status)
    root = mmd.motion.find_root(ctx.active_object)
    report = {}
    simulation = False
    gpu = "AUTO" if options["gpu"] else False
    if root:
        inspection = api.scan(root)
        report = api.inspect(
            root,
            snapshot=inspection,
            detailed=options["detail"],
            gpu=gpu,
            progress=lambda v, s: update(0.51 + 0.17 * v, s),
        )
        update(
            0.69, "核对分区与绑定建议", count=report["vertices"], hair=report["hair"], skirt=report["skirt"]
        )
        update(0.73, "核对权重、表情与碰撞", poses=report.get("stress", {}).get("poses", 0))
        simulation = options["trial"] and bool(
            report["physics"]["cloth"] or report["physics"]["springs"] or root.mmd_root.is_built
        )
        api.record(root, report)
    else:
        obj = ctx.active_object
        if obj and obj.type in ("ARMATURE", "MESH"):
            owner, meshes, _ = diagnostics.target()
            if options.get("raw") and owner.type == "MESH":
                meshes = [
                    m for m in scene.objects if m.type == "MESH" and m.data.polygons and not m.find_armature()
                ]
                if owner in meshes and len(meshes) > 1:
                    for m in meshes:
                        m["mr_stage_static"] = True
                else:
                    meshes = [owner]
            report = diagnostics.generic(owner, meshes, detailed=options["detail"], gpu=gpu)
            owner["mr_assessment"] = report["summary"]
            owner["mr_last_check"] = json.dumps(report, ensure_ascii=False)
            report = {}
    update(0.75, "保存隔离副本")
    # Write before the motion probe so simulated poses and caches can never leak into the user's scene.
    collection = bpy.data.collections.new("MR • " + path.stem)
    for obj in scene.collection.objects:
        collection.objects.link(obj)
    for child in scene.collection.children:
        collection.children.link(child)
    world = scene.rigidbody_world
    has_physics = False
    for ob in scene.objects:
        if ob.type in ("MESH", "ARMATURE"):
            ob["mr_stage_name"] = ob.name
        if ob.hide_get():
            ob["mr_stage_hide"] = True
        if ob == ctx.active_object:
            ob["mr_stage_select"] = True
        if ob == root:
            ob["mr_stage_root"] = True
        if world:
            if world.collection and ob.name in world.collection.all_objects:
                ob["mr_stage_body"] = True
            if world.constraints and ob.name in world.constraints.all_objects:
                ob["mr_stage_joint"] = True
            if ob.get("mr_stage_body") or ob.get("mr_stage_joint"):
                has_physics = True
    for image in bpy.data.images:
        if image.source == "FILE" and image.filepath.startswith("//"):
            image.filepath = bpy.path.abspath(image.filepath)
    bpy.data.libraries.write(str(folder / "model.blend"), {collection}, path_remap="ABSOLUTE")
    if simulation:
        update(0.78, "独立副本试播")
        try:
            report["simulation"] = sim.run(root, lambda v, s: update(0.78 + 0.2 * v, s), snapshot=inspection)
        except Exception:
            traceback.print_exc()
            report["simulation"] = {"status": "review", "summary": "试播未完成，需复核物理"}
    update(0.99, "校验结果，准备放入场景")
    payload = dict(
        collection=collection.name,
        notes=notes,
        report=report,
        has_physics=has_physics,
        world=bool(world and world.enabled),
        source=cfg["source"],
        objects=len(scene.objects),
    )
    (folder / "done.json").write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    job = Path(sys.argv[sys.argv.index("--") + 1])
    try:
        main(job)
    except Exception as ex:
        (job / "error.txt").write_text(str(ex)[:420] or type(ex).__name__, encoding="utf8")
        raise
