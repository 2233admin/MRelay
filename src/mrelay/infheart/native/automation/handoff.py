# SPDX-License-Identifier: GPL-3.0-only
"""Apply approved object shares in Blender and verify results before delivery."""

import json
import time
from .squad_state import capture_tool_evidence, contract_accepted

LABELS = {"BEVEL": "倒角", "SUBSURF": "细分", "SMOOTH": "平滑着色"}


def apply_share(ctx, job, row):
    objects = {o.name: o for o in job["objects"]}
    targets = [objects.get(name) for name in row["objects"]]
    if any(
        not ob or ob.type != "MESH" or ob.library or ob.data.library or ob not in ctx.selected_objects
        for ob in targets
    ):
        raise ValueError("任务目标发生变化或不可编辑，请恢复原选区")
    if "SMOOTH" in row["tools"] and any(ob.data.users > 1 for ob in targets):
        raise ValueError("平滑着色会影响共享网格，请先使数据独立")
    changes = []
    try:
        for ob in targets:
            for tool in row["tools"]:
                if tool == "SMOOTH":
                    flags = [p.use_smooth for p in ob.data.polygons]
                    changes.append((ob, tool, flags))
                    ob.data.polygons.foreach_set("use_smooth", [True] * len(flags))
                    ob.data.update()
                else:
                    mod = ob.modifiers.new("MRelay · " + LABELS[tool], tool)
                    changes.append((ob, tool, mod))
                    if tool == "BEVEL":
                        mod.width, mod.segments, mod.limit_method = 0.01, 3, "ANGLE"
                    if tool == "SUBSURF":
                        mod.levels = mod.render_levels = 1
        ctx.view_layer.update()
    except Exception:
        for ob, tool, value in reversed(changes):
            if tool == "SMOOTH":
                ob.data.polygons.foreach_set("use_smooth", value)
                ob.data.update()
            else:
                ob.modifiers.remove(value)
        raise
    job.setdefault("applied", []).extend(changes)
    return targets[0], f"{len(targets)} 个对象 · " + "、".join(LABELS[t] for t in row["tools"])


def _as_planned(ob, part, origin):
    """Whether a part stands where the plan puts it and is as big as the plan says. Dimensions leave out the rotation."""
    for near, off, at in zip(origin, part["position"], ob.matrix_world.translation):
        if abs(near + off - at) > max(0.0001, 0.00001 * max(abs(near), abs(off))):
            return False
    return all(abs(a - b) <= max(0.0001, a * 0.00001) for a, b in zip(part["size"], ob.dimensions))


def verify(ctx, job):
    """Feed the upstream verifier actual measurements, never the planner's opinion.

    Everything the plan asked for and the crew made is measured; what the user took over is theirs. Gives the names of
    what was checked, so nobody has to guess what a pass stands for."""
    criteria = []

    def check(key, label, expected, actual):
        ok = expected == actual
        criteria.append(
            dict(
                id=key,
                type="scene",
                description=label,
                expected=expected,
                actual=actual,
                passed=ok,
                status="passed" if ok else "failed",
            )
        )

    def built(key, members, parts):
        # one criterion for all parts: a contract holds no more than 64 of them, a plan up to 256 parts
        check(key, "件数", len(parts), len(members))
        right = sum(_as_planned(ob, p, job["assembly_origin"]) for ob, p in zip(members, parts))
        check(key + "-geometry", "位置和大小", len(parts), right)

    manual, model = job.get("manual_roles", ()), job["plan"]["model"]
    scene, graph = ctx.scene, ctx.evaluated_depsgraph_get()
    there = [ob for ob in job["objects"] if scene.objects.get(ob.name) == ob]
    check("objects", "对象都在", len(job["objects"]), len(there))
    rows = job["plan"].get("assignments") or []
    for row in rows:
        if row["agent_name"] not in manual:
            members = [ob for ob in there if ob.get("mrelay_agent") == row["agent_id"]]
            built(row["agent_id"], members, model["parts"][row["start"] : row["end"]])
    if model["source"] == "create" and not rows and "建模" not in manual:
        built("parts", there, model["parts"])
    for row in job["plan"].get("object_work", []):
        if row["agent_name"] in manual:
            continue
        good = 0
        for ob, tool, value in job.get("applied", ()):
            if ob.name not in row["objects"]:
                continue
            if tool == "SMOOTH":
                good += int(all(p.use_smooth for p in ob.data.polygons))
            else:
                good += int(
                    any(m == value and m.type == tool and m.show_viewport for m in ob.modifiers)
                )
        check(row["agent_name"], "修改都在", len(row["tools"]) * len(row["objects"]), good)
    if "lights" in job:
        check("lights", "灯光", len(job["lights"]), sum(o.session_uid in job["lights"] for o in scene.objects))
    if "camera" in job:
        check("camera", "当前相机", True, scene.camera == job["camera"])
    # as it is seen, with the modifiers: they may make all faces there are, or leave none
    meshes = [ob for ob in there if ob.type == "MESH"]
    if meshes:
        full = sum(len(ob.evaluated_get(graph).data.polygons) > 0 for ob in meshes)
        check("mesh", "网格不为空", len(meshes), full)
    if "geometry" in job:
        check("geometry", "几何门禁", True, job["geometry"]["passed"])
    if "mesh_errors" in job:
        check("mesh-errors", "网格没有错误", 0, job["mesh_errors"])
    ok = all(c["passed"] for c in criteria)
    payload = dict(
        scene=ctx.scene.name,
        view_layer=ctx.view_layer.name,
        criteria=criteria,
        status="passed" if ok else "failed",
        deterministic_passed=ok,
        visual_review_required=False,
    )
    evidence = capture_tool_evidence(
        run_id=job["folder"].name,
        message_id=str(job["revision"]),
        call_id=str(job["index"]),
        tool="verify_scene_contract",
        status="success",
        result=json.dumps(payload),
        arguments=json.dumps(dict(criteria=[dict(id=c["id"], type=c["type"]) for c in criteria])),
        observed_at=time.time(),
        source="builtin_scene",
        phase="verify",
    )
    job["verification"] = evidence
    if not contract_accepted(evidence.get("contract", {})):
        wrong = (f"{c['description']}：{c['actual']}，应为 {c['expected']}" for c in criteria if not c["passed"])
        raise ValueError("未通过场景复核 · " + "；".join(wrong))
    return list(dict.fromkeys(c["description"] for c in criteria))


def said(job, names):
    """What was checked, and that nobody looked at the mesh itself where neither Rust nor the gate did."""
    looked = "mesh_errors" in job or "geometry" in job or not any(o.type == "MESH" for o in job["objects"])
    return "查过：" + "、".join(names) + ("" if looked else " · 没查：网格错误")
