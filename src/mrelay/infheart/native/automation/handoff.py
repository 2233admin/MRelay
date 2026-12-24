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


def verify(ctx, job):
    """Feed the upstream verifier actual measurements, never the planner's opinion."""
    criteria = []

    def check(key, expected, actual):
        ok = expected == actual
        criteria.append(
            dict(
                id=key,
                type="scene",
                expected=expected,
                actual=actual,
                passed=ok,
                status="passed" if ok else "failed",
            )
        )

    for row in job["plan"].get("assignments", []):
        members = [ob for ob in job["objects"] if ob.get("mrelay_agent") == row["agent_id"]]
        actual = len(members)
        if row["agent_name"] not in job.get("manual_roles", ()):
            check(row["agent_id"], row["end"] - row["start"], actual)
            parts = job["plan"]["model"]["parts"][row["start"] : row["end"]]
            for i, (ob, part) in enumerate(zip(members, parts)):
                if part["shape"] == "box" and not any(part["rotation"]):
                    expected = [a + b for a, b in zip(job["assembly_origin"], part["position"])] + part[
                        "size"
                    ]
                    observed = [*ob.matrix_world.translation, *ob.dimensions]
                    check(
                        f"{row['agent_id']}-geometry-{i}",
                        True,
                        all(
                            abs(a - b) <= max(0.0001, abs(a) * 0.00001)
                            for a, b in zip(expected, observed)
                        ),
                    )
    for row in job["plan"].get("object_work", []):
        if row["agent_name"] in job.get("manual_roles", ()):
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
        check(row["agent_name"], len(row["tools"]) * len(row["objects"]), good)
    check("mesh", 0, sum(o.type == "MESH" and not len(o.data.polygons) for o in job["objects"]))
    if "camera" in job:
        check("camera", True, ctx.scene.camera == job["camera"])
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
        raise ValueError("未通过场景复核 · " + ", ".join(c["id"] for c in criteria if not c["passed"]))
    return len(criteria)
