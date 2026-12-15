# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/runtime/squad_runtime.py (roles, handoffs)
# and squad_plan.py (assignment)
"""squad.* operations. Each role works in its own sandbox copy; handoffs carry input versions, steps,
verify evidence and the objects they changed. bpy lives here; the rules are in logic.py."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import bpy

from ...blender import prefs
from ...core.ops import REGISTRY, Operation, Param, Result, inside
from ..logic import check_steps, parse_steps
from ..observe import ops as observe
from ..tidy import ops as tidy
from . import logic

_LOG = "runs.jsonl"


def _root() -> Path:
    return prefs.project_root()


def _log_path() -> Path:
    return _root() / ".mrelay" / _LOG


def _state_path(run_id: str) -> Path:
    if not logic.valid_run_id(run_id):
        raise ValueError("run_id 无效")
    folder = inside(_root() / ".mrelay" / "squad", _root())
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{run_id}.json"


def _load(run_id: str) -> dict[str, Any]:
    path = _state_path(run_id)
    if not path.is_file():
        raise ValueError(f"没有小队：{run_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def _save(state: dict[str, Any]) -> None:
    _state_path(state["run_id"]).write_text(
        json.dumps(state, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


@contextmanager
def _pinned(window, scene: bpy.types.Scene):
    """Show the sandbox in the window while its steps run: operations use the window's view layer."""
    if window is None:
        yield
        return
    previous = window.scene
    window.scene = scene
    try:
        yield
    finally:
        window.scene = previous


class SandboxContext:
    """The context a sandboxed step runs in: the sandbox scene's own view layer and selection."""

    def __init__(self, scene: bpy.types.Scene, window=None):
        self.scene = scene
        self.window = window

    @property
    def view_layer(self) -> bpy.types.ViewLayer:
        return self.scene.view_layers[0]

    @property
    def active_object(self) -> bpy.types.Object | None:
        return self.view_layer.objects.active

    @property
    def selected_objects(self) -> list[bpy.types.Object]:
        return [o for o in self.scene.objects if o.select_get(view_layer=self.view_layer)]

    @property
    def mode(self) -> str:
        active = self.active_object
        return active.mode if active is not None else "OBJECT"

    area = None
    space_data = None

    def evaluated_depsgraph_get(self):
        return self.view_layer.depsgraph


def _fingerprint(obj: bpy.types.Object) -> dict[str, Any]:
    """Mesh geometry and modifier stack: what a bevel or a new modifier changes when the bounds do not."""
    if obj.type != "MESH":
        return {"modifiers": [[m.name, m.type] for m in obj.modifiers]}
    mesh = obj.data
    coords = [round(c, 6) for v in mesh.vertices for c in v.co]
    faces = [tuple(p.vertices) for p in mesh.polygons]
    digest = hashlib.sha256(repr((coords, faces)).encode("utf-8")).hexdigest()[:16]
    return {"mesh": digest, "modifiers": [[m.name, m.type] for m in obj.modifiers]}


def _records(scene: bpy.types.Scene) -> list[dict[str, Any]]:
    """Object records keyed by source name: a sandbox copy reports the name its object had in the origin."""
    source = {o.name: o.get(observe.SOURCE, o.name) for o in scene.objects}
    by_name = {o.name: o for o in scene.objects}
    rows = []
    for record in observe.snapshot(scene)["objects"]:
        row = {**record, **_fingerprint(by_name[record["name"]])}
        row["name"] = source.get(record["name"], record["name"])
        rows.append(row)
    return rows


def _run_step(ctx, step: dict[str, Any], names: Mapping[str, str]) -> dict[str, Any]:
    op = REGISTRY.get(step["op"])
    if op.effect not in logic.ALLOWED_EFFECTS:
        return {"op": step["op"], "ok": False, "message": f"效果为 {op.effect}，小队中不允许"}
    result = REGISTRY.invoke(
        step["op"],
        logic.translate(step.get("params", {}), names),
        ctx,
        actor="agent",
        log_path=_log_path(),
        project_root=_root(),
        sandboxed=True,
    )
    return {"op": step["op"], "ok": result.ok, "message": result.message, "outputs": result.outputs}


def _checked(steps_json: str, what: str) -> list[dict[str, Any]]:
    steps = parse_steps(steps_json)
    check_steps(REGISTRY, steps)
    if what == "verify" and any(not s["op"].startswith("verify.") for s in steps):
        raise ValueError("验证步骤只能使用 verify.* 操作")
    return steps


def _assign_op(ctx, v):
    steps = _checked(v["steps_json"], "steps")
    groups = logic.assign(steps, v["roles"])
    return Result(
        True,
        f"{len(groups)} 个角色",
        {"roles": [{"role": f"r{i}", "steps": g} for i, g in enumerate(groups, 1)]},
    )


def _run_op(ctx, v):
    origin = ctx.scene
    if origin.get(observe.SANDBOX):
        raise ValueError("沙盒中不能再开小队")
    steps = _checked(v["steps_json"], "steps")
    for step in steps:
        effect = REGISTRY.get(step["op"]).effect
        if effect not in logic.ALLOWED_EFFECTS:
            raise ValueError(f"{step['op']} 的效果为 {effect}，小队中不允许")
    verify = _checked(v["verify_json"], "verify") if v["verify_json"] else []
    base = _records(origin)
    versions = logic.versions(base)
    version = logic.input_version(versions)
    run_id = logic.new_run_id()
    win = getattr(ctx, "window", None) or bpy.context.window
    handoffs = []
    for index, group in enumerate(logic.assign(steps, v["roles"]), start=1):
        role = f"r{index}"
        sandbox = observe.copy_scene(origin, f"{origin.name}__{run_id}_{role}", win)
        names = {o.get(observe.SOURCE, o.name): o.name for o in sandbox.objects}
        sub = SandboxContext(sandbox, win)
        rows, step_ok, evidence = [], True, []
        with _pinned(win, sandbox):
            for step in group:
                row = _run_step(sub, step, names)
                rows.append(row)
                if not row["ok"]:
                    step_ok = False
                    break
            if step_ok:
                evidence = [_run_step(sub, check, names) for check in verify]
        handoff = logic.Handoff(
            role=role,
            sandbox=sandbox.name,
            input_version=version,
            input_objects=versions,
            steps=rows,
            changed=logic.changed_versions(versions, logic.versions(_records(sandbox))),
        )
        handoffs.append(logic.judge(handoff, step_ok, evidence))
    state = {
        "run_id": run_id,
        "origin": origin.name,
        "input_version": version,
        "handoffs": [h.to_dict() for h in handoffs],
    }
    _save(state)
    passed = sum(h.accepted for h in handoffs)
    return Result(
        True,
        f"小队 {run_id}：{passed}/{len(handoffs)} 份交接通过验证",
        {"run_id": run_id, "input_version": version, "handoffs": state["handoffs"]},
    )


def _handoffs_op(ctx, v):
    state = _load(v["run_id"])
    return Result(True, f"小队 {state['run_id']}", state)


def _drop_scene(scene: bpy.types.Scene) -> None:
    children = list(scene.collection.children_recursive)
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.scenes.remove(scene)
    for coll in children:
        if coll.users == 0 and coll.name in bpy.data.collections:
            bpy.data.collections.remove(coll)


def _apply(origin: bpy.types.Scene, sandbox: bpy.types.Scene, names: list[str]) -> None:
    """Replace the origin's objects named in names with the sandbox's versions; a missing one is removed."""
    existing = {o.name: o for o in origin.objects}
    incoming = {o.get(observe.SOURCE, o.name): o for o in sandbox.objects}
    for name in names:
        if name in existing:
            bpy.data.objects.remove(existing[name], do_unlink=True)
    for name in names:
        obj = incoming.get(name)
        if obj is None:
            continue
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        origin.collection.objects.link(obj)
        if observe.SOURCE in obj:
            del obj[observe.SOURCE]
        obj.name = name


def _merge_op(ctx, v):
    origin = ctx.scene
    state = _load(v["run_id"])
    handoffs = [logic.Handoff.from_dict(h) for h in state["handoffs"]]
    merged_names: set[str] = set()
    merged, skipped = [], []
    for handoff in handoffs:
        if handoff.status == "merged":
            continue
        if not handoff.accepted:
            skipped.append({"role": handoff.role, "reason": handoff.reason or "未通过验证"})
            continue
        clash = sorted(set(handoff.changed) & merged_names)
        if clash:
            handoff.status, handoff.reason = "conflict", f"与已合并的小队冲突：{', '.join(clash)}"
        else:
            current = logic.versions(_records(origin))
            expected = {name: handoff.input_objects.get(name) for name in handoff.changed}
            handoff.reason = logic.stale_reason(expected, current)
            handoff.status = "stale" if handoff.reason else "merged"
        if handoff.status != "merged":
            skipped.append({"role": handoff.role, "reason": handoff.reason})
            continue
        sandbox = bpy.data.scenes.get(handoff.sandbox)
        if sandbox is None:
            handoff.status, handoff.reason = "stale", "沙盒已不存在"
            skipped.append({"role": handoff.role, "reason": handoff.reason})
            continue
        _apply(origin, sandbox, handoff.changed)
        _drop_scene(sandbox)
        merged_names |= set(handoff.changed)
        merged.append(handoff.role)
    state["handoffs"] = [h.to_dict() for h in handoffs]
    _save(state)
    tidied = None
    if merged_names and prefs.auto_tidy():
        tidied = tidy.tidy_objects(
            origin, [origin.objects[n] for n in sorted(merged_names) if n in origin.objects]
        )
    return Result(
        True, f"已合并 {len(merged)} 份交接", {"merged": merged, "skipped": skipped, "tidied": tidied}
    )


def _discard_op(ctx, v):
    state = _load(v["run_id"])
    dropped = []
    for raw in state["handoffs"]:
        handoff = logic.Handoff.from_dict(raw)
        sandbox = bpy.data.scenes.get(handoff.sandbox)
        if sandbox is not None:
            _drop_scene(sandbox)
        if handoff.status != "merged":
            handoff.status = "discarded"
        dropped.append(handoff.role)
        raw.update(handoff.to_dict())
    _save(state)
    return Result(True, f"已丢弃小队 {v['run_id']}", {"discarded": dropped})


_STEPS = Param("steps_json", "str", "步骤（JSON 数组，每项 op 与 params）", required=True)
_ROLES = Param("roles", "int", "角色数", default=3, min=1, max=logic.MAX_ROLES)
_RUN = Param("run_id", "str", "小队编号", required=True)

_OPS = [
    Operation(
        id="squad.assign",
        label="分配小队",
        description="按目标对象把步骤分给角色，不改场景",
        params=(_STEPS, _ROLES),
        run=_assign_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="squad.run",
        label="开小队",
        description="每个角色在沙盒副本中执行步骤并运行验证，结果存为交接记录；工作场景不变",
        params=(
            _STEPS,
            Param("verify_json", "str", "验证步骤（JSON，仅 verify.*）", default=""),
            _ROLES,
        ),
        run=_run_op,
        effect="undoable",
    ),
    Operation(
        id="squad.handoffs",
        label="交接记录",
        description="查看小队的交接：输入版本、步骤、验证证据、改动的物体",
        params=(_RUN,),
        run=_handoffs_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="squad.merge",
        label="合并交接",
        description="把通过验证且输入版本仍然匹配的交接合并回工作场景",
        params=(_RUN,),
        run=_merge_op,
        effect="merges",
    ),
    Operation(
        id="squad.discard",
        label="丢弃小队",
        description="删除小队未合并的沙盒，工作场景不变",
        params=(_RUN,),
        run=_discard_op,
        undo=False,
        effect="destructive",
    ),
]

for _op in _OPS:
    REGISTRY.add(_op)
