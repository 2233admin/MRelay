# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/runtime/squad_runtime.py (roles, handoffs)
# and squad_plan.py (assignment)
"""squad.* operations. Each role works in its own sandbox copy; handoffs carry input versions, steps,
verify evidence and the objects they changed. bpy lives here; the rules are in logic.py."""

from __future__ import annotations

import hashlib
import json
import time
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
from . import logic, roles

_LOG = "runs.jsonl"
_MEMORY = "memory/roles.json"
MAX_ROLE_NOTES = 200
MAX_NOTE = 500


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


def _run_step(ctx, step: dict[str, Any], names: Mapping[str, str], preset: str = "") -> dict[str, Any]:
    op = REGISTRY.get(step["op"])
    if op.effect not in logic.ALLOWED_EFFECTS:
        return {"op": step["op"], "ok": False, "message": f"效果为 {op.effect}，小队中不允许"}
    if preset and not roles.allowed(preset, step["op"]):
        return {"op": step["op"], "ok": False, "message": f"角色 {preset} 不能使用 {step['op']}"}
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


def _execute(origin, sandbox, steps, verify, win, preset: str = ""):
    """Run steps in a sandbox, then its verify checks when every step passed: (rows, step_ok, evidence)."""
    names = {o.get(observe.SOURCE, o.name): o.name for o in sandbox.objects}
    sub = SandboxContext(sandbox, win)
    rows, step_ok, evidence = [], True, []
    with _pinned(win, sandbox):
        for step in steps:
            row = _run_step(sub, step, names, preset)
            rows.append(row)
            if not row["ok"]:
                step_ok = False
                break
        if step_ok:
            evidence = [_run_step(sub, check, names) for check in verify]
    return rows, step_ok, evidence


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
        rows, step_ok, evidence = _execute(origin, sandbox, group, verify, win)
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


def _preview_op(ctx, v):
    """Run steps in a throwaway sandbox and report what they would change; the origin is never touched."""
    origin = ctx.scene
    if origin.get(observe.SANDBOX):
        raise ValueError("沙盒中不能预演")
    steps = _checked(v["steps_json"], "steps")
    for step in steps:
        effect = REGISTRY.get(step["op"]).effect
        if effect not in logic.ALLOWED_EFFECTS:
            raise ValueError(f"{step['op']} 的效果为 {effect}，预演中不允许")
    win = getattr(ctx, "window", None) or bpy.context.window
    before = _records(origin)
    sandbox = observe.copy_scene(origin, f"{origin.name}__preview_{logic.new_run_id()}", win)
    try:
        rows, step_ok, _ = _execute(origin, sandbox, steps, [], win)
        after = _records(sandbox)
        out = observe.logic.diff(before, after)
        out["touched"] = logic.changed_versions(logic.versions(before), logic.versions(after))
    finally:
        _drop_scene(sandbox)
    text = (
        f"预演 {len(steps)} 步（未应用）：新增 {len(out['added'])}，删除 {len(out['removed'])}，"
        f"改动 {len(out['touched'])}（含网格与修改器）"
    )
    if not step_ok:
        text += "；有步骤失败"
    return Result(step_ok, text, {"steps": rows, "diff": out, "applied": False})


def _plan_op(ctx, v):
    from .. import runtime as runtime_mod
    from ..scene_context.ops import prompt_for
    from . import brief

    scene = getattr(ctx, "scene", None)
    context = prompt_for(scene) if scene is not None else ""
    planned = brief.plan(REGISTRY, runtime_mod.current(), v["goal"], team=v["team"], context=context)
    return Result(True, f"规划 {planned['roles']} 个角色，{len(planned['steps'])} 步", planned)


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


def _checked_for(preset: str, steps_json: str, verify_json: str = "") -> tuple[list, list]:
    """Steps and checks for a preset: effects must be allowed in a squad and tools inside the preset."""
    roles.preset(preset)
    steps = _checked(steps_json, "steps")
    for step in steps:
        effect = REGISTRY.get(step["op"]).effect
        if effect not in logic.ALLOWED_EFFECTS:
            raise ValueError(f"{step['op']} 的效果为 {effect}，小队中不允许")
        if not roles.allowed(preset, step["op"]):
            raise ValueError(f"角色 {preset} 不能使用 {step['op']}")
    checks = _checked(verify_json, "verify") if verify_json else []
    return steps, checks


def _pending(state: dict[str, Any], role: str) -> tuple[int, logic.Handoff]:
    for index, raw in enumerate(state["handoffs"]):
        if raw["role"] == role:
            return index, logic.Handoff.from_dict(raw)
    raise ValueError(f"没有子代理：{role}")


def _spawn_op(ctx, v):
    origin = ctx.scene
    if origin.get(observe.SANDBOX):
        raise ValueError("沙盒中不能派生子代理")
    steps, checks = _checked_for(v["role"], v["steps_json"], v["verify_json"])
    run_id = v["run_id"] or logic.new_run_id()
    if not logic.valid_run_id(run_id):
        raise ValueError("run_id 无效")
    if v["run_id"] and _state_path(run_id).is_file():
        state = _load(run_id)
        if state["origin"] != origin.name:
            raise ValueError("该小队属于另一个场景")
    else:
        state = {"run_id": run_id, "origin": origin.name, "handoffs": []}
    win = getattr(ctx, "window", None) or bpy.context.window
    versions = logic.versions(_records(origin))
    number = len(state["handoffs"]) + 1
    role = f"{v['role']}-{number}"
    sandbox = observe.copy_scene(origin, f"{origin.name}__{run_id}_{role}", win)
    handoff = logic.Handoff(
        role=role,
        sandbox=sandbox.name,
        input_version=logic.input_version(versions),
        input_objects=versions,
        status="pending",
        preset=v["role"],
        planned=steps,
        checks=checks,
    )
    state["handoffs"].append(handoff.to_dict())
    _save(state)
    return Result(
        True, f"子代理 {role} 已派生，等待执行", {"run_id": run_id, "role": role, "steps": len(steps)}
    )


def _steer_op(ctx, v):
    state = _load(v["run_id"])
    index, handoff = _pending(state, v["role"])
    if handoff.status != "pending":
        raise ValueError(f"{v['role']} 已执行，不能再改指令")
    steps, checks = _checked_for(handoff.preset, v["steps_json"], v["verify_json"])
    handoff.planned, handoff.checks = steps, checks
    state["handoffs"][index] = handoff.to_dict()
    _save(state)
    return Result(
        True, f"{v['role']} 的指令已更新（{len(steps)} 步）", {"role": v["role"], "steps": len(steps)}
    )


def _wait_op(ctx, v):
    origin = ctx.scene
    state = _load(v["run_id"])
    win = getattr(ctx, "window", None) or bpy.context.window
    finished = []
    for index, raw in enumerate(state["handoffs"]):
        handoff = logic.Handoff.from_dict(raw)
        if handoff.status != "pending":
            continue
        sandbox = bpy.data.scenes.get(handoff.sandbox)
        if sandbox is None:
            handoff.status, handoff.reason = "stale", "沙盒已不存在"
        else:
            rows, step_ok, evidence = _execute(
                origin, sandbox, handoff.planned, handoff.checks, win, handoff.preset
            )
            handoff.steps = rows
            handoff.changed = logic.changed_versions(handoff.input_objects, logic.versions(_records(sandbox)))
            logic.judge(handoff, step_ok, evidence)
        state["handoffs"][index] = handoff.to_dict()
        finished.append({"role": handoff.role, "status": handoff.status, "reason": handoff.reason})
    _save(state)
    passed = sum(1 for item in finished if item["status"] == "accepted")
    return Result(
        True,
        f"小队 {v['run_id']}：{len(finished)} 个子代理已完成，{passed} 个通过验证",
        {"finished": finished},
    )


def _subagents_op(ctx, v):
    state = _load(v["run_id"])
    rows = [
        {
            "role": h.role,
            "preset": h.preset,
            "status": h.status,
            "reason": h.reason,
            "planned": len(h.planned),
        }
        for h in (logic.Handoff.from_dict(raw) for raw in state["handoffs"])
    ]
    return Result(True, f"小队 {v['run_id']}：{len(rows)} 个子代理", {"subagents": rows})


def _cancel_op(ctx, v):
    state = _load(v["run_id"])
    index, handoff = _pending(state, v["role"])
    if handoff.status != "pending":
        raise ValueError(f"{v['role']} 已不在等待中")
    sandbox = bpy.data.scenes.get(handoff.sandbox)
    if sandbox is not None:
        _drop_scene(sandbox)
    handoff.status, handoff.reason = "cancelled", "已取消"
    state["handoffs"][index] = handoff.to_dict()
    _save(state)
    return Result(True, f"已取消 {v['role']}", {"role": v["role"]})


def _roles_op(ctx, v):
    return Result(True, f"{len(roles.PRESETS)} 个角色预设", {"roles": roles.catalogue()})


def _memory_path() -> Path:
    return inside(_root() / ".mrelay" / _MEMORY, _root())


def _remember_op(ctx, v):
    roles.preset(v["role"])
    note = v["note"].strip()
    if not note or len(note) > MAX_NOTE:
        raise ValueError(f"备注需为 1 到 {MAX_NOTE} 字")
    path = _memory_path()
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    notes = data.setdefault(v["role"], [])
    if len(notes) >= MAX_ROLE_NOTES:
        raise ValueError(f"{v['role']} 的备注已满 {MAX_ROLE_NOTES} 条")
    notes.append({"text": note, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return Result(True, f"已记入 {v['role']}（共 {len(notes)} 条）", {"count": len(notes)})


def _recall_op(ctx, v):
    roles.preset(v["role"])
    path = _memory_path()
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    notes = data.get(v["role"], [])
    return Result(True, f"{v['role']}：{len(notes)} 条备注", {"notes": notes})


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
        id="subagent.spawn",
        label="派生子代理",
        description="按角色预设在沙盒副本中登记一个子代理的步骤，等待 subagent.wait 执行；工作场景不变",
        params=(
            Param("role", "enum", "角色预设", required=True, choices=tuple(roles.PRESETS)),
            _STEPS,
            Param("verify_json", "str", "验证步骤（JSON，仅 verify.*）", default=""),
            Param("run_id", "str", "已有小队编号（留空则新建）", default=""),
        ),
        run=_spawn_op,
        effect="undoable",
    ),
    Operation(
        id="subagent.steer",
        label="调整子代理",
        description="在子代理执行前替换它的步骤与验证；执行后不能再改",
        params=(
            _RUN,
            Param("role", "str", "子代理编号（如 builder-1）", required=True),
            _STEPS,
            Param("verify_json", "str", "验证步骤（JSON，仅 verify.*）", default=""),
        ),
        run=_steer_op,
        effect="undoable",
    ),
    Operation(
        id="subagent.wait",
        label="等待子代理",
        description="依次执行小队中等待中的子代理并做验证；Blender 单线程，调用即同步完成",
        params=(_RUN,),
        run=_wait_op,
        effect="undoable",
    ),
    Operation(
        id="subagent.list",
        label="列出子代理",
        description="列出小队中每个子代理的角色预设、状态与原因",
        params=(_RUN,),
        run=_subagents_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="subagent.cancel",
        label="取消子代理",
        description="取消一个尚未执行的子代理并删除它的沙盒",
        params=(_RUN, Param("role", "str", "子代理编号", required=True)),
        run=_cancel_op,
        effect="destructive",
    ),
    Operation(
        id="role.list",
        label="角色预设",
        description="列出角色预设：能力、允许使用的操作前缀、默认技能",
        params=(),
        run=_roles_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="role.remember",
        label="记入角色备注",
        description="把一条备注记入本项目的角色记忆（项目级，不随角色人格）",
        params=(
            Param("role", "enum", "角色预设", required=True, choices=tuple(roles.PRESETS)),
            Param("note", "str", "备注（1 到 500 字）", required=True),
        ),
        run=_remember_op,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="role.recall",
        label="读取角色备注",
        description="读取本项目中某个角色预设的备注",
        params=(Param("role", "enum", "角色预设", required=True, choices=tuple(roles.PRESETS)),),
        run=_recall_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="scene.preview_changes",
        label="预演修改",
        description="在一次性沙盒中执行步骤并返回增删改清单，场景不改动（不落地、不进撤销栈）",
        params=(_STEPS,),
        run=_preview_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="squad.plan",
        label="小队规划",
        description="从一句自然语言目标读出小队形态（角色数、并行副本、组队）并由本机模型规划步骤，只返回计划，不执行",
        params=(
            Param("goal", "str", "目标（自然语言，最多 8192 字）", required=True),
            Param("team", "bool", "按团队协作规划", default=False),
        ),
        run=_plan_op,
        undo=False,
        effect="readonly",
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
