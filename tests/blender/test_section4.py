"""Sub-agents on top of squad: spawn, steer, wait, list, cancel; role presets and project role memory."""

import json
from types import SimpleNamespace

import pytest

bpy = pytest.importorskip("bpy")

from mrelay.agent.observe import ops as obs  # noqa: E402
from mrelay.agent.squad import roles  # noqa: E402
from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402

WORK = "Scene"
SPHERE = {"op": "geometry.add_primitive", "params": {"shape": "sphere", "pos_x": 3.0}}
NAMING = json.dumps([{"op": "verify.naming", "params": {"pattern": ".+"}}])


def work():
    return bpy.data.scenes[WORK]


def run(ident, raw=None):
    ctx = SimpleNamespace(scene=work(), window=None)
    return REGISTRY.invoke(
        ident,
        raw or {},
        ctx,
        actor="human",
        log_path=prefs.project_root() / ".mrelay" / "runs.jsonl",
        project_root=prefs.project_root(),
    )


def sandboxes():
    return [s.name for s in bpy.data.scenes if s.get(obs.SANDBOX)]


@pytest.fixture(autouse=True)
def fresh(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    yield
    for name in sandboxes():
        bpy.data.scenes.remove(bpy.data.scenes[name])


def spawn(role="builder", steps=(SPHERE,), run_id=""):
    raw = {"role": role, "steps_json": json.dumps(list(steps))}
    if run_id:
        raw["run_id"] = run_id
    result = run("subagent.spawn", raw)
    assert result.ok, result.message
    return result.outputs


def test_spawn_registers_pending_and_leaves_scene_alone():
    before = len(work().objects)
    out = spawn()
    assert out["role"] == "builder-1"
    assert len(work().objects) == before
    assert len(sandboxes()) == 1
    listed = run("subagent.list", {"run_id": out["run_id"]}).outputs["subagents"]
    assert listed[0]["status"] == "pending" and listed[0]["preset"] == "builder"


def test_wait_runs_pending_and_verify_judges_it():
    out = spawn(steps=[SPHERE])
    result = run("subagent.wait", {"run_id": out["run_id"]})
    assert result.ok, result.message
    assert result.outputs["finished"][0]["status"] == "rejected"  # no verify checks: no evidence
    out = spawn(steps=[SPHERE], run_id=out["run_id"])
    run("subagent.steer", {"run_id": out["run_id"], "role": out["role"], "steps_json": json.dumps([SPHERE])})
    run("subagent.cancel", {"run_id": out["run_id"], "role": out["role"]})


def test_role_gate_refuses_tool_outside_preset():
    result = run(
        "subagent.spawn",
        {"role": "inspector", "steps_json": json.dumps([SPHERE])},
    )
    assert not result.ok
    assert "不能使用" in result.message


def test_steer_changes_pending_steps_and_refuses_after_wait():
    out = spawn(steps=[SPHERE])
    steer = {
        "run_id": out["run_id"],
        "role": out["role"],
        "steps_json": json.dumps([SPHERE, SPHERE]),
    }
    assert run("subagent.steer", steer).ok
    assert run("subagent.wait", {"run_id": out["run_id"]}).ok
    again = run("subagent.steer", steer)
    assert not again.ok


def test_cancel_drops_sandbox_and_leaves_scene():
    out = spawn()
    assert len(sandboxes()) == 1
    assert run("subagent.cancel", {"run_id": out["run_id"], "role": out["role"]}).ok
    assert sandboxes() == []
    assert "Sphere" not in work().objects


def test_verified_subagent_can_merge_back():
    out = spawn(steps=[SPHERE])
    steer = {
        "run_id": out["run_id"],
        "role": out["role"],
        "steps_json": json.dumps([SPHERE]),
        "verify_json": NAMING,
    }
    assert run("subagent.steer", steer).ok
    assert run("subagent.wait", {"run_id": out["run_id"]}).ok
    merged = run("squad.merge", {"run_id": out["run_id"]})
    assert merged.ok, merged.message
    assert merged.outputs["merged"] == [out["role"]]


def test_role_memory_is_project_scoped_and_round_trips():
    assert run("role.remember", {"role": "inspector", "note": "光照检查用第 12 帧"}).ok
    recalled = run("role.recall", {"role": "inspector"}).outputs["notes"]
    assert recalled[-1]["text"] == "光照检查用第 12 帧"
    assert (prefs.project_root() / ".mrelay" / "memory" / "roles.json").is_file()


def test_every_preset_tool_matches_a_registered_operation():
    ids = [op.id for op in REGISTRY.all()]
    for preset in roles.PRESETS.values():
        for tool in preset.tools:
            assert any(i == tool or (tool.endswith(".") and i.startswith(tool)) for i in ids), tool
