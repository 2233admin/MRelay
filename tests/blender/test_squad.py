"""Squad runs in sandbox copies: handoffs, verify evidence, stale refusal, merge (background Blender)."""

import json
from types import SimpleNamespace

import pytest

bpy = pytest.importorskip("bpy")

from mrelay.agent.observe import ops as obs  # noqa: E402
from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402

WORK = "Scene"
NAMING = json.dumps([{"op": "verify.naming", "params": {"pattern": ".+"}}])
BEVEL_CUBE = [{"op": "geometry.apply_modifier", "params": {"object": "Cube", "modifier": "Bevel"}}]
SPHERE = {"op": "geometry.add_primitive", "params": {"shape": "sphere", "pos_x": 3.0}}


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


def squad(steps, verify=NAMING, roles=2):
    raw = {"steps_json": json.dumps(steps), "roles": roles}
    if verify:
        raw["verify_json"] = verify
    result = run("squad.run", raw)
    assert result.ok, result.message
    return result.outputs


@pytest.fixture(autouse=True)
def cube_with_bevel(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    cube = work().objects["Cube"]
    cube.modifiers.new("Bevel", "BEVEL").width = 0.1
    yield


def sandboxes():
    return [s.name for s in bpy.data.scenes if s.get(obs.SANDBOX)]


def test_verified_handoffs_merge_back_and_sandboxes_go():
    out = squad([SPHERE, *BEVEL_CUBE])
    handoffs = {h["role"]: h for h in out["handoffs"]}
    assert all(h["accepted"] for h in handoffs.values())
    added = handoffs["r1"]["changed"]
    assert len(added) == 1 and handoffs["r2"]["changed"] == ["Cube"]
    assert len(sandboxes()) == 2
    merged = run("squad.merge", {"run_id": out["run_id"]}).outputs
    assert merged["merged"] == ["r1", "r2"] and merged["skipped"] == []
    assert added[0] in work().objects
    assert len(work().objects["Cube"].modifiers) == 0
    assert sandboxes() == []


def test_handoff_without_verify_evidence_is_not_merged():
    out = squad([SPHERE], verify="")
    assert out["handoffs"][0]["accepted"] is False
    assert out["handoffs"][0]["reason"] == "没有验证证据"
    merged = run("squad.merge", {"run_id": out["run_id"]}).outputs
    assert merged["merged"] == [] and merged["skipped"][0]["role"] == "r1"
    assert len(work().objects) == 3


def test_origin_edit_after_dispatch_makes_handoff_stale():
    out = squad(BEVEL_CUBE, roles=1)
    work().objects["Cube"].location.x += 1.0
    merged = run("squad.merge", {"run_id": out["run_id"]}).outputs
    assert merged["merged"] == []
    assert "被修改" in merged["skipped"][0]["reason"]
    assert len(sandboxes()) == 1


def test_squad_refuses_destructive_steps():
    raw = {"steps_json": json.dumps([{"op": "scene.collection_remove", "params": {"name": "Collection"}}])}
    result = run("squad.run", raw)
    assert result.ok is False and "不允许" in result.message


def test_discard_removes_unmerged_sandboxes():
    out = squad([SPHERE, *BEVEL_CUBE])
    assert len(sandboxes()) == 2
    assert run("squad.discard", {"run_id": out["run_id"]}).ok is True
    assert sandboxes() == []
    assert len(work().objects) == 3


def test_assign_splits_by_target():
    raw = {"steps_json": json.dumps([SPHERE, *BEVEL_CUBE]), "roles": 3}
    groups = run("squad.assign", raw).outputs["roles"]
    assert [g["role"] for g in groups] == ["r1", "r2"]
