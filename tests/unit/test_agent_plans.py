import json
from types import SimpleNamespace

import pytest

from mrelay.agent import logic, ops  # noqa: F401  registers plan operations
from mrelay.agent import runtime as runtime_mod
from mrelay.agent.runtime import Runtime
from mrelay.core import audit, egress, procenv
from mrelay.core.ops import REGISTRY, Operation, Param, Result

BUMPS = []
if "test.bump" not in {op.id for op in REGISTRY.all()}:
    REGISTRY.add(
        Operation(
            id="test.bump",
            label="bump",
            description="record a bump",
            params=(Param("n", "int", "n", required=True, min=0, max=9),),
            run=lambda ctx, v: BUMPS.append(v["n"]) or Result(True, "bumped"),
        )
    )
if "test.fail" not in {op.id for op in REGISTRY.all()}:
    REGISTRY.add(
        Operation(id="test.fail", label="f", description="f", run=lambda ctx, v: Result(False, "nope"))
    )
if "test.secret" not in {op.id for op in REGISTRY.all()}:
    REGISTRY.add(
        Operation(id="test.secret", label="s", description="s", agent=False, run=lambda ctx, v: Result(True))
    )


@pytest.fixture
def ctx(tmp_path):
    runtime = Runtime(project_root=tmp_path, egress=egress.Policy(), processes=procenv.Policy(), llm_port=1)
    runtime_mod.set_runtime(runtime)
    yield SimpleNamespace(log_path=runtime.log_path, project_root=tmp_path)
    runtime_mod.set_runtime(None)


def invoke(ctx, ident, raw, actor):
    return REGISTRY.invoke(ident, raw, ctx, actor=actor, log_path=ctx.log_path, project_root=ctx.project_root)


def propose(ctx, steps):
    result = invoke(ctx, "plan.propose", {"title": "t", "steps_json": json.dumps(steps)}, "agent")
    assert result.ok, result.message
    return result.outputs["plan_id"]


def state(ctx, plan_id):
    return logic.derive(audit.read(ctx.log_path))[plan_id]


def test_agent_cannot_approve(ctx):
    plan_id = propose(ctx, [{"op": "test.bump", "params": {"n": 1}}])
    assert not invoke(ctx, "plan.approve", {"plan_id": plan_id}, "agent").ok
    assert state(ctx, plan_id).status == "proposed"


def test_run_requires_approval_then_runs_steps(ctx):
    BUMPS.clear()
    plan_id = propose(ctx, [{"op": "test.bump", "params": {"n": 1}}, {"op": "test.bump", "params": {"n": 2}}])
    assert not invoke(ctx, "plan.run_next", {"plan_id": plan_id}, "agent").ok
    assert invoke(ctx, "plan.approve", {"plan_id": plan_id}, "human").ok
    assert invoke(ctx, "plan.run_next", {"plan_id": plan_id}, "agent").ok
    assert invoke(ctx, "plan.run_next", {"plan_id": plan_id}, "agent").ok
    assert BUMPS == [1, 2]
    plan = state(ctx, plan_id)
    assert plan.status == "done" and plan.cursor == 2
    assert len(logic.replay(audit.read(ctx.log_path), plan_id)) == 2


def test_pause_and_takeover_stop_the_agent(ctx):
    BUMPS.clear()
    plan_id = propose(ctx, [{"op": "test.bump", "params": {"n": 3}}])
    invoke(ctx, "plan.approve", {"plan_id": plan_id}, "human")
    invoke(ctx, "plan.pause", {"plan_id": plan_id}, "human")
    assert not invoke(ctx, "plan.run_next", {"plan_id": plan_id}, "agent").ok
    invoke(ctx, "plan.resume", {"plan_id": plan_id}, "human")
    invoke(ctx, "plan.takeover", {"plan_id": plan_id}, "human")
    assert not invoke(ctx, "plan.resume", {"plan_id": plan_id}, "human").ok
    assert not invoke(ctx, "plan.run_next", {"plan_id": plan_id}, "agent").ok
    assert BUMPS == [] and state(ctx, plan_id).owner == "human"


def test_plan_rejects_human_only_and_plan_steps(ctx):
    for op in ("test.secret", "plan.approve"):
        assert not invoke(
            ctx, "plan.propose", {"title": "x", "steps_json": json.dumps([{"op": op}])}, "agent"
        ).ok
    assert not invoke(
        ctx,
        "plan.propose",
        {"title": "x", "steps_json": json.dumps([{"op": "test.bump", "params": {"n": 99}}])},
        "agent",
    ).ok


def test_failed_step_marks_plan_failed(ctx):
    plan_id = propose(ctx, [{"op": "test.fail"}, {"op": "test.bump", "params": {"n": 4}}])
    invoke(ctx, "plan.approve", {"plan_id": plan_id}, "human")
    assert not invoke(ctx, "plan.run_next", {"plan_id": plan_id}, "agent").ok
    assert state(ctx, plan_id).status == "failed"
    assert not invoke(ctx, "plan.run_next", {"plan_id": plan_id}, "agent").ok


def test_agent_invoke_refuses_non_agent_ops(ctx):
    result = logic.agent_invoke(
        REGISTRY, "test.secret", {}, ctx, log_path=ctx.log_path, project_root=ctx.project_root
    )
    assert not result.ok and "not an agent operation" in result.message


def test_parse_steps_rejects_bad_shapes():
    with pytest.raises(ValueError):
        logic.parse_steps("[]")
    with pytest.raises(ValueError):
        logic.parse_steps(json.dumps([{"op": "x", "extra": 1}]))


def test_agent_paths_stay_in_project(ctx, tmp_path):
    REGISTRY.add(
        Operation(
            id="test.open",
            label="o",
            description="open",
            params=(Param("path", "path", "p", required=True),),
            run=lambda c, v: Result(True, "opened"),
        )
    ) if "test.open" not in {op.id for op in REGISTRY.all()} else None
    inside = tmp_path / "a.txt"
    assert REGISTRY.invoke("test.open", {"path": str(inside)}, ctx, actor="agent", project_root=tmp_path).ok
    outside = tmp_path.parent / "elsewhere.txt"
    assert not REGISTRY.invoke(
        "test.open", {"path": str(outside)}, ctx, actor="agent", project_root=tmp_path
    ).ok
