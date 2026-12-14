"""Scheduled drafts run from the Blender timer, one plan per due task, and the timer sleeps when idle."""

import json
import time

import pytest

bpy = pytest.importorskip("bpy")

from mrelay.agent import planner  # noqa: E402
from mrelay.agent import runtime as runtime_mod  # noqa: E402
from mrelay.blender import prefs as prefs_mod  # noqa: E402
from mrelay.core import audit  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.scheduling import logic as sched  # noqa: E402
from mrelay.scheduling import runner  # noqa: E402


@pytest.fixture
def project(tmp_path, monkeypatch):
    prefs = bpy.context.preferences.addons["mrelay"].preferences
    prefs.project_root = str(tmp_path)
    runtime_mod.set_runtime(prefs_mod.runtime())
    monkeypatch.setattr(
        planner, "steps_for", lambda *a, **k: [{"op": "geometry.add_primitive", "params": {}}]
    )
    yield runtime_mod.current()
    if bpy.app.timers.is_registered(runner._tick):
        bpy.app.timers.unregister(runner._tick)


def backdate(root, ident, seconds):
    path = root / ".mrelay" / "schedules.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["tasks"]:
        if row["id"] == ident:
            row["created_at"] = time.time() - seconds
    path.write_text(json.dumps(data), encoding="utf-8")


def drafts(rt):
    return [r for r in audit.read(rt.log_path) if r["op"] == "plan.draft"]


def test_add_and_remove_arm_and_disarm_the_timer(project):
    added = REGISTRY.invoke(
        "scheduling.add",
        {"brief": "每日", "kind": "daily", "at": "23:59", "minutes": 60, "date": "", "day": 0},
        None,
        actor="human",
        log_path=project.log_path,
        project_root=project.project_root,
    )
    assert added.ok and bpy.app.timers.is_registered(runner._tick)
    REGISTRY.invoke(
        "scheduling.remove",
        {"schedule": added.outputs["id"]},
        None,
        actor="human",
        log_path=project.log_path,
        project_root=project.project_root,
    )
    assert not bpy.app.timers.is_registered(runner._tick)


def test_due_schedule_produces_a_plan_draft_run_record(project):
    root = project.project_root
    rule = sched.rule_from("interval", "09:00", 1, "", 0, time.time())
    ident = sched.add(root, "巡检场景", rule)
    backdate(root, ident, 600)
    assert sched.due_now(root, time.time()) == [ident]

    delay = runner._tick()

    assert delay is not None and sched.MIN_DELAY <= delay <= sched.MAX_DELAY
    record = drafts(project)[-1]
    assert record["actor"] == "schedule" and record["ok"] is True
    assert record["params"]["brief"] == "巡检场景"
    assert sched.due_now(root, time.time()) == []


def test_waits_while_a_plan_is_pending_approval(project):
    root = project.project_root
    first = sched.add(root, "第一", sched.rule_from("interval", "09:00", 1, "", 0, time.time()))
    backdate(root, first, 600)
    runner._tick()
    second = sched.add(root, "第二", sched.rule_from("interval", "09:00", 1, "", 0, time.time()))
    backdate(root, second, 600)
    count = len(drafts(project))

    assert runner._tick() == runner.RETRY_SECONDS
    assert len(drafts(project)) == count


def test_paused_scheduler_sleeps(project):
    root = project.project_root
    sched.add(root, "暂停", sched.rule_from("interval", "09:00", 1, "", 0, time.time()))
    REGISTRY.invoke(
        "scheduling.toggle", {}, None, actor="human", log_path=project.log_path, project_root=root
    )
    assert runner._tick() is None
