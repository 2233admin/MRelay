"""Demo narration: non-human results become viewport steps while narration is on."""

from types import SimpleNamespace

import pytest

bpy = pytest.importorskip("bpy")

from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402


def run(ident, raw=None, actor="human"):
    ctx = SimpleNamespace(scene=bpy.data.scenes["Scene"], window=None)
    return REGISTRY.invoke(
        ident,
        raw or {},
        ctx,
        actor=actor,
        log_path=prefs.project_root() / ".mrelay" / "runs.jsonl",
        project_root=prefs.project_root(),
    )


@pytest.fixture(autouse=True)
def fresh(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    scene = bpy.data.scenes["Scene"]
    scene.mr_demo.steps.clear()
    yield
    run("interaction.narrate", {"enabled": False})


def test_narration_records_agent_result_as_step():
    assert run("interaction.narrate", {"enabled": True}).ok
    before = len(bpy.data.scenes["Scene"].mr_demo.steps)
    assert run("observe.objects", actor="agent").ok
    steps = bpy.data.scenes["Scene"].mr_demo.steps
    assert len(steps) > before
    assert any(step.message.endswith("：完成") for step in steps[before:])


def test_human_actions_are_not_narrated():
    run("interaction.narrate", {"enabled": True})
    before = len(bpy.data.scenes["Scene"].mr_demo.steps)
    assert run("observe.objects", actor="human").ok
    assert len(bpy.data.scenes["Scene"].mr_demo.steps) == before


def test_narration_off_records_nothing():
    run("interaction.narrate", {"enabled": False})
    before = len(bpy.data.scenes["Scene"].mr_demo.steps)
    assert run("observe.objects", actor="agent").ok
    assert len(bpy.data.scenes["Scene"].mr_demo.steps) == before
