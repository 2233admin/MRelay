"""Demo cues from Agent invokes, and the 神之一手 menu wiring."""

import pytest

bpy = pytest.importorskip("bpy")

from mrelay.core.ops import REGISTRY  # noqa: E402  conftest puts src on sys.path
from mrelay.ui import logic as ui_logic  # noqa: E402


def _select_new_cube(name):
    obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    bpy.context.scene.collection.objects.link(obj)
    for other in bpy.context.view_layer.objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    return obj


def test_agent_invoke_adds_cue_and_human_invoke_does_not(enabled):
    scene = bpy.context.scene
    obj = _select_new_cube("CueCube")
    scene.mr_demo.show = True
    before = len(scene.mr_demo.steps)

    human = REGISTRY.invoke("project.list_jobs", {}, bpy.context, actor="human", log_path=None)
    assert human.ok and len(scene.mr_demo.steps) == before

    agent = REGISTRY.invoke("project.list_jobs", {}, bpy.context, actor="agent", log_path=None)
    assert agent.ok
    assert len(scene.mr_demo.steps) == before + 1
    step = scene.mr_demo.steps[-1]
    assert step.obj == obj and step.message == REGISTRY.get("project.list_jobs").label


def test_no_cue_while_demo_display_is_off(enabled):
    scene = bpy.context.scene
    _select_new_cube("QuietCube")
    scene.mr_demo.show = False
    before = len(scene.mr_demo.steps)
    assert REGISTRY.invoke("project.list_jobs", {}, bpy.context, actor="agent", log_path=None).ok
    assert len(scene.mr_demo.steps) == before


def test_context_menu_classes_and_listed_operations_are_registered(enabled):
    assert hasattr(bpy.types, "MRELAY_MT_selection")
    assert hasattr(bpy.types, "MRELAY_OT_agent_from_selection")
    listed = ui_logic.menu_ops(REGISTRY.all())
    assert listed, "the menu should list at least one operation"
    for op in listed:
        assert hasattr(bpy.types, "MRELAY_OT_" + op.id.replace(".", "_")), op.id
    assert not any(op.id.startswith("plan.") for op in listed)
