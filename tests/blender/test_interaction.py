"""Annotation and replay operations; selection must never change (ported from the old interaction test)."""

from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector

from mrelay.core.ops import REGISTRY
from mrelay.interaction import logic
from mrelay.interaction.ops import advance
from mrelay.interaction.overlay import visible_steps, world_point


def _run(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert result.ok, (op, result.message)
    return result


def test_annotations_replay_without_touching_selection(enabled):
    ctx = bpy.context
    scene = ctx.scene
    cfg = scene.mr_demo
    cube = scene.objects["Cube"]
    bpy.ops.object.select_all(action="DESELECT")
    cube.select_set(True)
    ctx.view_layer.objects.active = cube
    selection = [obj.name for obj in ctx.selected_objects]

    for role, name in zip(logic.ROLES, ["Cube", "Camera", "Light", "Cube", "Cube"], strict=False):
        _run("interaction.cue_object", role=role, message=role + " 测试", object=name)
    assert len(visible_steps(cfg)) == 5
    assert [obj.name for obj in ctx.selected_objects] == selection

    _run("interaction.play", speed="4", duration=0.5)
    advance(ctx, 0.3)
    _run("interaction.pause")
    index = cfg.index
    advance(ctx, 4)
    assert cfg.index == index and not cfg.playing
    _run("interaction.resume")
    advance(ctx, 0.6)
    assert cfg.index >= 1
    _run("interaction.stop")
    assert not cfg.show and len(cfg.steps) == 5

    _run("interaction.jump_to_step", index=2, animate=False)
    assert not REGISTRY.invoke("interaction.focus_step", {"index": 2}, ctx, actor="human").ok
    assert [obj.name for obj in ctx.selected_objects] == selection

    _run("interaction.clear_steps")
    _run("interaction.set_recording", enabled=True, role="建模", message="")
    assert len(cfg.steps) == 1
    _run("interaction.set_recording", enabled=False, role="建模", message="")
    assert not cfg.recording

    _run("interaction.cue_point", role="导出", message="空间点", x=1.0, y=2.0, z=3.0)
    assert tuple(world_point(cfg.steps[-1])) == (1.0, 2.0, 3.0)
    _run("interaction.remove_step", index=len(cfg.steps) - 1)
    assert len(cfg.steps) == 1
    assert [obj.name for obj in ctx.selected_objects] == selection
    assert logic.drag_point((0, 0), (2, 4), 0.5) == (1, 2)


def test_pointer_pin_uses_scene_raycast_and_keeps_selection(enabled):
    ctx = bpy.context
    scene = ctx.scene
    cube = scene.objects["Cube"]
    cube.location = (3, 0, 0)
    ctx.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    area = next(a for a in ctx.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    with ctx.temp_override(area=area, region=region):
        from bpy_extras import view3d_utils as utils

        origin, vector = utils.region_2d_to_origin_3d, utils.region_2d_to_vector_3d
        try:
            utils.region_2d_to_origin_3d = lambda *args: Vector((3, 0, 6))
            utils.region_2d_to_vector_3d = lambda *args: Vector((0, 0, -1))
            result = REGISTRY.invoke(
                "interaction.pin_at_pointer",
                {"role": "建模", "message": "", "x": 20, "y": 30},
                ctx,
                actor="human",
            )
        finally:
            utils.region_2d_to_origin_3d, utils.region_2d_to_vector_3d = origin, vector
    assert result.ok, result.message
    assert scene.mr_demo.steps[-1].obj == cube
    assert not cube.select_get()


def test_steps_survive_save_and_reload(enabled):
    _run("interaction.clear_steps")
    _run("interaction.cue_object", role="建模", message="持久", object="Cube")
    with TemporaryDirectory() as root:
        dest = str(Path(root) / "demo.blend")
        bpy.ops.wm.save_as_mainfile(filepath=dest, copy=True)
        bpy.ops.wm.open_mainfile(filepath=dest, load_ui=False)
        cfg = bpy.context.scene.mr_demo
        assert len(cfg.steps) == 1 and cfg.steps[0].obj.name == "Cube"
        assert not cfg.playing and not cfg.recording
