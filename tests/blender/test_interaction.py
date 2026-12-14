"""Annotation and replay operations; selection must never change (ported from the old interaction test)."""

import itertools
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import pytest
from bpy_extras import anim_utils
from mathutils import Vector

from mrelay.core.ops import REGISTRY
from mrelay.interaction import logic, overlay
from mrelay.interaction.ops import advance
from mrelay.interaction.overlay import visible_steps, world_point


def _playing(scene):
    return logic.playback(scene.as_pointer()).playing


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
    assert cfg.index == index and not _playing(scene)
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


def test_replay_ticks_write_scene_only_on_step_change(enabled):
    ctx = bpy.context
    scene = ctx.scene
    cfg = scene.mr_demo
    _run("interaction.clear_steps")
    for role, name in zip(logic.ROLES[:4], ["Cube", "Camera", "Light", "Cube"], strict=True):
        _run("interaction.cue_object", role=role, message=role, object=name)
    _run("interaction.play", speed="1", duration=0.5)

    fired = []

    def count(_scene, depsgraph=None):
        fired.append(1)

    bpy.app.handlers.depsgraph_update_post.append(count)
    indices = []
    try:
        for _ in range(120):
            advance(ctx, 1 / 30)
            ctx.evaluated_depsgraph_get().update()
            indices.append(cfg.index)
    finally:
        bpy.app.handlers.depsgraph_update_post.remove(count)
    changes = sum(1 for before, after in itertools.pairwise(indices) if before != after)
    assert changes == len(cfg.steps) - 1
    assert len(fired) <= changes
    assert not _playing(scene)


def test_label_fitting_is_cached(enabled):
    overlay._fitted.cache_clear()
    first = overlay._fitted("字" * 300, 13, 200.0)
    assert first.endswith("…")
    assert overlay._fitted("字" * 300, 13, 200.0) == first
    assert overlay._fitted.cache_info().hits == 1


def _z_fcurves(obj):
    channelbag = anim_utils.animdata_get_channelbag_for_assigned_slot(obj.animation_data)
    return {(curve.data_path, curve.array_index): curve for curve in channelbag.fcurves}


def _select_only(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def test_drop_in_lands_at_rest_and_touches_only_z(enabled):
    ctx = bpy.context
    cube = ctx.scene.objects["Cube"]
    cube.animation_data_clear()
    cube.location = (0.5, -1.0, 0.25)
    cube.keyframe_insert("location", index=0, frame=1)
    cube.location.x = 4.0
    cube.keyframe_insert("location", index=0, frame=200)
    before = {key: [tuple(k.co) for k in c.keyframe_points] for key, c in _z_fcurves(cube).items()}
    rest = float(cube.location.z)
    _select_only(cube)
    result = REGISTRY.invoke(
        "interaction.drop_in",
        {"height": 1.0, "start_frame": 10, "stagger": 0.0, "focus": False},
        ctx,
        actor="human",
    )
    assert result.ok, result.message
    start, end = result.outputs["frames"]
    assert start == 10 and result.outputs["objects"] == ["Cube"]

    curves = _z_fcurves(cube)
    assert set(curves) - set(before) == {("location", 2)}
    for key, keys in before.items():
        assert [tuple(k.co) for k in curves[key].keyframe_points] == keys
    z = curves[("location", 2)]
    assert z.evaluate(end) == rest
    assert min(z.evaluate(frame) for frame in range(start, end + 1)) >= rest
    assert z.evaluate(start) == pytest.approx(rest + 1.0, abs=1e-6)
    assert all(point.interpolation == "LINEAR" for point in z.keyframe_points if start <= point.co[0] <= end)


def test_drop_in_auto_height_uses_world_bbox(enabled):
    ctx = bpy.context
    cube = ctx.scene.objects["Cube"]
    cube.animation_data_clear()
    cube.location = (0.0, 0.0, 0.0)
    cube.scale = (1.0, 1.0, 1.0)
    _select_only(cube)
    result = REGISTRY.invoke("interaction.drop_in", {"start_frame": 30, "focus": False}, ctx, actor="human")
    assert result.ok, result.message
    z = _z_fcurves(cube)[("location", 2)]
    assert z.evaluate(30) == pytest.approx(4.0, abs=1e-5)


def test_drop_in_refuses_without_selection(enabled):
    bpy.ops.object.select_all(action="DESELECT")
    result = REGISTRY.invoke("interaction.drop_in", {"focus": False}, bpy.context, actor="human")
    assert not result.ok and "请先选中" in result.message


def test_steps_survive_save_and_reload(enabled):
    _run("interaction.clear_steps")
    _run("interaction.cue_object", role="建模", message="持久", object="Cube")
    with TemporaryDirectory() as root:
        dest = str(Path(root) / "demo.blend")
        bpy.ops.wm.save_as_mainfile(filepath=dest, copy=True)
        bpy.ops.wm.open_mainfile(filepath=dest, load_ui=False)
        cfg = bpy.context.scene.mr_demo
        assert len(cfg.steps) == 1 and cfg.steps[0].obj.name == "Cube"
        assert not _playing(bpy.context.scene) and not cfg.recording
