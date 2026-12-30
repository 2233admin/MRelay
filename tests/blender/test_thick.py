"""Foam and poured stuff: it sits where it was put, goes with the surface, grows, and comes off whole."""

import bpy
import numpy as np
import pytest
from mathutils import Vector

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import real_size, thick


@pytest.fixture(autouse=True)
def _scene(enabled):
    for kind in ("objects", "meshes", "materials", "node_groups"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    bpy.context.scene.pop(real_size.METRE, None)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, segments=48, ring_count=32)
    bpy.context.object.name = "Ball"
    spot = bpy.data.objects.new("Spot", None)
    spot.location = (0, -0.03, 0.045)
    bpy.context.scene.collection.objects.link(spot)
    yield


def _run(op, **how):
    out = REGISTRY.invoke(op, {"objects": "Ball", "at": "Spot"} | how, bpy.context, actor="human")
    bpy.context.view_layer.update()
    return out


def _made():
    return next(o for o in bpy.data.objects if thick.MARK in o)


def _points(obj=None):
    obj = obj or _made()
    obj.update_tag()
    bpy.context.view_layer.update()
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def _dial(value):
    mod = _made().modifiers[0]
    key = next(i.identifier for i in mod.node_group.interface.items_tree if i.name == thick.HOW_MUCH)
    getattr(mod.properties.inputs, key).value = value


@pytest.mark.parametrize("name", list(thick.POURS))
def test_it_runs_down_the_surface_and_farther_with_time(name):
    assert _run("lookdev.pour", preset=name, amount=0.05).ok
    low = []
    for much in (0.05, 0.4, 1.0):
        _dial(much)
        points = _points()
        low.append(points[:, 2].min())
        far = np.linalg.norm(points, axis=1)
        beside = far[points[:, 2] > -0.04]  # below it may hang
        assert far.min() > 0.044 and beside.max() < 0.068  # on the ball, neither in it nor off it
    assert low[0] > low[1] + 0.003 and low[1] > low[2] + 0.003


def test_under_a_ledge_it_hangs_straight_down():
    ball = bpy.data.objects["Ball"]
    ball.scale = (0.4, 0.4, 0.4)
    bpy.data.objects["Spot"].location = (0, -0.01, 0.018)
    assert _run("lookdev.pour", preset="蜂蜜", far=80.0, wide=8.0).ok
    points = _points()
    assert points[:, 2].min() < -0.025  # below the ball
    hanging = points[points[:, 2] < -0.024]
    assert np.linalg.norm(hanging[:, :2], axis=1).max() < 0.021


def test_foam_piles_up_where_it_was_put_and_shrinks_to_nothing():
    assert _run("lookdev.foam", wide=20.0, high=10.0).ok
    points, spot = _points(), np.array(Vector((0, -0.03, 0.045)).normalized() * 0.05)
    assert np.linalg.norm(points - spot, axis=1).max() < 0.045
    high = np.linalg.norm(points, axis=1).max() - 0.05
    assert 0.006 < high < 0.016
    _dial(0.0)
    assert len(_points()) == 0


@pytest.mark.parametrize("op", ["lookdev.foam", "lookdev.pour"])
def test_it_goes_with_the_thing_below(op):
    assert _run(op).ok
    before, ball = _points(), bpy.data.objects["Ball"]
    ball.shape_key_add(name="rest")
    moved = ball.shape_key_add(name="moved")
    for point in moved.data:
        point.co.x += 0.1
    moved.value = 1.0
    after = _points()
    assert after.mean(axis=0) - before.mean(axis=0) == pytest.approx([0.1, 0, 0], abs=1e-3)


def test_it_comes_off_and_leaves_nothing():
    kinds = ("objects", "meshes", "materials")
    before = [len(getattr(bpy.data, k)) for k in kinds]
    assert _run("lookdev.foam").ok and _run("lookdev.pour").ok
    assert _run("lookdev.foam", remove=True).outputs["removed"] == 2
    assert [len(getattr(bpy.data, k)) for k in kinds] == before


def test_a_place_that_is_not_there_is_named():
    assert "没有这些物体" in _run("lookdev.pour", at="Nowhere").message
