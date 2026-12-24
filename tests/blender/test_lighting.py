"""Lighting operations in Blender's background build."""

from math import pi

import bpy
import pytest
from mathutils import Vector

from mrelay.core.ops import REGISTRY
from mrelay.lighting import logic


def _run(op, **params):
    return REGISTRY.invoke(op, params, bpy.context, actor="human")


def _axis(obj):
    return obj.matrix_world.to_3x3() @ Vector((0, 0, -1))


@pytest.fixture
def subject(enabled):
    scene = bpy.context.scene
    cube = scene.objects["Cube"]
    cube.location = (3, 2, -1)
    cube.scale = (1.5, 0.7, 0.3)
    cube.rotation_euler.z = 0.5
    bpy.ops.object.select_all(action="DESELECT")
    cube.select_set(True)
    bpy.context.view_layer.objects.active = cube
    bpy.context.view_layer.update()
    return cube


def test_three_point_aims_at_subject_and_rerun_replaces(subject):
    scene = bpy.context.scene
    result = _run("lighting.three_point", subject=subject.name)
    assert result.ok, result.message
    names = result.outputs["objects"]
    assert names == ["Lighting Key", "Lighting Fill", "Lighting Rim"]
    collection = bpy.data.collections["MRelay Lights"]
    assert {o.name for o in collection.objects} == set(names)
    centre = subject.matrix_world.translation
    for name in names:
        light = scene.objects[name]
        want = (centre - light.location).normalized()
        assert (_axis(light) - want).length < 1e-4, name
    key, fill = scene.objects["Lighting Key"], scene.objects["Lighting Fill"]
    assert key.data.energy / fill.data.energy == pytest.approx(2.0, rel=1e-6)
    assert key.data.type == "AREA"
    radius = max((subject.matrix_world @ Vector(c) - centre).length for c in subject.bound_box)
    for name in names:
        assert (scene.objects[name].location - centre).length == pytest.approx(2.5 * radius, rel=1e-6)

    again = _run("lighting.three_point", subject=subject.name, key_angle=30, color_temperature=3200)
    assert again.ok, again.message
    assert again.outputs["objects"] == names
    assert len(collection.objects) == 3
    assert not [o for o in bpy.data.objects if o.name.startswith("Lighting") and o.name not in names]
    assert not [light for light in bpy.data.lights if light.users == 0]


def test_three_point_refuses_without_subject(enabled):
    bpy.ops.object.select_all(action="DESELECT")
    assert not _run("lighting.three_point").ok


def test_three_point_sun_uses_strength(subject):
    result = _run("lighting.three_point", subject=subject.name, light_type="SUN", key_power=0)
    assert result.ok, result.message
    assert bpy.data.objects["Lighting Key"].data.energy == pytest.approx(logic.SUN_STRENGTH)


def test_add_light_aims_and_sets_properties(subject):
    scene = bpy.context.scene
    result = _run(
        "lighting.add_light",
        type="SPOT",
        name="Window",
        x=-4,
        y=-3,
        z=5,
        aim_at=subject.name,
        power=800,
        color="#ffa040",
        spot_size=60,
        blend=0.3,
        shadow_soft_size=0.1,
    )
    assert result.ok, result.message
    light = scene.objects[result.outputs["object"]]
    assert light.data.type == "SPOT" and light.data.energy == pytest.approx(800)
    assert light.data.spot_size == pytest.approx(60 * pi / 180)
    assert light.location == Vector((-4, -3, 5))
    want = (subject.matrix_world.translation - light.location).normalized()
    assert (_axis(light) - want).length < 1e-4
    assert list(light.data.color) == pytest.approx(list(logic.linear(logic.parse_hex("#ffa040"))), abs=1e-6)


def test_add_light_refuses_unknown_target_and_bad_colour(subject):
    assert not _run("lighting.add_light", aim_at="No Such Object").ok
    assert not _run("lighting.add_light", color="orange").ok


def test_world_strength_and_listing(subject):
    scene = bpy.context.scene
    assert _run("lighting.three_point", subject=subject.name).ok
    listed = _run("lighting.list")
    assert listed.ok
    names = {row["name"] for row in listed.outputs["lights"]}
    assert {"Lighting Key", "Lighting Fill", "Lighting Rim"} <= names
    world = scene.world
    result = _run("lighting.set_world_strength", strength=2.5)
    assert result.ok, result.message
    backgrounds = [n for n in world.node_tree.nodes if n.type == "BACKGROUND"]
    assert backgrounds and all(n.inputs["Strength"].default_value == pytest.approx(2.5) for n in backgrounds)
