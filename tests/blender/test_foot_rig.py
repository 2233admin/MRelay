"""Legs that stand: the sole stops at the ground, weight parts the toes, and a foot finds its shoe."""

import bpy
import numpy as np
import pytest

from mrelay.character import foot
from mrelay.core.ops import REGISTRY
from mrelay.lookdev import real_size


@pytest.fixture(autouse=True)
def _leg(enabled):
    """A leg as large as in life: a shaft, a foot, five toes, melted into one skin; its toes point to -Y."""
    for kind in ("objects", "meshes", "armatures", "materials"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    scene = bpy.context.scene
    scene.pop(real_size.METRE, None)
    parts = [((0.1, 0, 0.5), (0.045, 0.045, 0.46)), ((0.1, -0.06, 0.035), (0.04, 0.1, 0.034))]
    parts += [((0.066 + 0.0165 * k, -0.165 + 0.004 * k, 0.014), (0.0066, 0.034, 0.012)) for k in range(5)]
    for at, size in parts:
        if size[2] > 0.1:
            bpy.ops.mesh.primitive_cylinder_add(radius=1, depth=2, vertices=32, location=at)
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=at)
        bpy.context.object.scale = size
        bpy.context.object.select_set(True)
    for obj in bpy.data.objects:
        obj.select_set(True)
    bpy.ops.object.join()
    leg = bpy.context.object
    leg.name = "Leg"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mod = leg.modifiers.new("skin", "REMESH")
    mod.mode, mod.voxel_size = "VOXEL", 0.0032
    bpy.ops.object.modifier_apply(modifier="skin")
    bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, _points(leg)[:, 2].min()))
    bpy.context.object.name = "Ground"
    bpy.context.view_layer.update()
    yield


def _points(obj):
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def _run(**how):
    return REGISTRY.invoke("character.foot_rig", {"objects": "Leg"} | how, bpy.context, actor="human")


def _pose(height=0.0, **dials):
    """Where the skin is once the control stands so high over where it began."""
    rig = next(o for o in bpy.data.objects if foot.MARK in o and o.type == "ARMATURE")
    ctrl = rig.pose.bones["ctrl_foot_l"]
    ctrl.location = ctrl.bone.matrix_local.to_3x3().inverted() @ foot.UP * height
    for key, value in dials.items():
        ctrl[key] = value
    rig.update_tag()
    bpy.context.view_layer.update()
    return _points(bpy.data.objects["Leg"]), ctrl


def test_the_skeleton_is_named_as_unreal_names_it_and_does_not_move_the_skin():
    rest = _points(bpy.data.objects["Leg"])
    assert _run().ok
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    names = {b.name for b in rig.data.bones if b.use_deform}
    assert {"thigh_l", "calf_l", "foot_l", "ball_l", "bigtoe_01_l", "littletoe_02_l"} <= names
    assert rig.data.bones["foot_l"].head_local.z < 0.12  # the ankle, not half way up an even shin
    big, little = (rig.data.bones[f"{n}_01_l"].head_local.x for n in ("bigtoe", "littletoe"))
    assert big < little  # on a left foot the big toe is on the side of the body's middle
    assert _pose()[0] == pytest.approx(rest, abs=1e-3)


def test_every_point_belongs_wholly_to_the_bones():
    assert _run().ok
    leg = bpy.data.objects["Leg"]
    assert np.array([sum(g.weight for g in p.groups) for p in leg.data.vertices]) == pytest.approx(
        1, abs=0.01
    )


def test_the_foot_lifts_with_its_control_and_stops_at_the_ground():
    ground = bpy.data.objects["Ground"].location.z
    assert _run(ground="Ground").ok
    points, ctrl = _pose(0.05)
    assert points[:, 2].min() == pytest.approx(ground + 0.05, abs=0.004) and ctrl["load"] == 0
    points, ctrl = _pose(-0.03)
    assert points[:, 2].min() > ground - 0.005 and ctrl["load"] == pytest.approx(0.8)


def test_weight_parts_the_toes():
    assert _run(ground="Ground").ok

    def wide(points):
        return np.ptp(points[points[:, 1] < -0.18][:, 0])

    light = wide(_pose(0.02)[0])
    assert wide(_pose(-0.02, weight=0.2)[0]) > light + 0.002
    assert wide(_pose(-0.02, spread=0.0)[0]) == pytest.approx(light, abs=0.001)


def test_rolling_lifts_the_heel_or_the_tip():
    assert _run(ground="Ground").ok
    rest = _pose()[0]
    heel, tip = rest[:, 1] > 0.02, rest[:, 1] < -0.17
    low = (rest[:, 2] < 0.1) & (heel | tip)
    up = _pose(roll=0.6)[0]
    assert up[low & heel][:, 2].min() > 0.03 and up[low & tip][:, 2].min() < 0.016
    up = _pose(roll=-0.6)[0]
    assert up[low & tip][:, 2].min() > 0.03 and up[low & heel][:, 2].min() < 0.016


def test_a_foot_finds_a_shoe_that_is_near_and_leaves_a_far_one():
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0.15, -0.25, 0.04))
    shoe = bpy.context.object
    shoe.name, shoe.scale = "Shoe", (0.1, 0.27, 0.06)
    shoe.rotation_euler.z = 0.4
    bpy.context.view_layer.update()
    assert _run(ground="Ground", shoe_l="Shoe", reach=500.0).ok

    def middle():
        points = _pose()[0]
        return points[points[:, 2] < 0.05][:, :2].mean(axis=0)

    before = middle()
    _pose(wear=1.0)
    assert np.linalg.norm(middle() - (0.15, -0.25)) < 0.03
    shoe.location.y = -0.2
    bpy.context.view_layer.update()
    assert np.linalg.norm(middle() - (0.15, -0.2)) < 0.03  # it follows the shoe, as far as the leg is long
    shoe.location.y = -2.0
    assert middle() == pytest.approx(before, abs=0.005)


def test_it_comes_off_whole_and_says_what_it_cannot_do():
    leg = bpy.data.objects["Leg"]
    assert _run(ground="Ground").ok and _run(ground="Ground").ok
    assert len(bpy.data.armatures) == 1 and len(leg.modifiers) == 1
    assert _run(remove=True).ok
    assert not leg.modifiers and not bpy.data.armatures
    assert [g.name for g in leg.vertex_groups] in ([], ["root"])
    assert "没有这块地面" in _run(ground="Nowhere").message
    assert "没认出脚" in _run(objects="Ground").message
