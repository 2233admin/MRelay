"""Pictures in depth on a flat sheet: how far they move, what cuts them, and that the material comes back."""

import math

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from test_pencil import _pixels, _run, _says  # noqa: E402

from mrelay.lookdev import eye_layers  # noqa: E402

SIZE = 200  # the sheet is as wide as the picture, so a pixel is 1 / SIZE of it


@pytest.fixture(autouse=True)
def stage(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    scene = bpy.context.scene
    scene.render.engine, scene.view_settings.view_transform = "BLENDER_EEVEE", "Raw"
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.eevee.taa_render_samples = 4
    scene.world = bpy.data.worlds.new("World")
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", 2.0
    camera.location, camera.rotation_euler = (0, -10, 0), (math.pi / 2, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    _sheet("Eye")
    for name, color in (("红", (1, 0, 0)), ("绿", (0, 1, 0)), ("蓝", (0, 0, 1))):
        _dot(name, color)


def _sheet(name):
    bpy.ops.mesh.primitive_plane_add(size=2, rotation=(math.pi / 2, 0, 0))
    bpy.context.object.name = name
    return bpy.context.object


def _dot(name, color, radius=0.03):
    y, x = np.mgrid[0:128, 0:128] / 127 - 0.5
    pixels = np.dstack([np.full_like(x, c) for c in color] + [np.hypot(x, y) < radius]).astype(np.float32)
    image = bpy.data.images.new(name, 128, 128, alpha=True)
    image.colorspace_settings.name, image.alpha_mode = "Non-Color", "CHANNEL_PACKED"
    image.pixels.foreach_set(pixels.ravel())


def _shot(tmp_path, frame=1):
    scene = bpy.context.scene
    scene.frame_set(frame)
    scene.render.filepath = str(tmp_path / "eye.png")
    bpy.ops.render.render(write_still=True)
    return _pixels(tmp_path / "eye.png")


def _middle(picture, channel):
    """Where a dot lies, in widths of the picture from the middle; nothing if it is not to be seen."""
    there = np.where(picture[..., channel] > 0.3, picture[..., channel], 0.0)
    if there.sum() < 5:
        return None
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    return ((x * there).sum() / there.sum() / SIZE - 0.5, (y * there).sum() / there.sum() / SIZE - 0.5)


def _group():
    tree = bpy.data.objects["Eye"].active_material.node_tree
    return next(n for n in tree.nodes if n.type == "GROUP")


@pytest.mark.parametrize("mirrored", [False, True])
def test_a_layer_moves_as_if_it_were_there(tmp_path, mirrored):
    eye = bpy.data.objects["Eye"]
    if mirrored:  # as the second eye that shares the picture of the first
        for spot in eye.data.uv_layers.active.data:
            spot.uv.x = 1 - spot.uv.x
    _run("lookdev.eye_parallax", objects="Eye", layers="红=0.2; 绿=0; 蓝=-0.1", shade=0.0)
    for side, up in ((0.5, 0.0), (-0.3, 0.0), (0.0, 0.4)):
        eye.rotation_euler = (math.pi / 2 + up, 0, side)
        bpy.context.view_layer.update()
        out = -(eye.matrix_world.to_3x3().col[2])  # behind the sheet; one width of the picture is 2 metres
        picture = _shot(tmp_path)
        for channel, depth in ((0, 0.2), (1, 0.0), (2, -0.1)):
            assert _middle(picture, channel) == pytest.approx((out.x * depth, out.z * depth), abs=0.012)


def test_the_opening_cuts_what_is_inside_only(tmp_path):
    _dot("开口", (1, 1, 1), 0.2)
    eye = bpy.data.objects["Eye"]
    eye.rotation_euler = (math.pi / 2, 0, 0.6)
    _run("lookdev.eye_parallax", objects="Eye", layers="红=0.6; 蓝=-0.6", shape="开口", shade=0.0)
    picture = _shot(tmp_path)
    assert _middle(picture, 0) is None and _middle(picture, 2) is not None
    _run("lookdev.eye_parallax", objects="Eye", layers="红=0.6; 蓝=-0.6", shade=0.0)
    assert _middle(_shot(tmp_path), 0) is not None


def test_glass_and_gaze(tmp_path):
    eye = bpy.data.objects["Eye"]
    eye.rotation_euler = (math.pi / 2, 0, 0.6)
    moved = []
    for bend in (1.0, 1.4):
        _run("lookdev.eye_parallax", objects="Eye", layers="红=0.3; 蓝=-0.1", refraction=bend, shade=0.0)
        moved.append([_middle(_shot(tmp_path), c)[0] for c in (0, 2)])
    assert abs(moved[1][0]) < abs(moved[0][0]) * 0.8 and moved[1][1] == pytest.approx(moved[0][1], abs=0.005)
    eye.rotation_euler = (math.pi / 2, 0, 0)
    _group().inputs["视线 左右"].default_value = 0.15
    picture = _shot(tmp_path)
    assert _middle(picture, 0)[0] == pytest.approx(0.15, abs=0.01)
    assert _middle(picture, 2)[0] == pytest.approx(0.0, abs=0.01)


def test_lights_swim_without_a_driver(tmp_path):
    _run("lookdev.eye_parallax", objects="Eye", layers="红=0; 蓝=0 晃", sway=0.1, shade=0.0)
    spots = [_middle(_shot(tmp_path, f), 2) for f in (1, 8, 15)]
    assert np.ptp(spots, axis=0).max() > 0.04
    trees = [bpy.data.objects["Eye"].active_material.node_tree, _group().node_tree]
    assert not any(t.animation_data and t.animation_data.drivers for t in trees)
    kinds = [n.bl_idname for n in _group().node_tree.nodes]
    assert kinds.count("GeometryNodeInputSceneTime") == 1


def test_a_painted_eye_for_many_and_back(tmp_path):
    names = ["Eye", "Eye2", "Eye3"]
    for name in names[1:]:
        _sheet(name).location.x = 5
    mat = bpy.data.materials.new("Old")
    bpy.data.objects["Eye"].data.materials.append(mat)
    before, nodes = _shot(tmp_path), len(mat.node_tree.nodes)
    groups = set(bpy.data.node_groups)
    _run("lookdev.eye_parallax", objects=",".join(names), color="#30C060")
    made = set(bpy.data.node_groups) - groups
    assert len(made) == 1 and made.pop().users == 3  # the pictures are there once
    picture = _shot(tmp_path)
    assert picture[60, 100, 1] > picture[60, 100, 0] and picture[2, 2, :3].max() < 0.01  # corners are clear
    view = _shot(tmp_path)
    _run("lookdev.eye_parallax", objects=",".join(names), color="#30C060")  # again: not one on the other
    assert np.allclose(_shot(tmp_path), view, atol=0.02)
    _run("lookdev.eye_parallax", objects=",".join(names), remove=True)
    assert set(bpy.data.node_groups) == groups and len(mat.node_tree.nodes) == nodes
    assert np.allclose(_shot(tmp_path), before, atol=0.01)


def test_it_says_what_is_wrong():
    for layers, word in (("红", "看不懂"), ("红=深", "看不懂"), ("红=0.1 飞", "看不懂"), ("无=0.1", "找不到"),
                         ("红=-0.1; 蓝=0.1", "排在")):  # fmt: skip
        assert word in _says("lookdev.eye_parallax", objects="Eye", layers=layers)
    bpy.data.objects["Eye"].data.uv_layers.remove(bpy.data.objects["Eye"].data.uv_layers[0])
    assert "UV" in _says("lookdev.eye_parallax", objects="Eye")


def test_one_view_and_one_wave_serve_all_layers():
    layers, shape = eye_layers.paint_eye((0.2, 0.5, 0.8))
    tree = eye_layers.group(layers, shape)
    kinds = [n.bl_idname for n in tree.nodes]
    assert kinds.count("ShaderNodeTexImage") == len(layers) + 1
    assert kinds.count("ShaderNodeNormalMap") == 2 and kinds.count("ShaderNodeNewGeometry") == 1
