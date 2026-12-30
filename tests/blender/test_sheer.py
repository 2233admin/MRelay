"""Sheer cloth: skin squarely, thread at the edge, lighter where pulled, and off again without a trace."""

import math

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import sheer

SKIN, CLOTH = (0.8, 0.3, 0.2, 1), (0.0, 0.0, 0.2, 1)


def _glow(name, color):
    """A material that shows its colour as it is, whatever the light."""
    mat = bpy.data.materials.new(name)
    given = mat.node_tree.nodes["Principled BSDF"].inputs
    given["Base Color"].default_value, given["Specular IOR Level"].default_value = color, 0.0
    return mat


def _tube(name, radius, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=radius, depth=3, end_fill_type="NOTHING")
    obj = bpy.context.object
    obj.name = name
    obj.data.shade_smooth()
    obj.data.materials.append(mat)
    return obj


@pytest.fixture(autouse=True)
def _scene(enabled):
    """A leg in a tube of cloth under an even white sky."""
    for kind in ("objects", "meshes", "materials", "node_groups", "lights", "worlds"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    scene = bpy.context.scene
    _tube("Leg", 1.0, _glow("Skin", SKIN))
    _tube("Tights", 1.02, _glow("Cloth", CLOTH))
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", 2.2
    camera.location, camera.rotation_euler = (0, -5, 0), (math.pi / 2, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera, scene.view_settings.view_transform = camera, "Raw"
    bpy.context.view_layer.update()
    yield


def _run(op="lookdev.sheer", **how):
    out = REGISTRY.invoke(op, {"objects": "Tights"} | how, bpy.context, actor="human")
    bpy.context.view_layer.update()
    return out


def _shot(folder):
    """The colours in one row across the middle."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    scene.render.resolution_x = scene.render.resolution_y = 110
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = str(folder / "x.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    out = np.empty(110 * 110 * 4, np.float32)
    image.pixels.foreach_get(out)
    bpy.data.images.remove(image)
    return out.reshape(110, 110, 4)[45:65, :, :3].mean(axis=0)


def _red(row, x):
    """How red it is at x radii from the middle: the skin is, the cloth is not."""
    at = 55 + round(x * 50)
    return row[at - 1 : at + 2, 0].mean()


@pytest.mark.parametrize("under", ["透出身体", "画上皮肤"])
def test_the_edge_is_denser_by_the_law_of_threads(tmp_path, under):
    if under == "画上皮肤":
        bpy.data.objects.remove(bpy.data.objects["Leg"])
    how = {"cover": 0.4, "shine": 0.0, "skin": "#E79581", "color": "#00007C"}
    assert _run(under=under, edge=1.0, **how).ok
    row = _shot(tmp_path)
    assert _run(under=under, edge=1.0, **how | {"cover": 0.0}).ok
    bare = _shot(tmp_path)
    for x in (0.0, 0.6, 0.85):
        face = math.sqrt(1 - (x / 1.02) ** 2)
        assert _red(row, x) / _red(bare, x) == pytest.approx(0.6 ** (1 / face), abs=0.05)


def test_it_finds_out_whether_there_is_a_leg():
    assert _run().outputs["painted"] == []
    bpy.data.objects["Leg"].hide_viewport = True
    assert _run().outputs["painted"] == ["Cloth"]


def test_pulled_wide_it_shows_more(tmp_path):
    tights, leg = bpy.data.objects["Tights"], bpy.data.objects["Leg"]
    for obj in (tights, leg):
        obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="Wide")
        key.value = 0
        for point in key.data:
            point.co.z *= 2.0
    assert _run(cover=0.5, shine=0.0).ok
    before = _red(_shot(tmp_path), 0)
    tights.data.shape_keys.key_blocks["Wide"].value = 1
    leg.data.shape_keys.key_blocks["Wide"].value = 1
    assert _red(_shot(tmp_path), 0) > before * 1.3
    assert _run(cover=0.5, shine=0.0, stretch=0.0).ok
    assert _red(_shot(tmp_path), 0) == pytest.approx(before, rel=0.05)
    assert not any(m.type == "NODES" for m in tights.modifiers)


def test_a_net_is_holes_and_threads(tmp_path):
    assert _run(preset="渔网", mesh=250.0, shine=0.0).ok
    scene = _shot(tmp_path)
    assert scene[:, 0].max() > 0.2
    image = bpy.data.images.load(str(tmp_path / "x.exr"), check_existing=False)
    red = np.array(image.pixels[:]).reshape(110, 110, 4)[30:80, 40:70, 0]
    assert red.min() < 0.1 * red.max()


def test_the_net_is_as_wide_wherever_the_leg_lies_in_the_picture():
    layer = bpy.data.objects["Tights"].data.uv_layers.active
    holes = []
    for small in (1.0, 0.1):
        for corner in layer.uv:
            corner.vector *= small
        assert _run(preset="渔网").ok
        tree = bpy.data.materials["Cloth"].node_tree
        node = next(n for n in tree.nodes if n.get(sheer.MARK))
        holes.append(node.inputs["网眼多密"].default_value)
    assert holes[1] == pytest.approx(10 * holes[0], rel=0.01)


def test_only_the_named_object_turns_sheer_and_it_all_comes_off(tmp_path):
    cloth, tights = bpy.data.materials["Cloth"], bpy.data.objects["Tights"]
    other = _tube("Coat", 0.5, cloth)
    other.location.x = 9
    dry, before = _shot(tmp_path), (len(cloth.node_tree.nodes), len(cloth.node_tree.links))
    for preset in sheer.PRESETS:
        for under in ("透出身体", "画上皮肤"):
            assert _run(preset=preset, under=under, color="#17141C").ok
    assert other.data.materials[0] == cloth and tights.data.materials[0] != cloth
    assert (len(cloth.node_tree.nodes), len(cloth.node_tree.links)) == before
    assert _run(remove=True).outputs["removed"] == 1
    assert tights.data.materials[0] == cloth and len(bpy.data.materials) == 2
    assert np.allclose(_shot(tmp_path), dry, atol=0.01)


def test_on_a_material_of_its_own_nothing_is_left_behind():
    mat = bpy.data.materials["Cloth"]
    before = len(mat.node_tree.nodes), len(mat.node_tree.links), mat.surface_render_method
    lamp = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    bpy.context.scene.collection.objects.link(lamp)
    laid = ("lookdev.thin_film", "lookdev.sheer", "lookdev.light_through")
    for order in (laid, laid[::-1]):
        for op in laid:
            assert _run(op).ok
        for op in order:
            assert _run(op, remove=True).ok
        after = len(mat.node_tree.nodes), len(mat.node_tree.links), mat.surface_render_method
        assert after == before
    assert "没有材质" in _run(materials="Nobody").message
