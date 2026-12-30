"""Light from behind comes through cloth, and what is in the cloth throws its shadow on it."""

import math

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import light_through


@pytest.fixture(autouse=True)
def _scene(enabled):
    """A tube of cloth (a sleeve) with an arm in it, a sheet beside it; the sun behind them."""
    for kind in (
        bpy.data.objects,
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.node_groups,
        bpy.data.lights,
    ):
        for item in list(kind):
            kind.remove(item)
    scene = bpy.context.scene
    cloth, skin = _paint("Cloth", (0.8, 0.5, 0.2)), _paint("Skin", (0.5, 0.3, 0.2))
    bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=1.6, end_fill_type="NOTHING", location=(-0.6, 0, 0))
    _name("Sleeve", cloth)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.12, depth=1.8, location=(-0.6, 0, 0))
    _name("Arm", skin)
    bpy.ops.mesh.primitive_plane_add(size=0.8, location=(0.6, 0, 0), rotation=(math.pi / 2, 0, 0))
    _name("Sheet", cloth)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", 2.4
    camera.location, camera.rotation_euler = (0, -5, 0), (math.pi / 2, 0, 0)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy, sun.rotation_euler = math.pi, (-1.45, 0, 0)
    for obj in (camera, sun):
        scene.collection.objects.link(obj)
    scene.camera, scene.world = camera, None
    scene.view_settings.view_transform = "Raw"
    bpy.context.view_layer.update()
    yield


def _name(name, mat):
    bpy.context.object.name = name
    bpy.context.object.data.materials.append(mat)


def _paint(name, color):
    mat = bpy.data.materials.new(name)
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*color, 1)
    return mat


def _run(op="lookdev.light_through", **how):
    given = {"objects": "Sleeve,Sheet"} | how
    return REGISTRY.invoke(op, given, bpy.context, actor="human")


def _shot(folder, engine="BLENDER_EEVEE"):
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.eevee.taa_render_samples = 32
    scene.cycles.samples, scene.cycles.use_denoising = 32, False
    scene.render.resolution_x = scene.render.resolution_y = 120
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = str(folder / "x.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    out = np.empty(120 * 120 * 4, np.float32)
    image.pixels.foreach_get(out)
    bpy.data.images.remove(image)
    return out.reshape(120, 120, 4)[..., :3]


def _at(picture, x, z=0.0):
    a, b = (round(60 + v / 2.4 * 120) for v in (x, z))
    return picture[b - 2 : b + 3, a - 1 : a + 2].mean(axis=(0, 1))


ARM, BESIDE, SHEET = -0.6, -0.33, 0.6


@pytest.mark.parametrize("engine", ["BLENDER_EEVEE", "CYCLES"])
def test_the_arm_shows_in_the_sleeve(tmp_path, engine):
    dry = _shot(tmp_path, engine)
    done = _run(amount=1.0, soft=0.0)
    assert done.ok, done.message
    seen = _shot(tmp_path, engine)
    assert _at(dry, SHEET).max() < 0.05  # the side in the shade
    assert _at(seen, SHEET)[0] > 0.4  # light comes through a sheet, in its colour
    assert _at(seen, SHEET)[0] > 2.5 * _at(seen, SHEET)[2]
    assert _at(seen, BESIDE)[0] > 0.1  # through two walls of the sleeve
    assert _at(seen, BESIDE)[0] < 0.8 * _at(seen, SHEET)[0]
    assert _at(seen, ARM)[0] < 0.2 * _at(seen, BESIDE)[0]  # and the arm stops it


def test_no_light_comes_through_from_the_front(tmp_path):
    bpy.data.objects["Sun"].rotation_euler = (1.45, 0, 0)
    bpy.context.view_layer.update()
    dry = _shot(tmp_path)
    assert _run().ok
    assert np.allclose(_at(_shot(tmp_path), SHEET), _at(dry, SHEET), atol=0.02)


def test_every_lamp_counts_and_shadows_can_be_faint(tmp_path):
    assert _run(amount=1.0, soft=0.0, shadow=0.3).ok
    one = _shot(tmp_path)
    assert _at(one, ARM)[0] > 0.4 * _at(one, BESIDE)[0]
    lamp = bpy.data.objects.new("Blue", bpy.data.lights.new("Blue", "SUN"))
    lamp.data.energy, lamp.data.color, lamp.rotation_euler = math.pi, (0, 0, 1), (-1.45, 0, 0.2)
    bpy.context.scene.collection.objects.link(lamp)
    both = _shot(tmp_path)
    assert _at(both, SHEET)[2] > 1.5 * _at(one, SHEET)[2]


def test_only_the_objects_that_are_named(tmp_path):
    assert _run(objects="Sheet", amount=1.0).ok
    seen = _shot(tmp_path)
    assert _at(seen, SHEET)[0] > 0.4 and _at(seen, BESIDE).max() < 0.05


def test_it_goes_behind_any_material_and_comes_off_again(tmp_path):
    dry = _shot(tmp_path)
    mat = bpy.data.materials["Cloth"]
    nodes, links, shadow = len(mat.node_tree.nodes), len(mat.node_tree.links), mat.use_transparent_shadow
    assert _run(amount=1.0).ok and _run(amount=1.0).ok  # twice is once
    assert _run("lookdev.material_post", objects="Sheet").ok
    assert _at(_shot(tmp_path), SHEET)[0] > 0.3  # the finish keeps the light
    assert _run(remove=True).ok and _run("lookdev.material_post", objects="Sheet", remove=True).ok
    assert (len(mat.node_tree.nodes), len(mat.node_tree.links)) == (nodes, links)
    assert mat.use_transparent_shadow == shadow
    assert light_through.CLEAR not in bpy.data.objects["Sheet"].data.attributes
    assert np.allclose(_shot(tmp_path), dry, atol=0.01)


def test_with_the_toon_material(tmp_path):
    assert _run("lookdev.toon_apply", objects="Sleeve,Arm,Sheet", outline=0.0).ok
    sun = next(o for o in bpy.data.objects if o.type == "LIGHT" and o.name != "Sun")
    bpy.data.objects["Sun"].hide_render = True
    sun.rotation_euler = (-1.45, 0, 0)
    bpy.context.view_layer.update()
    dry = _shot(tmp_path)
    assert _run(amount=1.0, soft=0.0).ok
    more = _shot(tmp_path) - dry
    assert _at(more, SHEET)[0] > 0.2 and _at(more, ARM)[0] < 0.3 * _at(more, BESIDE)[0]


def test_it_says_what_is_missing():
    assert "没有材质" in _run(materials="Nobody").message
    assert "没有叫" in _run(lamp="Nobody").message
    bpy.data.objects.remove(bpy.data.objects["Sun"])
    assert "没有灯" in _run().message
