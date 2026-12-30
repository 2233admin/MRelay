"""The colours of a thin film: as physics has them, on any material, and gone without a trace."""

import cmath
import math

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import thin_film


@pytest.fixture(autouse=True)
def _scene(enabled):
    """A black sheet under an even white sky, seen squarely."""
    for kind in ("objects", "meshes", "materials", "node_groups", "lights", "worlds"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=4, rotation=(math.pi / 2, 0, 0))
    bpy.context.object.name = "Sheet"
    mat = bpy.data.materials.new("Black")
    given = mat.node_tree.nodes["Principled BSDF"].inputs
    given["Base Color"].default_value, given["Specular IOR Level"].default_value = (0, 0, 0, 1), 0.0
    bpy.context.object.data.materials.append(mat)
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", 2.0
    camera.location, camera.rotation_euler = (0, -5, 0), (math.pi / 2, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera, scene.view_settings.view_transform = camera, "Raw"
    bpy.context.view_layer.update()
    yield


def _run(op="lookdev.thin_film", **how):
    return REGISTRY.invoke(op, {"objects": "Sheet"} | how, bpy.context, actor="human")


def _node():
    return next(n for n in bpy.data.materials["Black"].node_tree.nodes if n.get(thin_film.MARK))


def _shot(folder, frame=1):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8
    scene.render.resolution_x = scene.render.resolution_y = 80
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.frame_set(frame)
    scene.render.filepath = str(folder / "x.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    out = np.empty(80 * 80 * 4, np.float32)
    image.pixels.foreach_get(out)
    bpy.data.images.remove(image)
    return out.reshape(80, 80, 4)[..., :3]


def _airy(thick, film, under, tilt):
    """The same sum the long way: complex waves, over the whole band."""
    face = math.cos(tilt)
    inside, below = (math.sqrt(1 - (1 - face**2) / n**2) for n in (film, under))
    front = (face - film * inside) / (face + film * inside)
    rear = (film * inside - under * below) / (film * inside + under * below)
    colors = []
    for middle, half in thin_film.BANDS:
        total = weight = 0.0
        for off in np.linspace(-1.5, 1.5, 61):
            much = math.exp(-0.5 * (off * 2) ** 2)
            turn = cmath.exp(1j * 4 * math.pi * film * inside * thick / (middle + off * half))
            total += much * abs((front + rear * turn) / (1 + front * rear * turn)) ** 2
            weight += much
        colors.append(total / weight)
    return np.array(colors)


@pytest.mark.parametrize("tilt", [0.0, 0.9])
@pytest.mark.parametrize("thick", [120.0, 420.0])
def test_the_colours_are_those_of_a_film(tmp_path, thick, tilt):
    bpy.data.objects["Sheet"].rotation_euler.x += tilt
    bpy.context.view_layer.update()
    assert _run(preset="肥皂泡", thickness=thick, vary=0.0).ok
    given = _node().inputs
    given["多亮"].default_value, given["往下流"].default_value = 1.0, 0.0
    seen = _shot(tmp_path)[35:45, 35:45].mean(axis=(0, 1))
    assert seen == pytest.approx(_airy(thick, 1.33, 1.0, tilt), abs=0.012)


def test_a_film_of_no_thickness_is_not_there(tmp_path):
    dry = _shot(tmp_path)
    assert _run(preset="肥皂泡", thickness=0.0, vary=0.0).ok
    assert np.allclose(_shot(tmp_path), dry, atol=0.01)


def test_it_flows_without_a_driver(tmp_path):
    assert _run(preset="油膜", flow=0.05, scale=700.0).ok
    assert np.abs(_shot(tmp_path, 1) - _shot(tmp_path, 40)).max() > 0.1
    trees = [bpy.data.node_groups[thin_film.GROUP], bpy.data.materials["Black"].node_tree]
    assert not any(t.animation_data and t.animation_data.drivers for t in trees)


def test_drawn_stripes_are_flat(tmp_path):
    assert _run(preset="赛璐璐", scale=1200.0).ok
    _node().inputs["粗糙"].default_value = 0.0
    seen = np.round(_shot(tmp_path).reshape(-1, 3), 2)  # the rest is where stripes meet
    kinds, count = np.unique(seen, axis=0, return_counts=True)
    assert np.sort(count)[-7:].sum() > 0.75 * len(seen) and len(kinds) > 2


def test_it_stacks_with_the_others_and_comes_off_in_any_order(tmp_path):
    lamp = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    bpy.context.scene.collection.objects.link(lamp)
    mat, dry = bpy.data.materials["Black"], _shot(tmp_path)
    before = len(mat.node_tree.nodes), len(mat.node_tree.links)
    laid = ("lookdev.light_through", "lookdev.thin_film", "lookdev.material_post")
    for order in (laid, laid[::-1], (laid[1], laid[2], laid[0])):
        for op in laid:
            assert _run(op).ok
        assert np.abs(_shot(tmp_path) - dry).max() > 0.05
        for op in order:
            assert _run(op, remove=True).ok
        assert (len(mat.node_tree.nodes), len(mat.node_tree.links)) == before
    assert np.allclose(_shot(tmp_path), dry, atol=0.01)


def test_a_bare_object_becomes_a_bubble(tmp_path):
    bpy.data.objects["Sheet"].data.materials.clear()
    assert _run().ok
    seen = _shot(tmp_path)
    assert seen.min() > 0.9  # the sky shows through it
    assert "没有材质" in _run(materials="Nobody").message
