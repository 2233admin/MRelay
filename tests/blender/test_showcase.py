"""The stage: everything fits in the picture at any size, it is lit, and the scene comes back as it was."""

import bpy
import numpy as np
import pytest
from bpy_extras.object_utils import world_to_camera_view

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import showcase


@pytest.fixture(autouse=True)
def _scene(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    bpy.data.objects.remove(bpy.data.objects["Cube"])
    yield


def _thing(size=1.0, at=(0, 0, 0), stretch=(1, 1, 1), name="thing"):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=size, location=at)
    obj = bpy.context.object
    obj.name, obj.scale = name, stretch
    bpy.context.view_layer.update()
    return obj


def _do(**args):
    out = REGISTRY.invoke("lookdev.showcase", args, bpy.context, actor="human")
    assert out.ok, out.message
    return out


def _seen(obj):
    scene = bpy.context.scene
    return np.array(
        [world_to_camera_view(scene, scene.camera, obj.matrix_world @ v.co) for v in obj.data.vertices]
    )


@pytest.mark.parametrize("size", (0.02, 0.8, 30.0))
@pytest.mark.parametrize("stretch", ((1, 1, 1), (0.2, 0.2, 1), (2, 0.3, 0.3)))
@pytest.mark.parametrize("frame", ((1920, 1080), (900, 1600)))
def test_fits_whatever_the_size_and_the_frame(size, stretch, frame):
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = frame
    obj = _thing(size, (3, -2, 5), stretch)
    for angle in (0, 70):
        _do(objects=obj.name, look="粉棚", angle=angle)
        at = _seen(obj)
        assert at[:, :2].min() > 0 and at[:, :2].max() < 1 and at[:, 2].min() > scene.camera.data.clip_start
        assert np.ptp(at[:, :2], axis=0).max() > 0.4


def _mean(path):
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = 64
    scene.cycles.samples, scene.cycles.device = 8, "CPU"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    pixels = np.array(image.pixels).reshape(64, 64, -1)[24:40, 24:40, :3]
    bpy.data.images.remove(image)
    return pixels.mean()


def test_as_bright_at_any_size(tmp_path):
    seen = []
    for size in (0.045, 4.5):
        obj = _thing(size)
        _do(objects=obj.name, look="白棚", engine="好")
        seen.append(_mean(tmp_path / f"{size}.png"))
        bpy.data.objects.remove(obj)
    assert 0.3 < seen[0] < 0.95
    assert seen[1] == pytest.approx(seen[0], abs=0.03)


def _state():
    scene = bpy.context.scene
    return (
        scene.camera,
        scene.world,
        scene.render.engine,
        scene.eevee.use_raytracing,
        scene.cycles.samples,
        scene.cycles.use_denoising,
        scene.view_settings.view_transform,
        scene.view_settings.look,
        {o.name: o.hide_render for o in scene.objects},
        [len(getattr(bpy.data, k)) for k in ("lights", "cameras", "worlds", "collections", "materials")],
    )


def test_gives_the_scene_back():
    _thing()
    out = bpy.data.lights.new("put out already", "POINT")
    dark = bpy.data.objects.new(out.name, out)
    bpy.context.scene.collection.objects.link(dark)
    dark.hide_render = True
    before = _state()
    _do(look="粉棚", engine="好")
    assert bpy.data.objects["Light"].hide_render
    _do(look="暗场", color="#203040")  # again, over the first: still the scene's own that is kept
    assert len([c for c in bpy.data.collections if c.name.startswith(showcase.STAGE)]) == 1
    _do(remove=True)
    assert _state() == before
    assert "没有搭过" in _do(remove=True).message


def test_gives_back_a_scene_that_had_no_camera_and_no_world():
    _thing()
    scene = bpy.context.scene
    bpy.data.objects.remove(scene.camera)
    scene.world = None
    _do()
    _do(remove=True)
    assert scene.camera is None and scene.world is None


def test_says_what_is_in_the_way():
    obj = _thing(0.05)
    bpy.ops.mesh.primitive_cube_add(size=2)
    bpy.context.object.name = "box"
    assert _do(objects=obj.name).outputs["in_the_way"] == ["box"]
    bpy.context.object.hide_render = True
    assert _do(objects=obj.name).outputs["in_the_way"] == []


def test_nothing_to_show():
    before = _state()
    out = REGISTRY.invoke("lookdev.showcase", {}, bpy.context, actor="human")
    assert not out.ok and "没有能拍" in out.message
    assert _state() == before


def test_blur_only_where_it_works():
    _thing()
    _do(engine="快")
    assert not bpy.context.scene.camera.data.dof.use_dof
    _do(engine="好")
    dof = bpy.context.scene.camera.data.dof
    assert dof.use_dof and 0 < dof.focus_distance < bpy.context.scene.camera.matrix_world.translation.length
