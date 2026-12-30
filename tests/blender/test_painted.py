import math
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from mathutils import Vector  # noqa: E402

from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.lookdev import painted, painted_meadow, painted_scene  # noqa: E402
from mrelay.scene import match_ops  # noqa: E402

SHADE = "-4,0,2.5,2.5,0"  # one shadow of a cloud, left of the middle


@pytest.fixture(autouse=True)
def empty(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)


def _run(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert result.ok, result.message
    return result


def _says(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert not result.ok
    return result.message


def _stage(size=160):
    """A field of 20 metres under the sun, seen straight from above."""
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=40, y_subdivisions=40, size=20)
    ground = bpy.context.object
    ground.name = "Ground"
    ground.data.materials.append(bpy.data.materials.new("plain"))
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    data = bpy.data.cameras.new("cam")
    data.lens = 50.0
    cam = bpy.data.objects.new("cam", data)
    cam.location = (0, 0, 20)
    for obj in (sun, cam):
        scene.collection.objects.link(obj)
    scene.camera = cam
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 4
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = scene.render.resolution_y = size
    bpy.context.view_layer.update()
    return ground


def _shot(tmp_path, name="shot"):
    file = tmp_path / f"{name}.png"
    bpy.context.scene.render.filepath = str(file)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(file))
    image.colorspace_settings.name = "Non-Color"
    return np.array(image.pixels[:]).reshape(image.size[1], image.size[0], 4)[..., :3]


def _planted(obj):
    """{helper object: how many stand on the ground}"""
    graph, out = bpy.context.evaluated_depsgraph_get(), {}
    for one in graph.object_instances:
        if one.is_instance and one.parent.original == obj:
            name = one.object.data.name.split(".")[0]
            out[name] = out.get(name, 0) + 1
    return out


@pytest.mark.parametrize("kind", painted.KINDS)
def test_every_kind_paints_and_comes_off(enabled, tmp_path, kind):
    ground = _stage(64)
    plain = ground.material_slots[0].material
    thick = ground.data.attributes.new(painted.THICK, "FLOAT", "POINT")  # or there may be open sky just here
    thick.data.foreach_set("value", [0.4] * len(ground.data.vertices))
    _run("lookdev.painted_surface", objects="Ground", kind=kind, clouds=0.0)
    _run("lookdev.painted_surface", objects="Ground", kind=kind, clouds=0.0)
    seen = _shot(tmp_path)
    assert 0.05 < seen.mean() < 0.95 and np.isfinite(seen).all()
    _run("lookdev.painted_surface", objects="Ground", remove=True)
    assert ground.material_slots[0].material == plain


def test_a_cloud_shadow_lies_where_it_is_put(enabled, tmp_path):
    _stage()
    _run("lookdev.painted_surface", objects="Ground", clouds=1.0, shades=SHADE)
    seen = _shot(tmp_path).mean(2)
    # 20 metres off with a 50 mm lens: 14.4 metres across.
    inside, outside = seen[70:90, 26:46].mean(), seen[70:90, 115:135].mean()
    assert inside < 0.6 * outside


def test_shade_changes_the_hue_and_not_only_the_value(enabled, tmp_path):
    _stage()
    _run("lookdev.painted_surface", objects="Ground", kind="灰泥", age=0.0, brush=0.0, shades=SHADE)
    seen = _shot(tmp_path) ** 2.2
    dark, lit = seen[70:90, 26:46].mean((0, 1)), seen[70:90, 115:135].mean((0, 1))
    ratio = dark / lit
    assert ratio[1] > 1.1 * ratio[0]  # the meadow throws green into the shade


def test_blades_take_the_normal_and_the_colour_of_the_ground(enabled, tmp_path):
    ground = _stage()
    bpy.data.objects["sun"].rotation_euler = (0.9, 0, 0)  # a low sun, so that a blade has a dark side
    bpy.context.view_layer.update()
    _run("lookdev.painted_surface", objects="Ground", clouds=0.0)
    bare = _shot(tmp_path, "bare")
    _run("lookdev.painted_meadow", objects="Ground", flowers=0.0)
    follow = _shot(tmp_path, "follow")
    _run("lookdev.painted_meadow", objects="Ground", flowers=0.0, follow=False)
    alone = _shot(tmp_path, "alone")
    assert sum(_planted(ground).values()) > 1000
    ground_color = bare.mean((0, 1))
    off = [np.abs(shot.mean((0, 1)) - ground_color).max() for shot in (follow, alone)]
    assert off[0] < 0.7 * off[1]  # lit by their own sides they turn dark and restless


def _bloom(ground, side=1.0):
    """Red flowers on the half of the field where x is over `side`."""
    bloom = ground.data.attributes.new(painted.BLOOM, "FLOAT_COLOR", "POINT")
    for spot, vert in zip(bloom.data, ground.data.vertices, strict=True):
        spot.color = (1.0, 0.1, 0.1, float(vert.co.x > side))


def test_far_flowers_are_paint_on_the_ground(enabled, tmp_path):
    ground = _stage()
    _bloom(ground)
    _run("lookdev.painted_surface", objects="Ground", clouds=0.0, far=5.0)
    _run("lookdev.painted_meadow", objects="Ground", near=5.0)
    assert not _planted(ground)  # the camera hangs 20 metres up
    seen = _shot(tmp_path)
    left, right = seen[:, 10:60].mean((0, 1)), seen[:, 105:150].mean((0, 1))
    assert right[0] > 1.5 * right[1] and left[1] > left[0]


def test_no_flowers_means_none_on_the_ground_either(enabled, tmp_path):
    ground = _stage()
    ground.scale = (4, 4, 1)
    bpy.context.scene.camera.location.z = 80
    bloom = ground.data.attributes.new(painted.BLOOM, "FLOAT_COLOR", "POINT")
    seen = []
    for name, color in (("red", (1.0, 0.0, 0.0, 0.0)), ("blue", (0.0, 0.0, 1.0, 0.0))):
        for spot in bloom.data:
            spot.color = color
        _run("lookdev.painted_surface", objects="Ground", clouds=0.0, far=5.0)
        bloom = ground.data.attributes[painted.BLOOM]
        ground.data.update()
        seen.append(_shot(tmp_path, name))
    assert np.abs(seen[0] - seen[1]).max() < 0.02


def test_lines_are_drawn_where_two_forms_meet(enabled, tmp_path):
    _stage()
    bpy.ops.mesh.primitive_cube_add(size=4, location=(0, 0, 2))
    camera = bpy.data.objects["cam"]
    camera.location, camera.rotation_euler = (0, -16, 12), (0.96, 0, 0)
    bpy.context.view_layer.update()
    for name in ("Ground", bpy.context.object.name):
        _run("lookdev.painted_surface", objects=name, kind="灰泥", age=0.0, clouds=0.0)
    drawn = _shot(tmp_path, "drawn").mean(2)
    for name in ("Ground", "Cube"):
        _run("lookdev.painted_surface", objects=name, kind="灰泥", age=0.0, clouds=0.0, edges=0.0)
    less = _shot(tmp_path, "less").mean(2) - drawn
    # The line runs along the foot of the box; the near corner of the field has nothing to meet.
    assert less.max() > 0.15 and np.abs(less[:15, :15]).mean() < 0.02
    assert 0.002 < (less > 0.1).mean() < 0.15


def test_grass_thins_with_distance_and_keeps_off_the_path(enabled):
    ground = _stage()
    path = ground.data.attributes.new(painted.PATH, "FLOAT", "POINT")
    _run("lookdev.painted_surface", objects="Ground")
    _run("lookdev.painted_meadow", objects="Ground", flowers=0.0, near=100.0)
    near = sum(_planted(ground).values())
    _run("lookdev.painted_meadow", objects="Ground", flowers=0.0, near=5.0)
    assert sum(_planted(ground).values()) < 0.3 * near
    path.data.foreach_set("value", [1.5] * len(ground.data.vertices))
    ground.data.update()
    assert not _planted(ground)


def test_flowers_stand_where_they_are_painted(enabled):
    ground = _stage()
    _run("lookdev.painted_surface", objects="Ground")
    _bloom(ground)
    _run("lookdev.painted_meadow", objects="Ground", grass=0.0)
    graph = bpy.context.evaluated_depsgraph_get()
    across = [one.matrix_world.translation.x for one in graph.object_instances if one.is_instance]
    assert len(across) > 200 and min(across) > 0.4


def test_the_field_leaves_nothing_behind(enabled):
    ground = _stage()
    _run("lookdev.painted_surface", objects="Ground")
    _run("lookdev.painted_meadow", objects="Ground")
    _run("lookdev.painted_meadow", objects="Ground", seed=3)
    assert len(ground.modifiers) == 1
    assert _run("lookdev.painted_meadow", objects="Ground", remove=True).outputs["removed"] == 1
    left = [d.name for d in (*bpy.data.objects, *bpy.data.node_groups, *bpy.data.materials)]
    assert not [name for name in left if name.startswith(painted_meadow.NAME)]


def test_errors_say_what_to_do(enabled):
    ground = _stage()
    assert "painted_surface" in _says("lookdev.painted_meadow", objects="Ground")
    assert "4 个颜色" in _says("lookdev.painted_surface", objects="Ground", colors="#FFFFFF")
    assert "5 个数" in _says("lookdev.painted_surface", objects="Ground", shades="1,2,3")
    bpy.data.objects.remove(bpy.data.objects["sun"])
    assert "日光" in _says("lookdev.painted_surface", objects=ground.name)


def _picture(tmp_path):
    image = bpy.data.images.new("still", *painted_scene.SIZE)
    image.filepath_raw, image.file_format = str(tmp_path / "still.png"), "PNG"
    image.save()
    return image.filepath_raw


def test_the_picture_that_was_checked_is_the_one_loaded(enabled, monkeypatch, tmp_path):
    # Blender would look for this one beside the .blend, and outside the project.
    root = Path("//127.0.0.1/project")
    monkeypatch.setattr(match_ops.prefs, "project_root", lambda: root)
    assert match_ops._picture_file("//127.0.0.1/project/ref.png") == (root / "ref.png").resolve()
    monkeypatch.setattr(match_ops.prefs, "project_root", lambda: tmp_path / "project")
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp_path / "shot.blend"))
    assert match_ops._picture_file("ref.png") == (tmp_path / "project" / "ref.png").resolve()
    assert match_ops._picture_file("//ref.png") == tmp_path / "ref.png"  # picked by a person


def test_match_camera_sets_the_shot_up(enabled, tmp_path):
    def text(edges):
        return ";".join(",".join(map(str, e)) for e in edges)

    lines = {f"{axis}_lines": text(edges) for axis, edges in painted_scene.EDGES.items()}
    measure = text([painted_scene.CORNER])
    done = _run("scene.match_camera", image=_picture(tmp_path), measure=measure, length=2.3, **lines)
    assert done.outputs["worst"] < 3.5
    camera = bpy.context.scene.camera
    assert camera.data.background_images[0].image.size[0] == painted_scene.SIZE[0]
    bpy.context.view_layer.update()
    # Blender's own camera puts the origin on the pixel it was given.
    from bpy_extras.object_utils import world_to_camera_view

    u, v, _ = world_to_camera_view(bpy.context.scene, camera, camera.location * 0)
    at = u * painted_scene.SIZE[0], (1 - v) * painted_scene.SIZE[1]
    assert math.dist(at, painted_scene.CORNER[:2]) < 1.0
    found = _run("scene.picture_points", points="1156,730; 742,703").outputs["points"]
    assert found[0] == pytest.approx((0, 0, 0), abs=0.02) and found[1][0] < -5
    assert "地平线" in _says("scene.picture_points", points="1000,-5000")


def test_the_cottage_lies_on_the_still(enabled):
    parts = painted_scene.build(bpy.context.scene, 320)
    assert set(parts) == set(painted_scene.KINDS)
    seen, _ = match_ops.view_of(bpy.context.scene, bpy.context.scene.camera)
    scale = 320 / painted_scene.SIZE[0]
    roof = bpy.data.objects["顶.0"]
    corners = [roof.matrix_world @ v.co for v in roof.data.vertices]
    at = seen.project(np.array(corners)) / scale
    assert at.min(0) == pytest.approx((840, 380), abs=22)
    assert at.max(0) == pytest.approx((1438, 603), abs=22)


def _seeds(obj, name):
    whole = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
    data = whole.instances_pointcloud().attributes[name].data
    out = np.empty(len(data) * 3, np.float32)
    data.foreach_get("vector", out)
    return out.reshape(-1, 3)


def test_two_fields_keep_their_own_flowers(enabled):
    first = _stage()
    second = first.copy()
    second.data = first.data.copy()
    second.name = "Other"
    bpy.context.scene.collection.objects.link(second)
    _run("lookdev.painted_surface", objects="Ground,Other", kind="草地")
    _run("lookdev.painted_meadow", objects="Ground,Other")
    assert _planted(first) and _planted(second)
    _run("lookdev.painted_meadow", objects="Other", remove=True)
    assert _planted(first)
    _run("lookdev.painted_meadow", objects="Ground", remove=True)
    assert not [o.name for o in bpy.data.objects if o.name.startswith(painted_meadow.NAME)]


def test_an_empty_slot_comes_back_empty(enabled):
    ground = _stage()
    plain = ground.data.materials[0]
    ground.data.materials.append(None)
    ground.data.materials.append(plain)
    _run("lookdev.painted_surface", objects="Ground", kind="灰泥")
    assert ground.material_slots[0].material == ground.material_slots[2].material
    _run("lookdev.painted_surface", objects="Ground", kind="木")
    _run("lookdev.painted_surface", objects="Ground", remove=True)
    assert [slot.material for slot in ground.material_slots] == [plain, None, plain]


def test_grass_on_a_moved_ground_knows_where_it_stands(enabled):
    ground = _stage()
    ground.location, ground.rotation_euler, ground.scale = (3, 1, -2), (0.4, 0, 0.7), (0.5, 0.5, 1)
    bpy.context.view_layer.update()
    _run("lookdev.painted_surface", objects="Ground", kind="草地")
    _run("lookdev.painted_meadow", objects="Ground", flowers=0.0, near=100.0)
    root, up = _seeds(ground, "root"), _seeds(ground, "up")
    normal = np.array(ground.matrix_world.to_3x3() @ ground.data.polygons[0].normal)
    assert len(root) and np.allclose(up, normal, atol=1e-3)
    assert np.allclose((root - np.array(ground.location)) @ normal, 0, atol=1e-3)
    assert np.abs(root - np.array(ground.location)).max() < 8  # 10 metres to a side, not 20


@pytest.mark.parametrize("fit", ["AUTO", "HORIZONTAL", "VERTICAL"])
@pytest.mark.parametrize("size", [(320, 180), (180, 320)])
def test_points_land_where_the_lens_shows_them(enabled, fit, size):
    from bpy_extras.object_utils import world_to_camera_view

    _stage()
    scene = bpy.context.scene
    cam = scene.camera
    cam.location, cam.rotation_euler = (2, -9, 6), (1.0, 0.0, 0.2)
    cam.data.sensor_fit, cam.data.shift_x, cam.data.shift_y = fit, 0.1, -0.06
    scene.render.resolution_x, scene.render.resolution_y = size
    bpy.context.view_layer.update()
    result = _run("scene.picture_points", points="100,120; 60,150", height=0.5)
    for (x, y), place in zip(((100, 120), (60, 150)), result.outputs["points"], strict=True):
        seen = world_to_camera_view(scene, cam, Vector(place))
        assert (seen.x * size[0], (1 - seen.y) * size[1]) == pytest.approx((x, y), abs=0.05)
        assert f"{place[0]:.3f}" in result.message  # the panel shows nothing but the message


def test_points_need_a_camera_that_can_be_read_and_real_numbers(enabled):
    _stage()
    for bad in ("nan,1", "1,inf"):
        assert "普通的数字" in _says("scene.picture_points", points=bad)
    bpy.context.scene.camera.data.type = "ORTHO"
    assert "透视" in _says("scene.picture_points", points="1,1")
