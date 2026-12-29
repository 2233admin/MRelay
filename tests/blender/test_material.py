"""The material of zones, and the finishing node that goes behind any material."""

import math

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.lookdev import cel_film, cel_nodes, material_post, toon_nodes, zone_material  # noqa: E402


@pytest.fixture(autouse=True)
def empty(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    data = bpy.data.cameras.new("cam")
    data.type, data.ortho_scale = "ORTHO", 2.4
    cam = bpy.data.objects.new("cam", data)
    cam.location, cam.rotation_euler = (0, -10, 0), (math.pi / 2, 0, 0)
    scene = bpy.context.scene
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8
    scene.render.resolution_x = scene.render.resolution_y = 120
    _run("lookdev.toon_light", background="", azimuth=0.7, elevation=0.6)


def _run(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert result.ok, result.message
    return result


def _says(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert not result.ok
    return result.message


def _ball(name="球", color=(0.8, 0.3, 0.1, 1.0), x=0.0):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0, location=(x, 0, 0))
    bpy.ops.object.shade_smooth()
    obj = bpy.context.object
    obj.name = name
    mat = bpy.data.materials.new(name + ".mat")
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = color
    obj.data.materials.append(mat)
    return obj


def _load(path):
    image = bpy.data.images.load(str(path))
    try:
        pixels = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(image.size[1], image.size[0], image.channels)
    finally:
        bpy.data.images.remove(image)


def _shot(tmp_path):
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = str(tmp_path / "shot.exr")
    bpy.ops.render.render(write_still=True)
    return _load(scene.render.filepath)[..., :3]


def _near(pixels, color, within=0.01):
    return np.abs(pixels - np.array(color[:3])).max(-1) < within


def _mat(obj):
    return obj.material_slots[0].material


BARE = {"highlight_level": 0.0}


def test_zones_take_their_places_and_colours(tmp_path):
    ball = _ball(color=(1, 1, 1, 1))
    _run("lookdev.pencil_material", positions="0-0.3,0.3-0.6,0.6-1", colors="#FF0000,#00FF00,#0000FF", **BARE)
    picture = _shot(tmp_path)
    wanted = [
        toon_nodes.scene_color((1, 0, 0)),
        toon_nodes.scene_color((0, 1, 0)),
        toon_nodes.scene_color((0, 0, 1)),
    ]
    counts = [_near(picture, c).sum() for c in wanted]
    assert min(counts) > 300
    # The first zone wider: more of the ball is in it.
    _run("lookdev.pencil_material", positions="0-0.6,0.6-0.8,0.8-1", colors="#FF0000,#00FF00,#0000FF", **BARE)
    assert _near(_shot(tmp_path), wanted[0]).sum() > counts[0] * 1.3
    # A gap is a slope: hardly a place is of one of the two colours alone.
    _run("lookdev.pencil_material", zones=2, positions="0-0,1-1", colors="#FF0000,#0000FF", **BARE)
    slope = _shot(tmp_path)
    between = (slope[..., 0] > 0.1) & (slope[..., 2] > 0.1)
    assert between.sum() > 1500
    _run("lookdev.pencil_material", remove=True)
    assert _mat(ball).name == "球.mat"


def test_a_zone_can_be_off_weak_or_a_picture(tmp_path):
    _ball(color=(1, 1, 1, 1))
    how = {"zones": 2, "colors": "#FF0000,#0000FF"} | BARE
    _run("lookdev.pencil_material", on="0,1", **how)
    picture = _shot(tmp_path)
    assert _near(picture, toon_nodes.scene_color((1, 0, 0))).sum() == 0
    _run("lookdev.pencil_material", amounts="0.5,1", **how)
    assert _near(_shot(tmp_path), (1.0, 0.5, 0.5), 0.03).sum() > 300
    image = bpy.data.images.new("绿", 4, 4)
    image.pixels.foreach_set(np.tile(np.array((0, 1, 0, 1), np.float32), 16))
    image.filepath_raw, image.file_format = str(tmp_path / "green.png"), "PNG"
    image.save()
    _run("lookdev.pencil_material", maps=f"1={tmp_path / 'green.png'}", **how)
    assert _near(_shot(tmp_path), (0, 1, 0), 0.03).sum() > 300


def test_every_lamp_counts(tmp_path):
    _ball(color=(1, 1, 1, 1))
    _run("lookdev.pencil_material", zones=2, colors="#FF0000,#0000FF", **BARE)
    red = toon_nodes.scene_color((1, 0, 0))
    before = _near(_shot(tmp_path), red).sum()
    lamp = bpy.data.lights.new("p", "POINT")
    lamp.energy = 800
    obj = bpy.data.objects.new("p", lamp)
    obj.location = (-3, -3, -2)
    bpy.context.scene.collection.objects.link(obj)
    assert _near(_shot(tmp_path), red).sum() < before * 0.6


def test_materials_share_positions_and_colours(tmp_path):
    one, two = _ball("甲", x=0.0), _ball("乙", x=5.0)
    _run(
        "lookdev.pencil_material",
        objects="甲",
        position_group="全身",
        color_group="全身",
        colors="#111111,#888888,#FFFFFF",
    )
    _run("lookdev.pencil_material", objects="乙", position_group="全身", color_group="全身")
    inner = [
        {n.node_tree for n in zone_material.node_of(_mat(o)).node_tree.nodes if n.type == "GROUP"}
        for o in (one, two)
    ]
    assert inner[0] == inner[1] and len(inner[0]) == 2
    before = _shot(tmp_path)
    _run(
        "lookdev.pencil_material",
        objects="乙",
        position_group="全身",
        color_group="全身",
        colors="#FF0000,#FF0000,#FF0000",
    )
    assert np.abs(_shot(tmp_path) - before).max() > 0.1  # the other one changed with it
    assert "zones" in _says("lookdev.pencil_material", objects="乙", zones=4, position_group="全身")


def test_zones_come_out_as_passes():
    _ball()
    assert "pencil_material" in _says("lookdev.pencil_elements")
    _run("lookdev.pencil_material", ids="1,1,3")
    names = _run("lookdev.pencil_elements").outputs["passes"]
    assert names == ["zone_1", "zone_3", "zone_highlight"]
    have = {a.name for a in bpy.context.view_layer.aovs}
    assert {"zone_1", "zone_1_alpha", "zone_3", "zone_highlight_alpha"} <= have
    _run("lookdev.pencil_elements", remove=True)
    assert not bpy.context.view_layer.aovs


def test_wrong_numbers_are_told():
    _ball()
    assert "3 个 Zone" in _says("lookdev.pencil_material", positions="0-1")
    assert "从小到大" in _says("lookdev.pencil_material", positions="0-0.5,0.3-0.6,0.6-1")
    assert "1 到 8" in _says("lookdev.pencil_material", ids="1,2,9")
    assert "不存在" in _says("lookdev.pencil_material", maps="5=a.png")
    assert "找不到图片" in _says("lookdev.pencil_material", offset_map="没有.png")
    assert "dark" in _says("lookdev.pencil_material", dark=2.0, bright=1.0)


def _dress(kind):
    if kind == "卡通":
        _run("lookdev.toon_apply", style="cel", outline=0.0)
    elif kind == "色阶":
        _run("lookdev.pencil_zones")
    elif kind == "赛璐璐":
        _run("lookdev.cel_paint")
    elif kind == "色阶材质":
        _run("lookdev.pencil_material")


@pytest.mark.parametrize("kind", ["普通", "卡通", "色阶", "赛璐璐", "色阶材质"])
def test_the_finish_goes_behind_any_material_and_comes_off(kind, tmp_path):
    ball = _ball()
    _dress(kind)
    before = _shot(tmp_path)
    links = len(_mat(ball).node_tree.links)
    _run("lookdev.material_post", amount=0.0)
    assert np.abs(_shot(tmp_path) - before).max() < 0.06  # nothing asked, nothing changed
    _run("lookdev.material_post", preset="80 年代电影")
    finished = _shot(tmp_path)
    assert np.abs(finished - before).max() > 0.035 and finished.max() > 0.3
    _run("lookdev.material_post", remove=True)
    assert len(_mat(ball).node_tree.links) == links
    assert np.abs(_shot(tmp_path) - before).max() < 0.02


def test_the_finish_follows_the_formula_of_the_film(tmp_path):
    ball = _ball()
    _run("lookdev.cel_paint", trace_width=0.0, highlight=0.0)
    base = cel_nodes.cel_node(_mat(ball)).inputs["Base"].default_value[:3]
    _run("lookdev.material_post", preset="只有胶片")
    assert _near(_shot(tmp_path), cel_film.shown(base), 0.012).sum() > 500


def test_the_finish_stays_when_the_material_under_it_changes():
    ball = _ball()
    _run("lookdev.cel_paint")
    _run("lookdev.material_post", preset="吉卜力", film=0.25)
    kept = material_post.settings_of(_mat(ball))
    assert kept["film"] == 0.25
    _run("lookdev.cel_surface", shade_soft=0.2)
    assert material_post.settings_of(_mat(ball)) == kept
    _run("lookdev.cel_paint", tones=1)
    assert material_post.settings_of(_mat(ball)) == kept
