# SPDX-License-Identifier: GPL-3.0-only
"""tools/figure_look.py on the made-up figure of test_pmx_build.py."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

_spec = importlib.util.spec_from_file_location("people", Path(__file__).with_name("test_pmx_build.py"))
_people = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_people)
figure, build = _people.figure, _people.tool.build
look = _people.tool.figure_look


def _cores(objects):
    from mrelay.lookdev import toon_ops

    mats = [s.material for o in objects for s in o.material_slots]
    return {m[toon_ops.PART]: toon_ops.npr_node(m) for m in mats}


def _sun():
    from mrelay.lookdev import toon_ops

    return bpy.context.scene.objects[toon_ops.SUN].matrix_world.to_3x3().col[2]


def _paint(path, *rgb):
    image = bpy.data.images.new("p", 8, 8)
    image.pixels.foreach_set(np.tile(np.array((*rgb, 1), np.float32), 64))
    image.file_format, image.filepath_raw = "PNG", str(path)
    image.save()
    bpy.data.images.remove(image)


def test_gold_leather_and_cloth_are_told_apart_by_colour():
    swatches = (
        (0.85, 0.65, 0.25),
        (0.1, 0.09, 0.09),
        (0.15, 0.2, 0.7),
        (0.95, 0.95, 0.97),
        (0.9, 0.75, 0.68),
    )
    rough, metal = look.sorted_by_colour(np.repeat(np.array(swatches), 16, 0)[None].repeat(16, 0))
    middle = np.arange(5) * 16 + 8
    names = ("gold", "dark", "satin", "cloth", "cloth")
    assert rough[8, middle] == pytest.approx([look.ROUGH[n] for n in names])
    assert metal[8, middle] == pytest.approx([1, 0, 0, 0, 0])
    speck = np.full((16, 16, 3), 0.95)
    speck[8, 8] = swatches[0]
    assert look.sorted_by_colour(speck)[1].max() < 0.1


def test_pbr_gets_materials_something_to_mirror_and_light_from_the_side(enabled, figure):
    _, objects, _ = build(figure, "toon", "pbr", flat=True)
    before = {part: core.inputs["Shade Gain"].default_value for part, core in _cores(objects).items()}
    assert not _cores(objects)["cloth"].inputs["Metal"].is_linked and _sun().x < 0.5
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    _, objects, _ = build(figure, "toon", "pbr")
    cores = _cores(objects)
    assert cores["cloth"].inputs["Metal"].is_linked and cores["cloth"].inputs["Roughness"].is_linked
    assert not cores["face"].inputs["Metal"].is_linked
    assert all(cores[p].inputs["Shade Gain"].default_value < before[p] for p in ("cloth", "face"))
    assert _sun().x == pytest.approx(math.sin(look.SIDE) * math.cos(look.HEIGHT), abs=1e-4)
    back = next(n for n in bpy.context.scene.world.node_tree.nodes if n.type == "BACKGROUND")
    assert back.inputs[0].is_linked and not look.room(bpy.context.scene.world)  # not a second one


def test_the_camera_does_not_see_the_window(enabled, figure, tmp_path):
    """Looking straight at it there is still the plain backdrop."""
    build(figure, "toon", "pbr")
    scene = bpy.context.scene
    camera = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    scene.collection.objects.link(camera)
    camera.location, camera.rotation_euler = (5, 0, 0), (math.pi / 2, 0, -math.pi / 2)  # towards +X
    camera.data.lens, scene.camera, scene.render.engine = 12, camera, "BLENDER_EEVEE"
    scene.render.resolution_x = scene.render.resolution_y = 32
    scene.render.filepath, scene.render.image_settings.file_format = str(tmp_path / "w.png"), "PNG"
    bpy.ops.render.render(write_still=True)
    seen = look._pixels(bpy.data.images.load(str(tmp_path / "w.png")))[..., :3]
    assert seen.std(axis=(0, 1)).max() < 0.02 and 0.2 < seen.mean() < 0.95


def test_cel_raises_skin_only_where_it_is_painted_dark(enabled, figure):
    _paint(figure.parent / "tex/a.png", 0.8, 0.6, 0.5)
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    _, objects, notes = build(figure, "toon", "cel")
    cores = _cores(objects)
    # The face is one colour, 0.8 at its brightest; the collar wears the picture, stored for the screen.
    assert cores["face"].inputs["Lit Gain"].default_value == pytest.approx(look.SKIN_LIGHT / 0.8, rel=0.01)
    assert any("皮肤提亮" in n for n in notes)
    collar = next(o for o in objects if "襟" in o.name)
    light = ((0.8 + 0.055) / 1.055) ** 2.4
    assert look._skin_gain([collar]) == pytest.approx(look.SKIN_LIGHT / light, rel=0.02)
    assert cores["cloth"].inputs["Specular"].default_value == 0 and _sun().x > 0.5


def test_light_skin_is_left_alone_and_dark_skin_not_overdone(enabled, figure):
    for painted, gain in ((1.0, 1.0), (0.4, look.MOST)):
        _paint(figure.parent / "tex/a.png", painted, painted, painted)
        bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
        _, objects, _ = build(figure, "toon", "cel", flat=True)
        assert look._skin_gain([o for o in objects if "襟" in o.name]) == pytest.approx(gain)


def test_your_own_maps_take_the_place_of_the_guess(enabled, figure, tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    _paint(pack / "mine.png", 0.5, 0.5, 0.5)
    entry = {"part": "cloth", "maps": {"roughness": "mine.png:r"}}
    lines = {"format": "mrelay-toon-pack", "version": 1, "materials": [entry]}
    (pack / "pack.json").write_text(json.dumps(lines), encoding="utf-8")
    _, objects, _ = build(figure, "toon", "pbr", pack=pack)
    node = _cores(objects)["cloth"].inputs["Roughness"].links[0].from_node
    while node.type != "TEX_IMAGE":
        node = next(s for s in node.inputs if s.is_linked).links[0].from_node
    assert node.image.name.startswith("mine")
