# SPDX-License-Identifier: GPL-3.0-only
"""One step to a film frame and back: what it changes, what it leaves alone, and that all of it comes off."""

import json
import math
from pathlib import Path

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import film, toon_ops
from test_toon import _ball, _camera, _core, _render, _run

# The first look builds a large group and then renders: over a minute on a busy computer, and a timeout that
# goes off inside Blender takes the whole run down with it.
pytestmark = pytest.mark.timeout(400)


@pytest.fixture(autouse=True)
def empty_scene(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj)


def _state(scene):
    cam = scene.camera.data.dof
    view, layer = scene.view_settings, scene.view_layers[0]
    return (
        scene.world, scene.compositing_node_group, view.view_transform, view.look, scene.eevee.use_raytracing,
        layer.use_pass_z, layer.use_pass_normal, layer.use_pass_position, cam.use_dof, cam.focus_distance,
        cam.aperture_fstop, len(scene.objects),
    )  # fmt: skip


@pytest.mark.parametrize("mood", film.MOODS)
def test_a_film_look_goes_on_and_comes_off(enabled, tmp_path, mood):
    ball = _ball("Toy")
    _camera()
    _run("lookdev.toon_apply", objects="Toy", part="cloth", outline=0.0)
    _run("lookdev.toon_light", azimuth=0.4)
    scene, core = bpy.context.scene, _core(ball)
    before = _state(scene), [repr(list(i.default_value)) if i.type == "RGBA" else i.default_value
                             for i in core.inputs if i.type in ("RGBA", "VALUE")]  # fmt: skip
    turn = np.array(bpy.data.objects[toon_ops.SUN].matrix_world)
    plain = _render(tmp_path / "plain.exr")
    for _ in range(2):  # a second run starts from the plain scene again
        _run("lookdev.toon_film", mood=mood, overlay=True)
    assert sum(film.DUST in o for o in scene.objects) == 1
    shown = _render(tmp_path / "film.exr")
    assert np.isfinite(shown).all() and np.abs(shown - plain).mean() > 0.03
    _run("lookdev.toon_film", mood="remove")
    after = _state(scene), [repr(list(i.default_value)) if i.type == "RGBA" else i.default_value
                            for i in core.inputs if i.type in ("RGBA", "VALUE")]  # fmt: skip
    assert after == before
    assert np.allclose(np.array(bpy.data.objects[toon_ops.SUN].matrix_world), turn, atol=1e-5)
    assert np.allclose(_render(tmp_path / "back.exr"), plain, atol=0.01)


def test_overlays_stay_off_unless_asked_for(enabled):
    _ball("Toy")
    _camera()
    result = _run("lookdev.toon_film", mood="spring")
    assert all(result.outputs["amounts"][k] == 0.0 for k in film.OVERLAY)
    assert result.outputs["converted"] == ["Toy"]
    assert not any(film.DUST in o for o in bpy.context.scene.objects)
    result = _run("lookdev.toon_film", mood="spring", beams=0.5)
    assert result.outputs["amounts"]["beams"] == 0.5 and result.outputs["amounts"]["leaks"] == 0.0


def test_the_edge_of_a_thrown_shadow_has_a_strip_of_its_own(enabled, tmp_path):
    """Between lit and shade lies a third colour, only beside a shadow that something else throws."""
    bpy.ops.mesh.primitive_plane_add(size=6, rotation=(math.pi / 2, 0, 0))
    wall = bpy.context.object
    wall.name = "Wall"
    wall.data.materials.append(bpy.data.materials.new("wall"))
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(-1.2, -1.0, 0), rotation=(math.pi / 2, 0, 0))
    blind = bpy.context.object
    blind.visible_camera = False
    _camera()
    _run("lookdev.toon_apply", objects="Wall", part="cloth", outline=0.0)
    _run("lookdev.toon_light", azimuth=-0.8, elevation=0.02)
    inputs = _core(wall).inputs
    inputs["Fringe Color"].default_value = (0.1, 1.0, 0.1, 1)
    row = _render(tmp_path / "off.exr")[48, :, :3]
    inputs["Shadow Fringe"].default_value = 0.2
    fringed = _render(tmp_path / "on.exr")[48, :, :3]
    green = fringed[:, 1] - fringed[:, 0]
    assert green.max() > (row[:, 1] - row[:, 0]).max() + 0.1
    dark = row.mean(axis=1) < row.mean(axis=1).max() * 0.9
    assert dark.any() and not dark.all()
    assert np.allclose(fringed[-8:], row[-8:], atol=0.02) or np.allclose(fringed[:8], row[:8], atol=0.02)


def test_thin_things_are_lit_through(enabled, tmp_path):
    bpy.ops.mesh.primitive_plane_add(size=6, rotation=(math.pi / 2, 0, 0))
    leaf = bpy.context.object
    leaf.name = "Leaf"
    leaf.data.materials.append(bpy.data.materials.new("leaf"))
    _camera()
    _run("lookdev.toon_apply", objects="Leaf", part="cloth", outline=0.0)
    _run("lookdev.toon_light", azimuth=math.pi, elevation=0.2)
    dark = _render(tmp_path / "a.exr")[48, 48, :3].mean()
    _core(leaf).inputs["Thin"].default_value = 1.0
    assert _render(tmp_path / "b.exr")[48, 48, :3].mean() > dark * 1.15


def test_without_a_camera_nothing_is_touched(enabled):
    _ball("Toy")
    before = set(bpy.data.worlds), set(bpy.data.materials)
    result = REGISTRY.invoke("lookdev.toon_film", {}, bpy.context, actor="human")
    assert not result.ok and "相机" in result.message
    assert (set(bpy.data.worlds), set(bpy.data.materials)) == before


def test_a_saved_look_leaves_the_camera_bound_part_out(enabled):
    _ball("Toy")
    _camera()
    _run("lookdev.toon_film", mood="sunset", overlay=True)
    file = Path(_run("lookdev.toon_export").outputs["folder"]) / "look.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    assert "bloom" in data["post"] and "film" not in data["post"]
    data["post"]["film"] = {"eye": "nowhere"}  # a file from elsewhere may still hold some
    file.write_text(json.dumps(data), encoding="utf-8")
    _run("lookdev.toon_import", file=str(file))
    assert "film" not in json.loads(bpy.context.scene.compositing_node_group["mrelay_values"])


def test_rain_and_the_cool_foreground_lie_on_level_ground_only(enabled, tmp_path):
    """Pools hold the sky on a floor, not on a wall; sink darkens what is near the camera."""
    for name, turn in (("Floor", 0.0), ("Wall", math.pi / 2)):
        bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0 if not turn else 3, 0), rotation=(turn, 0, 0))
        bpy.context.object.name = name
        coat = bpy.data.materials.new(name)
        coat.diffuse_color = (0.05, 0.05, 0.05, 1)
        bpy.context.object.data.materials.append(coat)
    _camera()
    camera = bpy.context.scene.camera
    camera.location = (0, -6, 3)
    render = bpy.context.scene.render
    render.resolution_x = render.resolution_y = 96  # the width of a line goes by the size of the frame
    camera.rotation_euler = (math.radians(68), 0, 0)
    seen = {}
    for name, given in {"dry": {}, "wet": {"wet": 1.0}, "sunk": {"sink": 1.0}}.items():
        # Next to nothing instead of nothing: what is off is built out, and building takes long.
        amounts = {"wet": 0.0001, "sink": 0.0001, "wear": 0.0, "brush": 0.0} | given
        assert _run("lookdev.toon_film", mood="dream", light=False, **amounts).ok
        seen[name] = _render(tmp_path / f"{name}.exr")[..., :3]
    high = seen["dry"].shape[0]
    top, bottom = slice(0, high // 8), slice(high - high // 4, high)
    if np.abs(seen["sunk"][top] - seen["dry"][top]).mean() > 0.01:
        top, bottom = bottom, top  # the picture's first row may be the lowest
    assert np.abs(seen["wet"] - seen["dry"]).max() > 0.03
    # The bloom carries a little of the floor up the wall.
    on_wall, on_floor = (np.abs(seen["wet"][part] - seen["dry"][part]).mean() for part in (top, bottom))
    assert on_wall < on_floor / 3
    assert np.abs(seen["sunk"][bottom] - seen["dry"][bottom]).mean() > 0.01
    assert np.abs(seen["sunk"][top] - seen["dry"][top]).mean() < 0.005


def test_turning_an_amount_keeps_the_built_paint(enabled):
    _ball("Toy")
    _camera()

    def paints():
        return [g for g in bpy.data.node_groups if film.PAINT_KEY in g]

    _run("lookdev.toon_film", mood="dream", wet=1.0)
    first = [g.as_pointer() for g in paints()]
    _run("lookdev.toon_film", mood="dream", wet=0.4)
    assert len(first) == 1 and [g.as_pointer() for g in paints()] == first
    _run("lookdev.toon_film", mood="remove")
    assert not paints()


def test_a_low_step_that_hides_its_own_wall_gets_a_line(enabled, tmp_path):
    """A board just above a floor, seen from its high side: no wall shows, and still a line is pressed."""
    for name, size, place in (("Floor", 12, (0, 0, 0)), ("Board", 2, (0, -1, 0.08))):
        bpy.ops.mesh.primitive_plane_add(size=size, location=place)
        bpy.context.object.name = name
        bpy.context.object.data.materials.append(bpy.data.materials.new(name))
    _camera()
    camera = bpy.context.scene.camera
    camera.location = (0, -6, 4)
    camera.rotation_euler = (math.radians(55), 0, 0)
    render = bpy.context.scene.render
    render.resolution_x = render.resolution_y = 96
    seen = []
    for edges in (0.0001, 1.0):
        still = {"wear": 0.0, "brush": 0.0, "sink": 0.0}
        assert _run("lookdev.toon_film", mood="dream", light=False, edges=edges, **still).ok
        seen.append(_render(tmp_path / f"{len(seen)}.exr")[:, 48, :3].mean(axis=1))
    change = seen[1] - seen[0]
    assert change.min() < -0.03
    assert np.median(np.abs(change)) < 0.005  # flat ground stays clean
