"""Photography over a finished picture: what each step does to it, how it stacks, and that it comes off."""

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from test_pencil import _pixels, _run, _says  # noqa: E402

from mrelay.lookdev import overlay, photo  # noqa: E402

WIDE, HIGH = 160, 120


@pytest.fixture(autouse=True)
def stage(enabled):
    """A near white card on the left, a far one on the right, grey behind; flat colours, no light."""
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    scene = bpy.context.scene
    scene.render.engine, scene.view_settings.view_transform = "BLENDER_EEVEE", "Raw"
    scene.render.resolution_x, scene.render.resolution_y = WIDE, HIGH
    scene.eevee.taa_render_samples = 1
    scene.world = bpy.data.worlds.new("World")
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.2, 0.2, 0.2, 1)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", 4.0
    camera.location, camera.rotation_euler = (0, -10, 0), (np.pi / 2, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    _card("近", (-1, -5, 0), 1.0)
    _card("远", (1, 10, 0), 1.0)


def _card(name, at, level):
    bpy.ops.mesh.primitive_plane_add(size=1, location=at, rotation=(np.pi / 2, 0, 0))
    obj, mat = bpy.context.object, bpy.data.materials.new(name)
    obj.name = name
    tree = mat.node_tree
    tree.nodes.clear()
    glow, out = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeOutputMaterial")
    glow.inputs["Color"].default_value = (level, level, level, 1)
    tree.links.new(glow.outputs[0], out.inputs[0])
    obj.data.materials.append(mat)
    return obj


def _shot(tmp_path, frame=1):
    """(row from below, column, channel)"""
    scene = bpy.context.scene
    scene.frame_set(frame)
    scene.render.filepath = str(tmp_path / f"{frame}.png")
    bpy.ops.render.render(write_still=True)
    picture = _pixels(tmp_path / f"{frame}.png")
    return picture


def _edge(picture, left):
    """How many columns the border of a card takes, along the middle."""
    row = picture[HIGH // 2, :, 1]
    row = row[: WIDE // 2] if left else row[WIDE // 2 :]
    return ((row > 0.25) & (row < 0.95)).sum()


def test_it_comes_off_without_a_trace(tmp_path):
    scene = bpy.context.scene
    before = _shot(tmp_path)
    groups = set(bpy.data.node_groups)
    scene.render.use_compositing = False
    _run("lookdev.photography", preset="水下", defocus=5.0, focus="近")
    assert scene.view_layers[0].use_pass_z and not np.allclose(_shot(tmp_path), before, atol=0.05)
    _run("lookdev.photography", remove=True)
    assert scene.compositing_node_group is None and not scene.render.use_compositing
    assert not scene.view_layers[0].use_pass_z and set(bpy.data.node_groups) == groups
    assert np.allclose(_shot(tmp_path), before, atol=0.01)


def test_it_lies_over_the_paper_whichever_came_first(tmp_path):
    scene = bpy.context.scene
    scene.render.use_compositing = False
    for first, second in ((0, 1), (1, 0)):
        steps = [("lookdev.photography", {"preset": "夕阳"}), ("lookdev.pencil_paint", {"style": "水彩"})]
        for op, how in (steps[first], steps[second]):
            _run(op, **how)
        there = overlay.nodes_of(scene)
        assert there[photo.NAME].inputs[0].links[0].from_node == there[overlay.PAPER]
        gone = [("lookdev.photography", {"remove": True}), ("lookdev.pencil_paint", {"style": "去掉"})]
        _run(gone[first][0], **gone[first][1])
        assert scene.render.use_compositing and len(overlay.nodes_of(scene)) == 1
        _run(gone[second][0], **gone[second][1])
        assert scene.compositing_node_group is None and not scene.render.use_compositing


def test_every_preset_renders_and_says_what_can_be_keyed(tmp_path):
    plain = _shot(tmp_path)
    for name in list(photo.PRESETS)[1:]:
        dials = _run("lookdev.photography", preset=name).outputs["dials"]
        assert "淡出" in dials
        picture = _shot(tmp_path, 2)
        assert np.isfinite(picture).all() and np.abs(picture - plain).max() > 0.02, name


def test_a_gradient_lights_one_side_and_darkens_the_other(tmp_path):
    before = _shot(tmp_path)
    how = {"para_light": 0.8, "light_color": "#FF0000", "para_dark": 0.8, "dark_color": "#000000"}
    _run("lookdev.photography", **how, para_angle=0.0, para_reach=0.4)
    after = _shot(tmp_path)
    assert after[60, -3, 0] > before[60, -3, 0] + 0.2 and after[60, -3, 2] == pytest.approx(0.2, abs=0.02)
    assert after[60, 3, 0] < before[60, 3, 0] * 0.6
    assert after[60, 80] == pytest.approx(before[60, 80], abs=0.02)


def test_the_focus_moves_from_one_thing_to_another(tmp_path):
    _run("lookdev.photography", defocus=24.0, focus="近", focus_to="远", focus_start=2, focus_end=10)
    first, last = _shot(tmp_path, 1), _shot(tmp_path, 12)
    assert _edge(first, True) <= 2 < _edge(first, False)
    assert _edge(last, False) <= 2 < _edge(last, True)
    assert "focus" in _says("lookdev.photography", defocus=5.0)
    assert "没有" in _says("lookdev.photography", defocus=5.0, focus="无此物")


def test_glass_ripples_only_what_lies_behind_it(tmp_path):
    before = _shot(tmp_path)
    _run("lookdev.photography", wave=24.0, wave_from=10.0)
    one, two = _shot(tmp_path, 1), _shot(tmp_path, 20)
    left, right = np.s_[:, : WIDE // 2 - 12], np.s_[:, WIDE // 2 + 12 :]
    assert np.allclose(one[left], before[left], atol=0.05)
    assert np.abs(one[right] - before[right]).max() > 0.4 and np.abs(one[right] - two[right]).max() > 0.4


def test_a_shake_dies_away_and_never_shows_the_edge(tmp_path):
    how = {"shake": 20.0, "shake_start": 3, "shake_frames": 10}
    _run("lookdev.photography", **how)
    rest, hit, late = (_shot(tmp_path, f) for f in (1, 4, 30))
    assert np.allclose(rest, late, atol=0.01) and np.abs(hit - rest).max() > 0.4
    # A bright line along the border of the picture is out of the frame while it shakes.
    line = _card("边", (0, 0, 1.49), 3.0)
    line.scale = (5, 0.02, 1)
    _run("lookdev.photography", **how)
    assert _shot(tmp_path, 4)[:, :, 1].max() < 1.05


def test_only_lamps_burn_out(tmp_path):
    before = _shot(tmp_path)
    _run("lookdev.photography", glow=1.0, glow_from=1.0)
    assert np.allclose(_shot(tmp_path), before, atol=0.02)  # white paper is no lamp
    _card("灯", (0, 0, 1), 5.0)
    assert _shot(tmp_path)[72, 80, 1] > before[72, 80, 1] + 0.05


def test_colours_part_towards_the_edge(tmp_path):
    _run("lookdev.photography", split=12.0)
    after = _shot(tmp_path)
    assert np.abs(after[..., 0] - after[..., 2]).max() > 0.4
    assert after[60, 78:82, 0] == pytest.approx(after[60, 78:82, 2], abs=0.01)


def test_fades_and_keys(tmp_path):
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 40
    _run("lookdev.photography", fade_in=8, fade_out=8, fade_color="#FFFFFF")
    assert _shot(tmp_path, 1)[..., :3].min() > 0.98 and _shot(tmp_path, 40)[..., :3].min() > 0.98
    assert _shot(tmp_path, 20)[0, 0, 0] == pytest.approx(0.2, abs=0.01)
    assert "短于" in _says("lookdev.photography", fade_in=30, fade_out=30)
    _run("lookdev.photography", flicker=0.0, soft=0.0, split=1.0)
    dial = overlay.nodes_of(scene)[photo.NAME].inputs["淡出"]
    for frame, value in ((1, 0.0), (11, 1.0)):
        dial.default_value = value
        dial.keyframe_insert("default_value", frame=frame)
    assert _shot(tmp_path, 1)[0, 0, 0] == pytest.approx(0.2, abs=0.01)
    assert _shot(tmp_path, 11)[..., :3].max() < 0.01
    assert "还没选" in _says("lookdev.photography")


def _picture_on(name):
    """The card shows a picture: a white spot on black."""
    image = bpy.data.images.new("高光", 64, 64)
    y, x = np.mgrid[0:64, 0:64] / 63 - 0.5
    spot = (np.hypot(x, y) < 0.25).astype(np.float32)
    image.pixels.foreach_set(np.stack([spot, spot, spot, np.ones_like(spot)], -1).ravel())
    tree = bpy.data.objects[name].active_material.node_tree
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    tree.links.new(node.outputs[0], tree.nodes["Emission"].inputs[0])
    return tree


def test_pictures_shimmer_without_a_driver(tmp_path):
    tree = _picture_on("近")
    before, nodes = _shot(tmp_path), len(tree.nodes)
    _run("lookdev.shimmer", objects="近", amount=0.15, hold=2)
    one, same, other = (_shot(tmp_path, f) for f in (2, 3, 12))
    assert np.abs(one - before).max() > 0.4 and np.abs(other - one).max() > 0.4
    assert np.allclose(one, same, atol=0.01)  # held for two frames
    assert tree.animation_data is None or not tree.animation_data.drivers
    _run("lookdev.shimmer", objects="近", amount=0.15)  # again: not one on the other
    _run("lookdev.shimmer", objects="近", remove=True)
    assert len(tree.nodes) == nodes and not tree.nodes["Image Texture"].inputs["Vector"].is_linked
    assert np.allclose(_shot(tmp_path, 12), before, atol=0.01)
    assert "贴图" in _says("lookdev.shimmer", objects="远")


def test_a_tint_leaves_the_lamps_alight(tmp_path):
    _card("灯", (0, 0, 1), 5.0)
    _run("lookdev.photography", tint=1.0, tint_color="#0000FF")
    after = _shot(tmp_path)
    assert after[3, 3, 0] < 0.01 and after[3, 3, 2] == pytest.approx(0.2, abs=0.02)
    assert after[90, 80, 0] > 0.95


def test_paper_takes_a_lamp_for_white(tmp_path):
    _card("灯", (0, 0, 1), 8.0)
    _run("lookdev.pencil_paint", style="水彩")
    lamp = _shot(tmp_path)[86:94, 76:84, :3]
    assert lamp.min() > 0.6 and np.ptp(lamp, axis=-1).max() < 0.25


def test_the_outline_of_what_is_in_focus_stays_sharp(tmp_path):
    bpy.context.scene.render.resolution_percentage = 300
    bpy.data.materials["近"].node_tree.nodes["Emission"].inputs["Color"].default_value = (0.2, 0.2, 0.2, 1)
    _run("lookdev.pencil_lines", objects="近", outline=6.0, color="#000000")
    before = _shot(tmp_path)
    _run("lookdev.photography", defocus=30.0, focus="近")
    after = _shot(tmp_path)
    middle = np.s_[before.shape[0] // 2, : before.shape[1] // 2, 1]
    assert (before[middle] < 0.05).sum() >= 6
    assert (after[middle] < 0.1).sum() == pytest.approx((before[middle] < 0.1).sum(), abs=1)
