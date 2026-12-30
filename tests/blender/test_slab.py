"""Slabs: what one layer keeps the next does not get, and no pile gives back more than it was given."""

import math

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import real_size, slab, tear


@pytest.fixture(autouse=True)
def _scene(enabled):
    """A ball a decimetre wide under an even white sky, before a black wall."""
    for kind in ("objects", "meshes", "materials", "node_groups", "lights", "worlds"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    scene = bpy.context.scene
    scene.pop(real_size.METRE, None)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, segments=64, ring_count=32)
    bpy.context.object.name = "Ball"
    bpy.context.object.data.shade_smooth()
    bpy.context.object.data.materials.append(bpy.data.materials.new("Before"))
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.type, camera.data.ortho_scale, camera.data.clip_start = "ORTHO", 0.08, 0.01
    camera.location, camera.rotation_euler = (0, -1, 0), (math.pi / 2, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera, scene.view_settings.view_transform = camera, "Raw"
    bpy.context.view_layer.update()
    yield


def _run(**how):
    out = REGISTRY.invoke("lookdev.layers", {"objects": "Ball"} | how, bpy.context, actor="human")
    bpy.context.view_layer.update()
    return out


def _shot(folder, engine="BLENDER_EEVEE"):
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.eevee.taa_render_samples = 32
    if engine == "CYCLES":
        scene.cycles.samples, scene.cycles.device = 64, "CPU"
    scene.render.resolution_x = scene.render.resolution_y = 60
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = str(folder / "x.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    out = np.empty(60 * 60 * 4, np.float32)
    image.pixels.foreach_get(out)
    bpy.data.images.remove(image)
    return out.reshape(60, 60, 4)[..., :3]


def _middle(shot):
    return shot[22:38, 22:38].mean(axis=(0, 1))


@pytest.fixture
def _white(monkeypatch):
    """Slabs of our own to reckon with: the paint is white, the shine is that of glass."""
    white, one = (1, 1, 1, 1), (1.0, 1.0, 1.0, 1)
    plain = {"反光": (0, 0, 0, 1), "粗糙": 1.0}
    monkeypatch.setitem(slab.SLABS, "白", {"Base Color": white})
    monkeypatch.setitem(slab.SLABS, "白绒", {"Base Color": white, "绒毛": 1.0})
    monkeypatch.setitem(slab.SLABS, "玻璃", {"透过色": one, "粗糙": 0.3})
    monkeypatch.setitem(slab.SLABS, "红", plain | {"Base Color": (0.8, 0, 0, 1)})
    monkeypatch.setitem(slab.SLABS, "绿", plain | {"Base Color": (0, 0.8, 0, 1)})
    monkeypatch.setitem(slab.SLABS, "半红", plain | {"Base Color": (0.8, 0, 0, 1), "盖住": 0.5})
    dye = {"Base Color": (0, 0, 0, 1), "透过色": (0.5, 1, 1, 1), "厚": 2.0}
    monkeypatch.setitem(slab.SLABS, "染", plain | dye)


@pytest.mark.parametrize("engine", ["BLENDER_EEVEE", "CYCLES"])
@pytest.mark.parametrize(
    "pile", ["白", "白绒", "玻璃 > 白", "玻璃 > 玻璃 > 玻璃 > 白绒", "斑驳(白|玻璃) > 白"]
)
def test_white_in_white_is_white_and_never_more(tmp_path, _white, pile, engine):
    assert _run(layers=pile).ok
    seen = _middle(_shot(tmp_path, engine))
    assert (seen < 1.03).all() and (seen > 0.8).all()


@pytest.mark.parametrize("engine", ["BLENDER_EEVEE", "CYCLES"])
def test_a_layer_hides_dyes_or_shares(tmp_path, _white, engine):
    def seen(pile):
        assert _run(layers=pile).ok
        return _middle(_shot(tmp_path, engine))

    assert seen("红 > 绿") == pytest.approx([0.8, 0, 0], abs=0.03)
    assert seen("半红 > 绿") == pytest.approx([0.4, 0.4, 0], abs=0.03)
    # Two millimetres that halve the red each; seen squarely, no longer way.
    assert seen("染 > 白") == pytest.approx([0.25, 1.0, 1.0], abs=0.08)
    mixed = seen("平纹(红|绿)")
    assert mixed[0] == pytest.approx(mixed[1], rel=0.15) and mixed[0] > 0.15 and mixed[2] < 0.02


def test_what_is_left_under_the_last_one_is_seen_through(tmp_path, _white):
    bpy.context.scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0.2, 0), rotation=(math.pi / 2, 0, 0))
    wall = bpy.data.materials.new("Wall")
    wall.node_tree.nodes.clear()
    glow, out = (wall.node_tree.nodes.new(f"ShaderNode{k}") for k in ("Emission", "OutputMaterial"))
    glow.inputs[0].default_value = (1, 1, 1, 1)
    wall.node_tree.links.new(glow.outputs[0], out.inputs[0])
    bpy.context.object.data.materials.append(wall)
    assert _run(layers="染").ok
    assert _middle(_shot(tmp_path)) == pytest.approx([0.25, 1, 1], abs=0.08)


def test_a_tear_opens_as_far_as_the_dial_says(tmp_path, _white):
    spot = bpy.data.objects.new("Spot", None)
    spot.location = (0, -0.06, 0)
    bpy.context.scene.collection.objects.link(spot)
    assert _run(layers="红 > 绿", at="Spot", hole=30.0).ok
    mat = bpy.data.objects["Ball"].data.materials[0]
    dial = next(n for n in mat.node_tree.nodes if n.type == "GROUP" and n.node_tree.name == tear.GROUP)
    green = []
    for much in (0.0, 0.5, 1.0):
        dial.inputs["撕开"].default_value = much
        seen = _shot(tmp_path)
        green.append(((seen[..., 1] > 0.4) & (seen[..., 0] < 0.3)).mean())
    assert green[0] == 0 and 0.01 < green[1] < green[2] < 0.7


def test_every_ready_pile_can_be_laid_and_taken_off():
    ball = bpy.data.objects["Ball"]
    for name in slab.PILES:
        assert _run(preset=name).ok
        assert ball.data.materials[0].name.startswith("复合·")
    assert _run(remove=True).outputs["removed"] == 1
    assert ball.data.materials[0].name == "Before" and len(bpy.data.materials) == 1
    assert not any(a.name.startswith("mrelay_") for a in ball.data.attributes)


def test_water_and_sweat_go_on_a_pile():
    assert _run(preset="掉漆").ok
    tree = bpy.data.objects["Ball"].data.materials[0].node_tree
    before = len(tree.nodes), len(tree.links)
    for op in ("lookdev.wet", "lookdev.sweat", "lookdev.thin_film"):
        assert REGISTRY.invoke(op, {"objects": "Ball"}, bpy.context, actor="human").ok
    for op in ("lookdev.wet", "lookdev.sweat", "lookdev.thin_film"):
        assert REGISTRY.invoke(op, {"objects": "Ball", "remove": True}, bpy.context, actor="human").ok
    assert (len(tree.nodes), len(tree.links)) == before


def test_it_says_what_it_cannot_read():
    assert "没有这种板" in _run(layers="清漆 > 豆腐").message
    assert "没有这种分布" in _run(layers="条纹(铁|金)").message
    assert "看不懂" in _run(layers="清漆 > ").message
