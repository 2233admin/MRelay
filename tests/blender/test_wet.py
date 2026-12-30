"""Water, sweat and scattering: each a layer of its own, each off again without a trace."""

import math

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import behind, real_size, toon_nodes, wet

LAYERS = ("lookdev.skin", "lookdev.sweat", "lookdev.wet", "lookdev.thin_film", "lookdev.sheer")


@pytest.fixture(autouse=True)
def _scene(enabled):
    """An upright leg of a thing, lit from the left."""
    for kind in ("objects", "meshes", "materials", "node_groups", "lights", "worlds"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    scene = bpy.context.scene
    scene.pop(real_size.METRE, None)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=1, depth=4)
    leg = bpy.context.object
    leg.name = "Leg"
    leg.data.shade_smooth()
    mat = bpy.data.materials.new("Skin")
    given = mat.node_tree.nodes["Principled BSDF"].inputs
    given["Base Color"].default_value = (0.7, 0.4, 0.3, 1)
    given["Roughness"].default_value = 1.0
    leg.data.materials.append(mat)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.rotation_euler, sun.data.energy = (math.pi / 2, 0, -1.2), 3
    scene.collection.objects.link(sun)
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.05, 0.05, 1)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", 2.0
    camera.location, camera.rotation_euler = (0, -5, 0), (math.pi / 2, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera, scene.view_settings.view_transform = camera, "Raw"
    bpy.context.view_layer.update()
    yield


def _run(op, **how):
    out = REGISTRY.invoke(op, {"objects": "Leg"} | how, bpy.context, actor="human")
    bpy.context.view_layer.update()
    return out


def _shot(folder, frame=1, engine="BLENDER_EEVEE"):
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.eevee.taa_render_samples = 16
    if engine == "CYCLES":
        scene.cycles.samples, scene.cycles.device = 8, "CPU"
    scene.render.resolution_x = scene.render.resolution_y = 120
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.frame_set(frame)
    scene.render.filepath = str(folder / "x.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    out = np.empty(120 * 120 * 4, np.float32)
    image.pixels.foreach_get(out)
    bpy.data.images.remove(image)
    return out.reshape(120, 120, 4)[..., :3]


def _moved(a, b):
    """The share of the picture that is not the same."""
    return (np.abs(a - b).max(axis=2) > 0.02).mean()


@pytest.mark.parametrize("engine", ["BLENDER_EEVEE", "CYCLES"])
def test_drops_sit_here_and_there(tmp_path, engine):
    dry = _shot(tmp_path, engine=engine)
    assert _run("lookdev.wet", size=300, soak=0.0).ok
    assert 0.02 < _moved(_shot(tmp_path, engine=engine), dry) < 0.6


def test_dry_is_dry(tmp_path):
    dry = _shot(tmp_path)
    assert _run("lookdev.wet", size=300, amount=0.0).ok
    assert _moved(_shot(tmp_path), dry) < 0.005


def test_some_drops_run_and_beads_stay(tmp_path):
    assert _run("lookdev.wet", size=300, running=0.0).ok
    assert _moved(_shot(tmp_path, 1), _shot(tmp_path, 60)) < 0.001
    assert _run("lookdev.wet", size=500, beads=0.0, running=1.0, speed=1000).ok
    assert _moved(_shot(tmp_path, 1), _shot(tmp_path, 60)) > 0.005


def test_drops_go_with_the_skin(tmp_path):
    """Moved by a shape key, the picture moves as a whole."""
    leg = bpy.data.objects["Leg"]
    leg.shape_key_add(name="Basis").value = 0
    key = leg.shape_key_add(name="Up")
    key.value = 0
    for point in key.data:
        point.co.z += 0.5
    assert _run("lookdev.wet", size=300, running=0.0, soak=0.0).ok
    before = _shot(tmp_path)
    key.value = 1
    after = _shot(tmp_path)
    assert _moved(after, before) > 0.02
    assert _moved(after[40:115], before[10:85]) < 0.02  # half a unit is 30 of the 120 lines


def test_wet_cloth_is_darker_and_skin_is_not(tmp_path):
    dry = _shot(tmp_path).mean()
    assert _run("lookdev.wet", preset="湿透", size=300, beads=0.0, running=0.0).ok
    dark = _shot(tmp_path).mean()
    assert _run("lookdev.wet", preset="湿透", size=300, beads=0.0, running=0.0, soak=0.0).ok
    assert dark < 0.75 * dry < 0.95 * _shot(tmp_path).mean()


def test_scattering_reddens_where_light_turns_to_shade(tmp_path):
    dry = _shot(tmp_path)[40:80].mean(axis=0)
    assert _run("lookdev.skin", depth=150).ok
    soft = _shot(tmp_path)[40:80].mean(axis=0)
    shade = dry[:, 0] < 0.15 * dry[:, 0].max()
    rim = np.flatnonzero(shade)[:8] if shade[-1] else np.flatnonzero(shade)[-8:]
    more = (soft - dry)[rim].mean(axis=0)
    assert more[0] > 0.02 and more[0] > 2 * more[2]


def test_nothing_is_laid_where_the_material_is_cut_out():
    tree = bpy.data.materials["Skin"].node_tree
    emission, hole = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeValue")
    out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
    tree.links.new(emission.outputs[0], out.inputs[0])
    tree.links.new(hole.outputs[0], tree.nodes["Principled BSDF"].inputs["Alpha"])
    for op in ("lookdev.skin", "lookdev.sweat", "lookdev.wet", "lookdev.thin_film"):
        assert _run(op).ok
    laid = [n for n in tree.nodes if any(n.get(k) for k in behind.LAID)]
    assert len(laid) == 4
    assert all(n.inputs["Alpha"].links[0].from_node == hole for n in laid)
    copy = {
        a
        for g in (wet.SHINE, "MRelay 次表面")
        for n in bpy.data.node_groups[g].nodes
        if n.type == "ATTRIBUTE"
        for a in [n.attribute_name]
    }
    assert toon_nodes.THROUGH_ATTR in copy


@pytest.mark.parametrize("order", [LAYERS, LAYERS[::-1], LAYERS[2:] + LAYERS[:2]])
def test_layers_stack_and_come_off_one_by_one(tmp_path, order):
    leg, mat = bpy.data.objects["Leg"], bpy.data.materials["Skin"]
    before, dry = (len(mat.node_tree.nodes), len(mat.node_tree.links)), _shot(tmp_path)
    for op in LAYERS:
        assert _run(op).ok
    for op in order:
        assert _run(op, remove=True).ok
    assert (len(mat.node_tree.nodes), len(mat.node_tree.links)) == before
    assert wet.PLACE not in leg.data.attributes
    assert _moved(_shot(tmp_path), dry) < 0.005


def test_sweat_stays_when_the_rain_is_wiped_off():
    leg, mat = bpy.data.objects["Leg"], bpy.data.materials["Skin"]
    assert _run("lookdev.sweat").ok and _run("lookdev.wet").ok
    assert _run("lookdev.wet", remove=True).ok
    assert "mrelay_sweat" in mat and "mrelay_wet" not in mat
    assert wet.PLACE in leg.data.attributes


def _roof(z):
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, z))
    bpy.context.view_layer.update()


def _open():
    leg = bpy.data.objects["Leg"].data
    return np.array([(v.co.z, leg.attributes[wet.OPEN].data[v.index].value) for v in leg.vertices])


def test_under_a_roof_it_stays_dry(tmp_path):
    assert _run("lookdev.wet", size=300).ok
    assert _open()[:, 1].min() == 1.0  # an upright side is not its own shelter
    _roof(2.5)
    dry = _shot(tmp_path)
    assert _run("lookdev.wet", size=300).ok
    assert _open()[:, 1].max() == 0.0
    assert _moved(_shot(tmp_path), dry) > 0.02
    assert _run("lookdev.wet", size=300, shelter=False).ok
    wetter = _shot(tmp_path)
    assert _run("lookdev.wet", remove=True).ok
    assert _moved(wetter, _shot(tmp_path)) > 0.02


@pytest.mark.parametrize("op", ["lookdev.wet", "lookdev.sweat", "lookdev.skin", "lookdev.thin_film"])
def test_the_size_is_real_however_big_the_model_is(tmp_path, op):
    """The same figure ten times as big, seen from ten times as far: the same picture."""
    how = {"thickness": 400.0, "vary": 200.0, "scale": 300.0} if op.endswith("film") else {}
    how |= {"size": 200.0, "running": 0.0} if op.endswith(("wet", "sweat")) else {}
    how |= {"depth": 100.0} if op.endswith("skin") else {}
    assert _run("lookdev.real_size", height=4.0).ok and _run(op, **how).ok
    small = _shot(tmp_path)
    leg, camera = bpy.data.objects["Leg"], bpy.context.scene.camera
    leg.scale = (10, 10, 10)
    camera.location.y, camera.data.ortho_scale = -50, 20
    bpy.context.view_layer.update()
    assert "没设过" not in _run(op, **how).message
    assert _moved(_shot(tmp_path), small) > 0.02
    assert _run("lookdev.real_size", height=4.0).ok and _run(op, **how).ok
    assert _moved(_shot(tmp_path), small) < 0.02


def test_it_says_so_when_the_size_looks_wrong():
    leg = bpy.data.objects["Leg"]
    assert "没设过真实比例" in _run("lookdev.wet").message  # four metres
    leg.scale = (0.4, 0.4, 0.4)
    bpy.context.view_layer.update()
    assert "没设过" not in _run("lookdev.wet").message


def test_skin_has_detail_of_its_own_size_and_gives_everything_back(tmp_path):
    """Seen close it is not one flat colour; from far away it is, on the whole, the colour it was."""
    leg, mat = bpy.data.objects["Leg"], bpy.data.materials["Skin"]
    real_size_of_a_leg = {"objects": "Leg", "height": 0.4}  # a leg of ten centimetres radius
    assert REGISTRY.invoke("lookdev.real_size", real_size_of_a_leg, bpy.context, actor="human").ok
    node = mat.node_tree.nodes["Principled BSDF"]
    before = {s.identifier: getattr(s, "default_value", None) for s in node.inputs if s.type == "VALUE"}
    count = len(mat.node_tree.nodes), len(mat.node_tree.links)
    assert _run("lookdev.skin", detail=0.0).ok
    plain = _shot(tmp_path)
    assert _run("lookdev.skin").ok
    fine = _shot(tmp_path)

    def grain(shot):
        return np.abs(np.diff(shot[30:90, 30:90], axis=0)).mean()

    assert grain(fine) > 2 * grain(plain)
    assert fine[30:90, 30:90].mean() == pytest.approx(plain[30:90, 30:90].mean(), rel=0.2)
    assert _run("lookdev.skin", remove=True).ok
    after = {s.identifier: getattr(s, "default_value", None) for s in node.inputs if s.type == "VALUE"}
    assert after == before and (len(mat.node_tree.nodes), len(mat.node_tree.links)) == count
    assert wet.PLACE not in leg.data.attributes


def test_the_rain_keeps_its_shelter_when_skin_is_laid_after_it():
    leg = bpy.data.objects["Leg"]
    assert _run("lookdev.wet").ok and _run("lookdev.skin").ok
    assert wet.OPEN in leg.data.attributes
    assert _run("lookdev.wet", remove=True).ok and wet.PLACE in leg.data.attributes
