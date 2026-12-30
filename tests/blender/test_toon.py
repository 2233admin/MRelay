"""The toon pipeline: materials, modifiers, undoing them, and MaterialX that says the same as Blender."""

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import numpy as np
import pytest
from mathutils import Matrix, Vector

from mrelay.blender.operators import needs_dialog
from mrelay.core.ops import REGISTRY
from mrelay.lookdev import toon, toon_code, toon_lines, toon_mtlx, toon_nodes, toon_ops

# Several of these render more than once: on a busy computer that takes over a minute, and a timeout that goes
# off inside Blender takes the whole run down with it.
pytestmark = pytest.mark.timeout(400)


def _run(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert result.ok, result.message
    return result


def _ball(name, location=(0, 0, 0), color=(0.8, 0.3, 0.1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, location=location)
    obj = bpy.context.object
    obj.name = name
    bpy.ops.object.shade_smooth()
    mat = bpy.data.materials.new(name + ".mat")
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = color
    obj.data.materials.append(mat)
    return obj


@pytest.fixture(autouse=True)
def empty_scene(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj)


def _camera(orthographic=2.2):
    data = bpy.data.cameras.new("cam")
    data.type, data.ortho_scale = "ORTHO", orthographic
    cam = bpy.data.objects.new("cam", data)
    cam.location, cam.rotation_euler = (0, -6, 0), (math.pi / 2, 0, 0)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam


def _render(path, size=96):
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    pixels = np.array(image.pixels[:]).reshape(size, size, 4)
    bpy.data.images.remove(image)
    return pixels


def test_apply_keeps_the_source_and_remove_brings_it_back(enabled):
    head, hair = _ball("Head"), _ball("Bangs", (0, -0.2, 0.3))
    scene = bpy.context.scene
    before = (scene.world, scene.view_settings.view_transform, [o.data.materials[0] for o in (head, hair)])
    result = _run("lookdev.toon_apply", objects="Head,Bangs")
    assert result.outputs["parts"] == {"Head": ["face"], "Bangs": ["hair"]}
    core = toon_ops.npr_node(head.data.materials[0])
    assert tuple(core.inputs["Base Color"].default_value)[:3] == pytest.approx((0.8, 0.3, 0.1))
    assert [m.name for m in head.modifiers] == [toon_ops.OUTLINE]
    # Again: refreshed, not stacked.
    _run("lookdev.toon_apply", objects="Head,Bangs")
    assert len(head.data.materials) == 1 and len(head.modifiers) == 1
    _run("lookdev.toon_post")
    _run("lookdev.toon_remove")
    assert not head.modifiers and len(head.data.materials) == 1
    after = (scene.world, scene.view_settings.view_transform, [o.data.materials[0] for o in (head, hair)])
    assert after == before
    assert scene.compositing_node_group is None


def test_light_drives_the_materials(enabled):
    _ball("Shirt")
    _run("lookdev.toon_apply", objects="Shirt")
    _run("lookdev.toon_light", azimuth=1.2, elevation=0.3, color="#FF8000")
    graph = bpy.data.node_groups[toon_nodes.LIGHT].evaluated_get(bpy.context.evaluated_depsgraph_get())
    aim = [s.default_value for s in graph.nodes["aim"].inputs]
    want = (math.sin(1.2) * math.cos(0.3), -math.cos(1.2) * math.cos(0.3), math.sin(0.3))
    assert aim == pytest.approx(want, abs=1e-4)
    assert graph.nodes["color"].inputs[2].default_value == pytest.approx(0, abs=1e-6)


def test_eyes_show_through_the_bangs_but_not_through_the_face(enabled, tmp_path):
    _ball("Head", color=(0.9, 0.6, 0.5, 1))
    eye = _ball("Eye", (0, -0.98, 0), (0, 0, 1, 1))
    eye.scale = (0.3, 0.1, 0.3)
    hidden = _ball("Eye.Hidden", (0.6, 0, 0.0), (0, 0, 1, 1))
    hidden.scale = (0.1, 0.1, 0.1)
    bpy.ops.mesh.primitive_plane_add(size=1.8, location=(0, -1.3, 0), rotation=(math.pi / 2, 0, 0))
    bpy.context.object.name = "Bangs"
    bpy.context.view_layer.update()
    _camera()
    _run("lookdev.toon_apply", objects="Head,Eye,Eye.Hidden,Bangs", outline=0.0)
    covered = _render(tmp_path / "a.exr")
    _run("lookdev.toon_through", objects="Eye,Eye.Hidden", distance=1.6, alpha=0.5)
    seen = _render(tmp_path / "b.exr")
    change = np.abs(seen - covered)[..., :3].max(axis=2)
    assert change[48, 48] > 0.1  # the eye, half there
    at = 48 + round(0.6 / 2.2 * 96)
    assert change[48, at] < 0.02  # inside the head: stays hidden


def _painted_plane(name, at, size, alpha, tmp_path):
    """A wall towards the camera in one colour; alpha(x) from 0 at the left to 1 at the right."""
    bpy.ops.mesh.primitive_plane_add(size=size, location=at, rotation=(math.pi / 2, 0, 0))
    obj = bpy.context.object
    obj.name = name
    image = bpy.data.images.new(f"{name}.png", 64, 8, alpha=True)
    pixels = np.empty((8, 64, 4), np.float32)
    pixels[..., :3], pixels[..., 3] = (0.8, 0.4, 0.4), [alpha(x / 63) for x in range(64)]
    image.pixels.foreach_set(pixels.ravel())
    image.filepath_raw, image.file_format = str(tmp_path / f"{name}.png"), "PNG"
    image.save()
    mat = bpy.data.materials.new(name)
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(image.filepath_raw)
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    mat.node_tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
    obj.data.materials.append(mat)
    return obj, node.image


def test_the_alpha_of_the_bangs_says_where_eyes_show(enabled, tmp_path):
    _ball("Head", color=(0.9, 0.6, 0.5, 1))
    for x in (-0.4, 0.4):
        _ball(f"Eye{x}", (x, -0.95, 0), (0, 0, 1, 1)).scale = (0.2, 0.1, 0.2)
    _, painted = _painted_plane("Hair", (0, -1.3, 0), 1.8, lambda x: float(x > 0.5), tmp_path)
    _camera()
    _run("lookdev.toon_apply", objects="Head,Eye-0.4,Eye0.4,Hair", outline=0.0)
    left, right = (48 + round(x / 2.2 * 96) for x in (-0.4, 0.4))
    covered = _render(tmp_path / "a.exr")
    # The alpha nobody uses leaves no black on the hair, and the original picture is as it was.
    assert np.abs(covered[48, left, :3] - covered[48, right, :3]).max() < 0.05
    assert covered[48, left, 0] > 0.2 and painted.alpha_mode == "STRAIGHT"
    done = _run("lookdev.toon_through", objects="Eye-0.4,Eye0.4", face="Head", distance=1.6)
    assert done.outputs["hair"] == "Hair"
    change = np.abs(_render(tmp_path / "b.exr") - covered)[..., :3].max(axis=2)
    assert change[48, left] > 0.1 and change[48, right] < 0.02
    # Clear in the picture means that eyes may show there, not that the hair is gone.
    assert (
        toon_ops.npr_node(bpy.data.objects["Eye-0.4"].active_material).inputs["Through Alpha"].default_value
        < 0.6
    )
    _run("lookdev.toon_through", objects="Eye-0.4,Eye0.4", face="Head", distance=1.6, hair="none")
    change = np.abs(_render(tmp_path / "c.exr") - covered)[..., :3].max(axis=2)
    assert change[48, left] > 0.05 and change[48, right] > 0.05
    given = {"objects": "Eye0.4", "face": "Head", "hair": "Head"}
    assert not REGISTRY.invoke("lookdev.toon_through", given, bpy.context, actor="human").ok


def test_a_hole_inside_a_hair_card_counts_and_comes_back_in_any_order(enabled, tmp_path):
    _ball("Face", color=(0.9, 0.6, 0.5, 1))
    _ball("Eye", (0, -0.95, 0), (0, 0, 1, 1)).scale = (0.2, 0.1, 0.2)
    # One card, clear in the middle only: none of its corners is.
    _painted_plane("Hair", (0, -1.3, 0), 1.8, lambda x: float(abs(x - 0.5) > 0.2), tmp_path)
    _run("lookdev.toon_apply", objects="Face,Eye,Hair", outline=0.0)
    assert _run("lookdev.toon_through", objects="Eye").outputs["hair"] == "Hair"
    saved = _run("lookdev.toon_export", objects="Eye,Hair,Face").outputs["folder"]
    look = Path(saved) / "look.json"
    data = json.loads(look.read_text(encoding="utf8"))
    # The eye first: when its turn comes, the hair has no toon material yet.
    data["objects"] = {k: data["objects"][k] for k in ("Eye", "Hair", "Face")}
    look.write_text(json.dumps(data), encoding="utf8")
    _run("lookdev.toon_remove", objects="Face,Eye,Hair")
    _run("lookdev.toon_import", file=str(look))
    values = toon_ops._modifier_values(bpy.data.objects["Eye"], toon_nodes.THROUGH)
    assert values["Hair"] == bpy.data.objects["Hair"]


def test_the_pack_of_the_skill_is_valid(enabled, tmp_path):
    from mrelay.lookdev import toon_pack

    guide = Path(toon_ops.__file__).parents[1] / "agent/skills/bundled/toon-rendering/SKILL.md"
    code = guide.read_text(encoding="utf8").split("## 材质包")[1].split("```json")[1].split("```")[0]
    for name in ("hair", "hair_n", "mask", "lines", "ramp"):
        (tmp_path / f"{name}.png").write_bytes(b"")
    (tmp_path / "pack.json").write_text(code, encoding="utf8")
    assert toon_pack.read(tmp_path)
    assert not REGISTRY.invoke("lookdev.toon_pack", {}, bpy.context, actor="human").ok


def test_metal_is_dark_with_a_sharp_spot(enabled, tmp_path):
    _ball("Buckle", color=(0.3, 0.3, 0.3, 1))
    _camera()
    _run("lookdev.toon_apply", objects="Buckle", part="metal", style="pbr", outline=0.0)
    _run("lookdev.toon_light")
    core = toon_ops.npr_node(bpy.data.objects["Buckle"].material_slots[0].material)
    core.inputs["Reflection"].default_value = 0.0  # the lamp alone, without the surroundings
    core.inputs["Metal Real"].default_value = 0.0  # the drawn kind of metal
    looks = []
    for amount in (0.0, 1.0):
        core.inputs["Metal Shine"].default_value = amount
        looks.append(_render(tmp_path / f"{amount}.exr")[..., :3].mean(axis=2))
    before, after = looks
    assert after[86, 48] < before[86, 48] * 0.8  # lit, but away from the spot
    assert after.max() > before.max() * 1.2


def test_own_shadow_goes_and_the_shadow_of_others_stays(enabled, tmp_path):
    head = _ball("Head", color=(0.8, 0.8, 0.8, 1))
    bpy.ops.mesh.primitive_cube_add(size=0.3, location=(0, -1.05, 0))
    head.select_set(True)
    bpy.context.view_layer.objects.active = head
    bpy.ops.object.join()
    bpy.ops.mesh.primitive_cube_add(size=0.4, location=(0.45, -1.5, 0.55))
    bpy.context.object.scale.y = 0.1
    _camera()
    _run("lookdev.toon_apply", objects="Head", part="cloth", style="pbr", outline=0.0)
    _run("lookdev.toon_light")
    sun = bpy.data.objects[toon_ops.SUN]
    sun.matrix_world = Vector((0.5, -1.0, 0.7)).to_track_quat("Z", "Y").to_matrix().to_4x4()
    core = toon_ops.npr_node(head.material_slots[0].material)
    for name in ("Contact", "Edge Light"):
        core.inputs[name].default_value = 0.0
    core.inputs["Shade Gain"].default_value = 1.0  # shade as deep as it comes
    for name in ("Sky Light", "Shade Form"):
        core.inputs[name].default_value = 0.0

    def look(name, **params):
        _run("lookdev.toon_shadows", objects="Head", **params)
        image = _render(tmp_path / f"{name}.exr")[..., :3].mean(axis=2)
        # Beside the nose, under the plate, and in the open.
        return image[40, 41], image[55, 60], image[62, 28]

    nose, plate, bare = look("all")
    assert nose < bare * 0.7 and plate < bare * 0.7
    freed, still, _ = look("own", self_shadow=0.0)
    assert freed > nose * 1.3 and abs(still - plate) < 0.03
    # Without the shadow map, only what is close enough still throws one.
    core.inputs["Cast Shadow"].default_value = 1.0
    sun.data.use_shadow = False
    nose, plate, bare = look("near", near=1.0, length=0.3)
    # The close shadow stays where the broad one is left out, as on a face under its bangs.
    _core(bpy.data.objects["Head"]).inputs["Cast Shadow"].default_value = 0.0
    alone = look("alone", near=1.0, length=0.3)
    assert alone[0] < alone[2] * 0.7
    _core(bpy.data.objects["Head"]).inputs["Cast Shadow"].default_value = 1.0
    assert nose < bare * 0.7 and plate > bare * 0.9


def test_a_lamp_can_be_kept_for_some_objects(enabled, tmp_path):
    for name, x in (("Hair", -0.55), ("Coat", 0.55)):
        _ball(name, (x, 0, 0), (0.3, 0.3, 0.3, 1)).scale = (0.45,) * 3
    _camera()
    _run("lookdev.toon_apply", objects="Hair,Coat", part="cloth", outline=0.0)
    _run("lookdev.toon_light")
    lamp = bpy.data.objects.new("Rim", bpy.data.lights.new("Rim", "SUN"))
    lamp.data.energy = 6.0
    lamp.matrix_world = Vector((0, -0.4, -1)).to_track_quat("Z", "Y").to_matrix().to_4x4()

    def look(name):
        image = _render(tmp_path / f"{name}.exr")[..., :3].mean(axis=2)
        return image[32:38, 20:28].mean(), image[32:38, 68:76].mean()

    dark = look("none")
    bpy.context.scene.collection.objects.link(lamp)
    both = look("both")
    assert both[0] > dark[0] * 1.2 and both[1] > dark[1] * 1.2
    _run("lookdev.toon_light_group", lamps="Rim", objects="Hair")
    hair = look("hair")
    assert abs(hair[0] - both[0]) < 0.02 and abs(hair[1] - dark[1]) < 0.02
    # Kept for both, then the other one alone: the groups split without touching the first lamp.
    _run("lookdev.toon_light_group", lamps="Rim", objects="Hair,Coat")
    assert np.allclose(look("again"), both, atol=0.02)
    _run("lookdev.toon_light_group", lamps="Rim", objects="Coat")
    coat = look("coat")
    assert abs(coat[0] - dark[0]) < 0.02 and abs(coat[1] - both[1]) < 0.02
    _run("lookdev.toon_light_group", lamps="Rim", objects="all")
    assert np.allclose(look("all"), both, atol=0.02)
    # The key light kept for the coat adds nothing to the hair: as without it.
    bpy.context.scene.collection.objects.unlink(lamp)
    _run("lookdev.toon_light_group", lamps=toon_ops.SUN, objects="Coat")
    kept = look("kept")
    bpy.data.objects[toon_ops.SUN].hide_render = True
    assert abs(kept[0] - look("off")[0]) < 0.01 and abs(kept[1] - dark[1]) < 0.01


def test_cycles_traces_the_shadow_and_ignores_the_line(enabled, tmp_path):
    _ball("Head", color=(0.6, 0.6, 0.6, 1))
    bpy.ops.mesh.primitive_cube_add(size=0.4, location=(0.45, -1.5, 0.55))
    bpy.context.object.scale.y = 0.1
    _camera()
    _run("lookdev.toon_apply", objects="Head", part="cloth", style="pbr", outline=3.0)
    _run("lookdev.toon_light")
    bpy.data.objects[toon_ops.SUN].matrix_world = (
        Vector((0.5, -1.0, 0.7)).to_track_quat("Z", "Y").to_matrix().to_4x4()
    )
    _core(bpy.data.objects["Head"]).inputs["Shade Gain"].default_value = 1.0  # shade as deep as it comes
    _core(bpy.data.objects["Head"]).inputs["Sky Light"].default_value = 0.0
    scene = bpy.context.scene
    looks = {}
    for engine in ("eevee", "cycles"):
        before = (scene.render.engine, scene.cycles.samples, scene.eevee.taa_render_samples)
        _run("lookdev.toon_quality", engine=engine, samples=8)
        looks[engine] = _render(tmp_path / f"{engine}.exr")[..., :3].mean(axis=2)
        _run("lookdev.toon_quality", engine="restore")
        assert before == (scene.render.engine, scene.cycles.samples, scene.eevee.taa_render_samples)
    for image in looks.values():
        assert image[55, 60] < image[62, 28] * 0.7  # under the plate, and in the open
    for at in ((55, 60), (62, 28), (40, 48)):
        assert looks["cycles"][at] == pytest.approx(looks["eevee"][at], abs=0.08)


def test_cycles_keeps_the_shadow_of_others_under_its_own(enabled, tmp_path):
    head = _ball("Head", color=(0.8, 0.8, 0.8, 1))
    bpy.ops.mesh.primitive_cube_add(size=0.3, location=(0, -1.05, 0))
    head.select_set(True)
    bpy.context.view_layer.objects.active = head
    bpy.ops.object.join()
    # On the way from the nose to the light: the same spot lies in both shadows.
    bpy.ops.mesh.primitive_cube_add(size=0.6, location=(0.3, -1.65, 0.42))
    plate = bpy.context.object
    plate.scale.y = 0.1
    _camera()
    _run("lookdev.toon_apply", objects="Head", part="cloth", style="pbr", outline=0.0)
    _run("lookdev.toon_light")
    toward = Vector((0.5, -1.0, 0.7)).to_track_quat("Z", "Y").to_matrix().to_4x4()
    bpy.data.objects[toon_ops.SUN].matrix_world = toward
    _core(head).inputs["Shade Gain"].default_value = 1.0
    _core(head).inputs["Sky Light"].default_value = 0.0
    _run("lookdev.toon_shadows", objects="Head", self_shadow=0.0)
    _run("lookdev.toon_quality", engine="cycles", samples=8)
    both = _render(tmp_path / "both.exr")[40, 41, :3].mean()
    plate.hide_render = True
    own = _render(tmp_path / "own.exr")[40, 41, :3].mean()
    assert both < own * 0.7


def test_shade_takes_the_light_of_the_side_it_faces(enabled, tmp_path):
    world = bpy.data.worlds.new("sky")
    tree = world.node_tree
    back = next(n for n in tree.nodes if n.type == "BACKGROUND")
    up = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"], up.inputs[0])
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (1, 0.2, 0.1, 1), (0.1, 0.3, 1, 1)
    tree.links.new(up.outputs[2], ramp.inputs[0])
    tree.links.new(ramp.outputs[0], back.inputs[0])
    _ball("Coat", color=(0.7, 0.7, 0.7, 1))
    _camera()
    _run("lookdev.toon_apply", objects="Coat", part="cloth", outline=0.0)
    bpy.context.scene.world = world
    sun = bpy.data.objects[toon_ops.SUN]
    sun.matrix_world = Vector((0, 1, 0)).to_track_quat("Z", "Y").to_matrix().to_4x4()  # all in shade
    done = _run("lookdev.toon_ambient", amount=1.0)
    sky, ground = (np.array(done.outputs["sides"][k]) for k in (4, 5))
    assert sky[2] > sky[0] * 1.1 and ground[0] > ground[2] * 1.5
    image = _render(tmp_path / "a.exr")
    top, bottom = image[84, 48], image[12, 48]
    assert top[2] / top[0] > 1.3 * bottom[2] / bottom[0]


def test_a_face_without_a_map_gets_a_clean_shape(enabled, tmp_path):
    _ball("Face", color=(0.8, 0.6, 0.5, 1))
    for x in (-0.4, 0.4):
        _ball(f"Eye{x}", (x, -0.9, 0), (0, 0, 1, 1)).scale = (0.1, 0.1, 0.1)
    _camera()
    _run("lookdev.toon_apply", objects="Face,Eye-0.4,Eye0.4", outline=0.0)
    core = toon_ops.npr_node(bpy.data.objects["Face"].material_slots[0].material)
    assert core.inputs["Eye Level"].default_value == pytest.approx(0.0, abs=0.05)
    sun = bpy.data.objects[toon_ops.SUN]

    def look(name, toward):
        sun.matrix_world = Vector(toward).to_track_quat("Z", "Y").to_matrix().to_4x4()
        return _render(tmp_path / f"{name}.exr")[..., :3].mean(axis=2)

    high = look("high", (0.1, -0.5, 1))
    assert abs(high[25, 48] - high[60, 48]) < 0.1  # light from above leaves the mouth as bright as the brow
    side = look("side", (1, 0.05, 0.3))
    cheek, beside, brow = side[34:42, 32:42].max(), side[37, 16], side[58:66, 32:42].max()
    assert cheek > beside * 1.15 and cheek > brow * 1.15


def test_one_step_takes_a_character_all_the_way(enabled, tmp_path):
    _ball("Face", color=(0.9, 0.6, 0.5, 1))
    _ball("Eye", (0, -0.95, 0), (0, 0, 1, 1)).scale = (0.2, 0.1, 0.2)
    _painted_plane("Hair", (0, -1.3, 0), 1.8, lambda x: float(x > 0.9), tmp_path)
    _camera()
    scene = bpy.context.scene
    scene.world = sky = bpy.data.worlds.new("hdri")
    sky.node_tree.nodes.new("ShaderNodeTexEnvironment")
    done = _run("lookdev.toon_character", style="pbr")
    assert scene.world == sky  # not swapped for the plain backdrop
    assert set(done.outputs["parts"]) == {"Face", "Eye", "Hair"} and done.outputs["todo"] == []
    assert bpy.data.objects["Eye"].modifiers.get(toon_nodes.THROUGH)
    core = toon_ops.npr_node(bpy.data.objects["Face"].material_slots[0].material)
    assert core.inputs["Self Shadow"].default_value == 0.0
    assert core.inputs["Cast Shadow"].default_value == 0.0  # no slivers of light under the bangs
    assert toon_ops.RIM in scene.objects and scene.compositing_node_group
    sun = scene.objects[toon_ops.SUN]
    aim = sun.matrix_world.to_quaternion() @ Vector((0, 0, 1))
    assert aim.y < -0.7 and 0.2 < aim.z < 0.5
    sun.matrix_world = Matrix.Rotation(1.0, 4, "X")  # moved by hand: the next run keeps it
    bpy.context.view_layer.update()
    placed = sun.matrix_world.copy()
    _run("lookdev.toon_character", style="pbr")
    assert np.allclose(sun.matrix_world, placed, atol=1e-5)
    _run("lookdev.toon_remove", objects="Face,Eye,Hair")
    assert scene.world == sky
    _run("lookdev.toon_remove")
    assert toon_ops.RIM not in bpy.data.objects and scene.compositing_node_group is None


def test_one_step_keeps_to_its_character(enabled):
    """A face known by its material, eyes that are no mesh, and another character beside it."""
    _ball("Mesh.001", color=(0.9, 0.6, 0.5, 1)).data.materials[0].name = "Face"
    _ball("Eye", (0, -0.95, 0)).scale = (0.2, 0.1, 0.2)
    _ball("Hair", (0, 0, 0.4))
    brow = bpy.data.objects.new("Brow", bpy.data.curves.new("Brow", "CURVE"))
    bpy.context.scene.collection.objects.link(brow)
    brow.data.materials.append(bpy.data.materials.new("Brow"))
    _ball("OtherCoat", (9, 0, 0))
    _run("lookdev.toon_apply", objects="OtherCoat", part="cloth")
    other = _core(bpy.data.objects["OtherCoat"])
    other.inputs["World Tint"].default_value = 0.77
    done = _run("lookdev.toon_character", objects="Mesh.001,Eye,Hair,Brow")
    assert bpy.data.objects["Eye"].modifiers.get(toon_nodes.THROUGH)
    assert any("Brow" in line and "网格" in line for line in done.outputs["todo"])
    assert other.inputs["World Tint"].default_value == pytest.approx(0.77)
    assert not other.inputs["World Color"].is_linked
    assert needs_dialog(REGISTRY.get("lookdev.toon_character"))


def test_each_scene_loses_its_own_rim(enabled):
    _ball("Hair")
    _run("lookdev.toon_character", objects="Hair")
    override, first, second = _other_scene()
    with override:
        second.collection.objects.link(bpy.data.objects.new("HairB", bpy.data.objects["Hair"].data.copy()))
        _run("lookdev.toon_character", objects="HairB")
        assert [o for o in second.objects if o.get(toon_ops.RIM)]
        _run("lookdev.toon_remove")
    assert not [o for o in second.objects if o.get(toon_ops.RIM)]
    assert [o for o in first.objects if o.get(toon_ops.RIM)]


@pytest.mark.parametrize("first", ["toon_quality", "toon_apply"])
def test_removal_brings_back_what_was_there_first(enabled, first):
    _ball("Coat")
    scene = bpy.context.scene
    scene.render.engine, scene.eevee.use_raytracing = "CYCLES", False
    steps = [("lookdev.toon_quality", {"engine": "eevee"}), ("lookdev.toon_apply", {"objects": "Coat"})]
    for op, given in steps if first == "toon_quality" else steps[::-1]:
        _run(op, **given)
    assert scene.render.engine == "BLENDER_EEVEE"
    _run("lookdev.toon_remove")
    assert scene.render.engine == "CYCLES" and not scene.eevee.use_raytracing


def test_another_part_leaves_nothing_of_the_face(enabled):
    ball = _ball("Thing")
    _run("lookdev.toon_apply", objects="Thing", part="face", style="pbr")
    assert _core(ball).inputs["Face Shape"].default_value == 1.0
    _run("lookdev.toon_apply", objects="Thing", part="cloth")
    changed = {n: s.default_value for n, s in _core(ball).inputs.items() if s.type == "VALUE"}
    fresh = _ball("Fresh", (5, 0, 0))
    _run("lookdev.toon_apply", objects="Fresh", part="cloth")
    want = {n: s.default_value for n, s in _core(fresh).inputs.items() if s.type == "VALUE"}
    assert changed == pytest.approx(want, rel=0.01)  # distances follow the size of the object


def test_metal_known_by_its_value_takes_a_kind(enabled):
    ball = _ball("Coat")
    surface = next(n for n in ball.data.materials[0].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    surface.inputs["Metallic"].default_value = 1.0
    _run("lookdev.toon_apply", objects="Coat", part="cloth", style="pbr")
    assert _core(ball).inputs["Metal"].default_value == 1.0
    _run("lookdev.toon_metal_kind", objects="Coat", kind="gold")


def test_a_sun_that_is_out_lights_nothing_in_cycles(enabled, tmp_path):
    ball = _ball("Coat", color=(0.6, 0.6, 0.6, 1))
    _camera()
    _run("lookdev.toon_apply", objects="Coat", part="cloth", outline=0.0)
    _core(ball).inputs["Reflection"].default_value = 0.0
    _run("lookdev.toon_quality", engine="cycles", samples=4)
    sun = bpy.data.objects[toon_ops.SUN]
    level = {}
    for name, energy, hidden in (("on", math.pi, False), ("out", 0.0, False), ("hidden", math.pi, True)):
        sun.data.energy, sun.hide_render = energy, hidden
        level[name] = _render(tmp_path / f"{name}.exr")[30:60, 30:60, :3].mean()
    assert level["out"] < level["on"] * 0.6
    assert level["hidden"] == pytest.approx(level["out"], abs=0.01)


def test_tone_sinks_the_dark_and_rolls_off_the_bright(enabled, tmp_path):
    _ball("Shirt", color=(0.8, 0.8, 0.8, 1))
    _camera()
    _run("lookdev.toon_apply", objects="Shirt", outline=0.0)
    quiet = {"bloom": 0.0, "saturation": 1.0, "vignette": 0.0}
    _run("lookdev.toon_post", **quiet)
    plain = _render(tmp_path / "a.exr")[..., 1]
    _run("lookdev.toon_post", tone=1.0, **quiet)
    film = _render(tmp_path / "b.exr")[..., 1]
    x = plain[48]
    want = x * (x * 1.158 + 0.0515) / (x * (x + 0.293) + 0.474)
    assert np.abs(film[48] - want).max() < 0.03  # the light is all but white: the colour hardly plays in
    assert film[48].min() < plain[48].min() * 0.8


def test_real_metal_only_mirrors(enabled, tmp_path):
    ball, shirt = _ball("Badge"), _ball("Shirt", (0, 0, -9))
    _camera()
    with pytest.raises(AssertionError, match="没有金属"):
        _run("lookdev.toon_apply", objects="Shirt")
        _run("lookdev.toon_metal_kind", objects="Shirt", kind="gold")
    _run("lookdev.toon_metal_kind", objects="Badge", kind="gold")
    core = toon_ops.npr_node(ball.data.materials[0])
    assert tuple(core.inputs["Base Color"].default_value)[:3] == pytest.approx((1.0, 0.766, 0.336))
    world = bpy.data.worlds.new("night")
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0, 0, 0, 1)
    bpy.context.scene.world = world
    core.inputs["Metal Studio"].default_value = 0.0
    lamp = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "POINT"))
    lamp.data.energy, lamp.data.shadow_soft_size, lamp.location = 900, 0.2, (-3, -4, 3)
    bpy.context.scene.collection.objects.link(lamp)
    disc = np.hypot(*(np.mgrid[:96, :96] - 47.5)) < 36
    seen = _render(tmp_path / "m.exr")[..., 0][disc]
    assert seen.max() > 1.0 and np.median(seen) < 0.12  # spots on black, no coat of paint
    core.inputs["Metal Studio"].default_value = 1.0
    assert np.median(_render(tmp_path / "s.exr")[..., 0][disc]) > 0.2  # something to mirror
    assert shirt.data.materials[0]


def test_shade_is_lit_by_the_sky(enabled, tmp_path):
    ball = _ball("Shirt")
    _camera()
    _run("lookdev.toon_apply", objects="Shirt", outline=0.0)
    _run("lookdev.toon_light", azimuth=math.pi, elevation=0.0)  # from behind: all shade
    core = toon_ops.npr_node(ball.data.materials[0])

    def shade(**values):
        for name, value in values.items():
            core.inputs[name].default_value = value
        pixels = _render(tmp_path / "s.exr")[..., 0]
        return pixels[78, 48], pixels[18, 48]  # near the top, near the bottom

    top, bottom = shade(**{"Sky Shade": 0.0})
    assert top == pytest.approx(bottom, rel=0.05)
    top, below = shade(**{"Sky Shade": 1.0})
    assert top > below * 1.4 and below < bottom
    assert shade(**{"Shade Gain": 0.5})[0] == pytest.approx(top * 0.5, rel=0.1)


def _line(obj):
    """How far the hull stands off the surface, by point of the mesh. The hull follows the body."""
    for mod in obj.modifiers:  # how far it also stands back from the camera is not its width
        if mod.type == "NODES" and mod.node_group.name == toon_nodes.OUTLINE:
            toon_ops._node_modifier(obj, mod.node_group, **{"Set Back": 0.0})
    bpy.context.view_layer.update()
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    points = np.array([v.co for v in mesh.vertices])
    count = len(obj.data.vertices)
    assert len(points) == 2 * count
    return points[:count], np.linalg.norm(points[count:] - points[:count], axis=1)


def test_outline_is_heavier_in_the_shade_and_thinner_at_tips(enabled):
    ball = _ball("Shirt")
    _run("lookdev.toon_apply", objects="Shirt")
    _run("lookdev.toon_light", azimuth=0.0, elevation=1.5)
    even = _run("lookdev.toon_outline", objects="Shirt", taper=0.0, light=0.0).outputs["width"]
    assert even == pytest.approx(0.004, abs=1e-4)  # two thousandths of two metres
    assert _line(ball)[1] == pytest.approx(even, rel=0.02)
    _run("lookdev.toon_outline", objects="Shirt", taper=0.0, light=1.0)
    points, width = _line(ball)
    assert width[points[:, 2] < -0.9].min() > 2 * width[points[:, 2] > 0.9].max()

    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=0.5, depth=4, location=(3, 0, 0))
    cone = bpy.context.object
    cone.name = "Hair"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.subdivide(number_cuts=12)
    bpy.ops.object.mode_set(mode="OBJECT")
    _run("lookdev.toon_apply", objects="Hair", outline=10.0)
    _run("lookdev.toon_outline", objects="Hair", width=10.0, taper=1.0, light=0.0)
    points, width = _line(cone)
    assert width[points[:, 2] > 1.9].max() < 0.5 * np.median(width[np.abs(points[:, 2] + 1) < 0.3])


def test_outline_width_can_be_painted(enabled):
    ball = _ball("Shirt")
    _run("lookdev.toon_apply", objects="Shirt")
    _run("lookdev.toon_outline", objects="Shirt", taper=0.0, light=0.0, paint=True)
    group = ball.vertex_groups[toon_nodes.WEIGHT]
    top = [v.index for v in ball.data.vertices if v.co.z > 0.5]
    group.add(top, 0.0, "REPLACE")
    points, width = _line(ball)
    assert width[points[:, 2] > 0.5].max() < 1e-6 and width[points[:, 2] < 0].min() > 0.003
    # Tuning again keeps what was painted.
    _run("lookdev.toon_outline", objects="Shirt", taper=0.0, light=0.0, paint=True)
    assert _line(ball)[1][top].max() < 1e-6


def test_outline_holds_its_width_over_distance(enabled):
    ball = _ball("Shirt")
    _camera()
    cam = bpy.context.scene.camera
    cam.data.type = "PERSP"
    bpy.context.view_layer.update()
    _run("lookdev.toon_apply", objects="Shirt")
    _run("lookdev.toon_outline", objects="Shirt", taper=0.0, light=0.0, distance=1.0)
    near = np.median(_line(ball)[1])
    cam.location.y = -18
    assert np.median(_line(ball)[1]) == pytest.approx(near * 3, rel=0.05)


def test_modifiers_added_later_come_before_the_line(enabled):
    ball = _ball("Shirt")
    _run("lookdev.toon_apply", objects="Shirt")
    ball.modifiers.new("smooth", "SUBSURF")
    _run("lookdev.toon_fur", objects="Shirt")
    assert ball.modifiers[-1].name == toon_nodes.OUTLINE


def test_other_lights_reach_the_material(enabled, tmp_path):
    _ball("Shirt")
    _camera()
    _run("lookdev.toon_apply", objects="Shirt", outline=0.0)
    before = _render(tmp_path / "a.exr")
    lamp = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "POINT"))
    lamp.data.energy, lamp.location = 300, (-4, -2, 0)
    bpy.context.scene.collection.objects.link(lamp)
    change = (_render(tmp_path / "b.exr") - before)[48, :, :3].max(axis=1)
    assert change[12:20].min() > 0.05  # the side it stands on
    assert abs(change[70:80]).max() < 0.02  # and not the other


def test_every_light_has_its_own_hard_edge_and_leaves_the_key_shadow(enabled, tmp_path):
    ball = _ball("Shirt")
    _camera()
    _run("lookdev.toon_apply", objects="Shirt", outline=0.0)
    core = toon_ops.npr_node(ball.data.materials[0])
    for name in ("Rim", "Specular", "Contact"):
        core.inputs[name].default_value = 0.0
    before = _render(tmp_path / "a.exr")[48, :, 0]
    lamp = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "SUN"))
    lamp.data.energy, lamp.rotation_euler = (
        math.pi,
        (0, -math.pi / 2, 0),
    )  # from the left, as strong as the key
    bpy.context.scene.collection.objects.link(lamp)
    after = _render(tmp_path / "b.exr")[48, :, 0]
    change = after - before
    # In the shade the new light arrives with one step, not a gradient.
    assert change[6:10].min() > 0.3
    assert abs(change[60:88]).max() < 0.01
    core.inputs["Fill"].default_value = 0.0
    assert np.abs(_render(tmp_path / "c.exr")[48, 4:92, 0] - before[4:92]).max() < 0.02


def test_hatching_stays_in_the_shade(enabled, tmp_path):
    ball = _ball("Shirt")
    _camera()
    _run("lookdev.toon_apply", objects="Shirt", outline=0.0)
    core = toon_ops.npr_node(ball.data.materials[0])
    before = _render(tmp_path / "a.exr")[..., :3]
    core.inputs["Hatch"].default_value, core.inputs["Hatch Scale"].default_value = 1.0, 6.0
    change = np.abs(_render(tmp_path / "b.exr")[..., :3] - before).max(axis=2)
    assert change[10:30, 20:45].max() > 0.05  # low on the ball, away from the light
    assert change[60:80, 50:70].max() < 0.01


def test_apply_moves_an_older_material_to_the_new_core(enabled):
    ball = _ball("Shirt")
    _run("lookdev.toon_apply", objects="Shirt")
    mat = ball.data.materials[0]
    core = toon_ops.npr_node(mat)
    core.node_tree["mrelay_npr"] = 1
    core.node_tree.interface.remove(core.node_tree.interface.items_tree["Contact"])
    old = core.node_tree
    _run("lookdev.toon_apply", objects="Shirt")
    core = toon_ops.npr_node(ball.data.materials[0])
    assert ball.data.materials[0] == mat and core.node_tree != old
    assert core.inputs["Contact"].default_value == pytest.approx(toon.PRESETS["cloth"]["Contact"])
    assert tuple(core.inputs["Base Color"].default_value)[:3] == pytest.approx((0.8, 0.3, 0.1))
    assert core.inputs["Normal"].is_linked and mat.node_tree.get_output_node("EEVEE").inputs[0].is_linked


def _strokes(line):
    data = line.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    return {layer.name: layer.frames[0].drawing.strokes for layer in data.layers}


def test_lines_are_sorted_by_pen_and_replace_the_hull(enabled):
    _camera()
    ball = _ball("Shirt")
    bpy.ops.mesh.primitive_cube_add(size=0.8, location=(0.6, -0.9, 0), rotation=(0.4, 0, 0.6))
    box = bpy.context.object
    box.name = "Buckle"
    _run("lookdev.toon_apply", objects="Shirt,Buckle")
    line = bpy.context.scene.objects[_run("lookdev.toon_lines").outputs["line"]]
    assert not ball.modifiers and not box.modifiers
    bpy.context.view_layer.update()
    found = _strokes(line)
    assert all(len(found[pen]) for pen in ("外轮廓", "内轮廓", "结构线"))
    # Pressure: thinner at the ends than in the middle.
    radii = [p.radius for p in max(found["结构线"], key=lambda s: len(s.points)).points]
    assert radii[0] < 0.6 * max(radii)
    _run("lookdev.toon_lines", hidden=True)
    line = bpy.context.scene.objects[toon_lines.NAME]
    bpy.context.view_layer.update()
    assert len(_strokes(line)["隐藏线"])

    file = Path(_run("lookdev.toon_export").outputs["folder"]) / "look.json"
    _run("lookdev.toon_remove")
    assert toon_lines.find(bpy.context.scene) is None and toon_lines.SOURCE not in bpy.data.collections
    _run("lookdev.toon_import", file=str(file))
    assert "隐藏线" in bpy.data.objects[toon_lines.NAME].data.layers


def test_pbr_style_takes_metal_and_roughness_from_the_source(enabled):
    armour, belt = _ball("Shirt"), _ball("Belt")
    tree = armour.data.materials[0].node_tree
    old = tree.nodes["Principled BSDF"]
    maps = {}
    for name, socket in (("metal map", "Metallic"), ("rough map", "Roughness")):
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = maps[socket] = bpy.data.images.new(name, 4, 4)
        tree.links.new(node.outputs["Color"], old.inputs[socket])
    belt.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.71
    _run("lookdev.toon_apply", objects="Shirt,Belt", style="pbr")
    core = toon_ops.npr_node(armour.data.materials[0])
    assert core.inputs["Metal"].links[0].from_node.image == maps["Metallic"]
    assert toon_ops.npr_node(belt.data.materials[0]).inputs["Roughness"].default_value == pytest.approx(0.71)

    result = _run("lookdev.toon_export")
    assert not result.outputs["not_exported"]
    folder = Path(result.outputs["folder"])
    _run("lookdev.toon_remove")
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    core = toon_ops.npr_node(armour.data.materials[0])
    for name in ("Metal", "Roughness"):
        image = core.inputs[name].links[0].from_node.image
        assert Path(image.filepath).parent == folder / "textures"
        assert image.colorspace_settings.name == "Non-Color"
    assert armour.data.materials[0][toon_ops.STYLE] == "pbr"
    # Back to cel: the preset rules again.
    _run("lookdev.toon_apply", objects="Shirt", style="cel")
    assert not toon_ops.npr_node(armour.data.materials[0]).inputs["Metal"].is_linked


def test_ball_sheet_leaves_the_file_as_it_was(enabled):
    _ball("Shirt")
    _run("lookdev.toon_apply", objects="Shirt")
    kinds = ("scenes", "objects", "meshes", "materials", "lights", "cameras", "worlds")
    before = {k: sorted(x.name for x in getattr(bpy.data, k)) for k in kinds}
    for names in ("", "Shirt"):
        file = Path(_run("lookdev.toon_balls", objects=names).outputs["file"])
        image = bpy.data.images.load(str(file))
        pixels = np.array(image.pixels[:]).reshape(-1, 4)[:, :3]
        bpy.data.images.remove(image)
        assert len(np.unique((pixels * 15).round(), axis=0)) > 5
    assert {k: sorted(x.name for x in getattr(bpy.data, k)) for k in kinds} == before


def test_curves_take_the_material_and_say_there_is_no_line(enabled):
    bpy.ops.curve.primitive_bezier_circle_add()
    curve = bpy.context.object
    curve.name = "Hair"
    result = _run("lookdev.toon_apply", objects="Hair")
    assert toon_ops.npr_node(curve.data.materials[0]) and not curve.modifiers
    assert "转成网格" in result.message
    _run("lookdev.toon_remove")
    assert curve.data.materials[0] is None


def test_fur_adds_shells(enabled):
    ear = _ball("Tail")
    _run("lookdev.toon_apply", objects="Tail", part="hair")
    count = len(ear.data.vertices)
    _run("lookdev.toon_fur", objects="Tail", length=0.1)
    mesh = ear.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert len(mesh.vertices) == count * 10  # the line goes round the body only
    assert max(v.co.length for v in mesh.vertices) == pytest.approx(1.1, abs=0.01)


def test_export_and_import_restore_the_look(enabled):
    root = Path(enabled.project_root)
    names = "Head,Eye,Bangs"
    for n in names.split(","):
        _ball(n)
    image = bpy.data.images.new("skin tex", 4, 4)
    tree = bpy.data.objects["Head"].data.materials[0].node_tree
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    tree.links.new(node.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
    _run("lookdev.toon_apply", objects=names)
    _run("lookdev.toon_light", azimuth=-0.8, elevation=0.4, color="#FFE0C0", background="#203040")
    _run("lookdev.toon_through", objects="Eye", alpha=0.3)
    _run("lookdev.toon_fur", objects="Bangs", length=0.05, density=90.0)
    _run("lookdev.toon_post", bloom=0.4)
    core = toon_ops.npr_node(bpy.data.objects["Bangs"].data.materials[0])
    core.inputs["Rim"].default_value = 0.77  # tuned by hand
    first = _run("lookdev.toon_export")
    assert not first.outputs["not_exported"]
    folder = Path(first.outputs["folder"])
    assert folder.is_relative_to(root) and len(list((folder / "textures").iterdir())) == 1

    # A bare scene with the same objects and no materials at all.
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj)
    for n in names.split(","):
        _ball(n).data.materials.clear()
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    second = Path(_run("lookdev.toon_export").outputs["folder"])

    looks = []
    for f in (folder, second):
        surfaces = toon_mtlx.parse((f / "look.mtlx").read_text("utf-8"))
        settings = json.loads((f / "look.json").read_text("utf-8"))
        for entry in settings["objects"].values():
            for slot in entry["slots"]:  # names count up, what they hold must not change
                name = slot.pop("material")
                slot |= {"values": surfaces[name]["values"], "textures": sorted(surfaces[name]["textures"])}
                slot["extra"] = settings["extra"][name]
        del settings["extra"]
        looks.append(settings)
    assert _differences(*looks) == []


def test_import_keeps_slots_that_are_not_toon_in_place(enabled):
    coat = _ball("Coat")
    plain = bpy.data.materials.new("plain")
    _run("lookdev.toon_apply", objects="Coat", outline=0.0)
    toon_mat = coat.data.materials[0]
    coat.data.materials[0] = plain
    coat.data.materials.append(toon_mat)
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    _run("lookdev.toon_remove")
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    assert coat.data.materials[0] == plain and toon_ops.npr_node(coat.data.materials[1])


def test_import_of_a_broken_file_leaves_the_scene_alone(enabled):
    coat = _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat", outline=0.0)
    file = Path(_run("lookdev.toon_export").outputs["folder"]) / "look.json"
    _run("lookdev.toon_remove")
    before = coat.data.materials[0]
    settings = json.loads(file.read_text("utf-8"))
    del settings["objects"]["Coat"]["slots"]
    file.write_text(json.dumps(settings), "utf-8")
    result = REGISTRY.invoke("lookdev.toon_import", {"file": str(file)}, bpy.context, actor="human")
    assert not result.ok and "不完整" in result.message
    assert coat.data.materials[0] == before


def test_apply_after_remove_lights_the_scene_again(enabled):
    _ball("Coat")
    scene = bpy.context.scene
    _run("lookdev.toon_apply", objects="Coat")
    _run("lookdev.toon_light", azimuth=-1.0, elevation=0.2)
    aim = scene.objects[toon_ops.SUN].matrix_world.col[2].copy()
    _run("lookdev.toon_remove")
    assert toon_ops.SUN not in scene.objects
    _run("lookdev.toon_apply", objects="Coat")
    bpy.context.view_layer.update()
    assert (scene.objects[toon_ops.SUN].matrix_world.col[2] - aim).length < 1e-4
    assert scene.world.name == toon_ops.WORLD and scene.view_settings.view_transform == "Standard"


def _paint(mat, name):
    tree = mat.node_tree
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.new(name, 4, 4)
    tree.links.new(node.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
    return node


def test_import_outranks_what_the_material_has_now(enabled):
    painted, plain = _ball("Coat"), _ball("Shirt")
    node = _paint(painted.data.materials[0], "saved")
    _run("lookdev.toon_apply", objects="Coat,Shirt", outline=0.0)
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    _run("lookdev.toon_remove")
    node.image = bpy.data.images.new("other", 4, 4)
    _paint(plain.data.materials[0], "new")
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    base = toon_ops.npr_node(painted.data.materials[0]).inputs["Base Color"]
    assert Path(base.links[0].from_node.image.filepath).parent == folder / "textures"
    assert node.image.name.startswith("other")  # the original material is not touched
    base = toon_ops.npr_node(plain.data.materials[0]).inputs["Base Color"]
    assert not base.is_linked and tuple(base.default_value)[:3] == pytest.approx((0.8, 0.3, 0.1))


def test_import_keeps_procedural_inputs_it_could_not_export(enabled):
    coat = _ball("Coat")
    tree = coat.data.materials[0].node_tree
    noise = tree.nodes.new("ShaderNodeTexNoise")
    tree.links.new(noise.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
    _run("lookdev.toon_apply", objects="Coat", outline=0.0)
    result = _run("lookdev.toon_export")
    assert len(result.outputs["not_exported"]) == 1
    _run("lookdev.toon_remove")
    _run("lookdev.toon_import", file=str(Path(result.outputs["folder"]) / "look.json"))
    base = toon_ops.npr_node(coat.data.materials[0]).inputs["Base Color"]
    assert base.links[0].from_node.type == "TEX_NOISE"


def _other_scene():
    """A second scene, made current, and the way back to the first."""
    first = bpy.context.scene
    second = bpy.data.scenes.new("second")
    return bpy.context.temp_override(scene=second, view_layer=second.view_layers[0]), first, second


def test_scenes_keep_their_own_post_background_and_lines(enabled):
    _camera()
    _ball("Shirt")
    _run("lookdev.toon_apply", objects="Shirt")
    _run("lookdev.toon_post", bloom=0.4)
    _run("lookdev.toon_lines")
    override, first, second = _other_scene()
    kept = (first.compositing_node_group, first.world, toon_lines.find(first))
    color = tuple(first.world.node_tree.nodes["Background"].inputs["Color"].default_value)
    with override:
        _run("lookdev.toon_light", background="#FF0000")
        _run("lookdev.toon_post", bloom=0.1)
        assert second.world != first.world and second.compositing_node_group != kept[0]
        _run("lookdev.toon_remove")
    assert (first.compositing_node_group, first.world, toon_lines.find(first)) == kept
    assert json.loads(kept[0]["mrelay_values"])["bloom"] == pytest.approx(0.4)
    assert tuple(first.world.node_tree.nodes["Background"].inputs["Color"].default_value) == color


def test_remove_turns_a_disabled_compositor_off_again(enabled):
    _ball("Shirt")
    render = bpy.context.scene.render
    render.use_compositing = False
    _run("lookdev.toon_apply", objects="Shirt")
    _run("lookdev.toon_post")
    _run("lookdev.toon_post", bloom=0.5)
    assert render.use_compositing
    _run("lookdev.toon_remove")
    assert not render.use_compositing


def test_remove_finds_the_light_in_a_child_collection(enabled):
    _ball("Shirt")
    _run("lookdev.toon_apply", objects="Shirt")
    scene = bpy.context.scene
    lights = bpy.data.collections.new("lights")
    scene.collection.children.link(lights)
    sun = scene.objects[toon_ops.SUN]
    lights.objects.link(sun)
    scene.collection.objects.unlink(sun)
    _run("lookdev.toon_remove")
    assert toon_ops.SUN not in scene.objects


def test_slots_linked_to_the_object_are_used(enabled, tmp_path):
    coat = _ball("Coat")
    on_mesh, on_object = coat.data.materials[0], bpy.data.materials.new("mine")
    slot = coat.material_slots[0]
    slot.link = "OBJECT"
    slot.material = on_object
    _run("lookdev.toon_apply", objects="Coat")
    assert slot.material[toon_ops.SOURCE] == on_object and coat.data.materials[0] == on_mesh
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    _run("lookdev.toon_remove")
    assert slot.material == on_object
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    assert toon_ops.npr_node(slot.material) and coat.data.materials[0] == on_mesh


def _pair():
    a, b = _ball("Coat"), _ball("Shirt")
    b.data.materials[0] = a.data.materials[0]
    _run("lookdev.toon_apply", objects="Coat,Shirt", part="cloth")
    assert a.data.materials[0] == b.data.materials[0]
    return a, b


def _value(obj, name):
    return toon_ops.npr_node(obj.data.materials[0]).inputs[name].default_value


def test_changing_one_object_leaves_others_with_its_material_alone(enabled):
    a, b = _pair()
    _run("lookdev.toon_apply", objects="Coat", part="metal")
    assert (_value(a, "Metal"), _value(b, "Metal")) == (1.0, 0.0)
    assert a.data.materials[0][toon_ops.SOURCE] == b.data.materials[0][toon_ops.SOURCE]
    _run("lookdev.toon_apply", objects="Coat,Shirt", part="cloth")
    _run("lookdev.toon_fur", objects="Coat", density=10.0)
    _run("lookdev.toon_fur", objects="Shirt", density=100.0)
    assert (_value(a, "Fur Density"), _value(b, "Fur Density")) == (10.0, 100.0)


def test_import_brings_every_object_back_to_its_own_original(enabled):
    a, b = _pair()
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    _run("lookdev.toon_remove")
    own = bpy.data.materials.new("own")
    b.data.materials[0] = own
    first = a.data.materials[0]
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    _run("lookdev.toon_remove")
    assert (a.data.materials[0], b.data.materials[0]) == (first, own)


def test_import_keeps_nodes_added_to_the_toon_material(enabled):
    coat = _ball("Coat")
    source = coat.data.materials[0]
    _run("lookdev.toon_apply", objects="Coat")
    mat = coat.data.materials[0]
    noise = mat.node_tree.nodes.new("ShaderNodeTexNoise")
    mat.node_tree.links.new(noise.outputs["Color"], toon_ops.npr_node(mat).inputs["Base Color"])
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    base = toon_ops.npr_node(coat.data.materials[0]).inputs["Base Color"]
    assert base.links[0].from_node.type == "TEX_NOISE"
    _run("lookdev.toon_remove")
    assert coat.data.materials[0] == source


def test_import_takes_away_what_the_file_does_not_have(enabled):
    _camera()
    coat = _ball("Coat")
    coat.modifiers.new("mine", "SUBSURF")
    _run("lookdev.toon_apply", objects="Coat", outline=0.0)
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    _run("lookdev.toon_fur", objects="Coat")
    _run("lookdev.toon_through", objects="Coat", distance=0.1)
    _run("lookdev.toon_post")
    _run("lookdev.toon_lines")
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    assert [m.name for m in coat.modifiers] == ["mine"]
    assert bpy.context.scene.compositing_node_group is None and toon_lines.find(bpy.context.scene) is None


@pytest.mark.parametrize("missing", ["post", "background", "light/light_color", "objects/Coat/outline/color"])
def test_import_checks_everything_before_it_changes_anything(enabled, missing):
    coat = _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat")
    file = Path(_run("lookdev.toon_export").outputs["folder"]) / "look.json"
    _run("lookdev.toon_remove")
    before = (coat.data.materials[0], bpy.context.scene.world, list(coat.modifiers))
    settings = json.loads(file.read_text("utf-8"))
    *path, last = missing.split("/")
    holder = settings
    for step in path:
        holder = holder[step]
    del holder[last]
    file.write_text(json.dumps(settings), "utf-8")
    result = REGISTRY.invoke("lookdev.toon_import", {"file": str(file)}, bpy.context, actor="human")
    assert not result.ok and "不完整" in result.message
    assert (coat.data.materials[0], bpy.context.scene.world, list(coat.modifiers)) == before
    assert toon_ops.SUN not in bpy.context.scene.objects


@pytest.mark.parametrize("index", [0.5, True, -1, "0", 10**9])
def test_import_refuses_a_bad_slot_number_before_it_changes_anything(enabled, index):
    coat = _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat")
    file = Path(_run("lookdev.toon_export").outputs["folder"]) / "look.json"
    _run("lookdev.toon_remove")
    before = coat.data.materials[0]
    settings = json.loads(file.read_text("utf-8"))
    settings["objects"]["Coat"]["slots"][0]["index"] = index
    file.write_text(json.dumps(settings), "utf-8")
    result = REGISTRY.invoke("lookdev.toon_import", {"file": str(file)}, bpy.context, actor="human")
    assert not result.ok and "槽号" in result.message
    assert list(coat.data.materials) == [before] and toon_ops.SUN not in bpy.context.scene.objects


def test_objects_on_one_mesh_are_changed_one_at_a_time(enabled):
    a = _ball("Coat")
    source = a.data.materials[0]
    b = bpy.data.objects.new("Shirt", a.data)
    bpy.context.scene.collection.objects.link(b)

    def shown(obj, name):
        return toon_ops.npr_node(obj.material_slots[0].material).inputs[name].default_value

    _run("lookdev.toon_apply", objects="Coat", part="metal")
    assert b.material_slots[0].material == source == a.data.materials[0]
    _run("lookdev.toon_apply", objects="Shirt", part="cloth")
    assert (shown(a, "Metal"), shown(b, "Metal")) == (1.0, 0.0)
    _run("lookdev.toon_apply", objects="Coat,Shirt", part="cloth")
    _run("lookdev.toon_fur", objects="Coat", density=10.0)
    _run("lookdev.toon_fur", objects="Shirt", density=100.0)
    assert (shown(a, "Fur Density"), shown(b, "Fur Density")) == (10.0, 100.0)
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    for _ in range(2):
        _run("lookdev.toon_remove")
        for obj in (a, b):
            assert obj.material_slots[0].link == "DATA" and obj.material_slots[0].material == source
            assert toon_ops.UNLINKED not in obj
        _run("lookdev.toon_import", file=str(folder / "look.json"))
        assert (shown(a, "Fur Density"), shown(b, "Fur Density")) == (10.0, 100.0)


def test_outline_skips_eyes_and_export_names_split_meshes(enabled):
    coat, eye = _ball("Coat"), _ball("Eye")
    coat.data.materials.append(bpy.data.materials.new("gold"))
    _run("lookdev.toon_apply", objects="Coat,Eye")
    result = _run("lookdev.toon_outline", objects="Coat,Eye")
    assert result.outputs["objects"] == ["Coat"] and not eye.modifiers
    result = _run("lookdev.toon_export")
    assert result.outputs["split"] == ["Coat"]
    root = ET.parse(Path(result.outputs["folder"]) / "look.mtlx").getroot()
    places = [a.get("geom") for a in root.find("look[@name='toon']")]
    assert len(set(places)) == 3 and "/Eye" in places


def _core(obj):
    return toon_ops.npr_node(obj.material_slots[0].material)


def _textured(obj, file):
    mat = obj.data.materials[0]
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(file)
    mat.node_tree.links.new(
        node.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
    )
    layer = obj.data.uv_layers.active.data
    for loop in obj.data.loops:  # seen from the front: u from left to right
        layer[loop.index].uv = (obj.data.vertices[loop.vertex_index].co.x / 2.02 + 0.5, 0.5)


def test_metal_is_found_by_colour_on_a_shared_picture(enabled, tmp_path):
    coat = _ball("Coat")
    _camera()
    gold, cloth = (0.88, 0.69, 0.38), (0.2, 0.25, 0.7)
    _textured(
        coat,
        _picture(
            tmp_path / "a.png",
            lambda u, v: [np.where(u > 0.5, g, c) for g, c in zip(gold, cloth, strict=True)],
        ),
    )
    _run("lookdev.toon_apply", objects="Coat", outline=0.0)
    _core(coat).inputs["Reflection"].default_value = 0.0
    before = _render(tmp_path / "b.exr", 64)
    _run("lookdev.toon_metal", objects="Coat", color="#E0B060")
    change = np.abs(_render(tmp_path / "c.exr", 64) - before).max(axis=2)
    assert change[20:44, 38:56].mean() > 0.05 and change[20:44, 8:26].max() < 0.01


def test_line_takes_the_colour_of_the_picture_under_it(enabled, tmp_path):
    coat = _ball("Coat")
    _camera()
    _textured(coat, _picture(tmp_path / "a.png", lambda u, v: (1.0 * (u > 0.5), 0 * u, 1.0 * (u <= 0.5))))
    _run("lookdev.toon_apply", objects="Coat", outline=80.0)
    pixels = _render(tmp_path / "b.exr", 96)
    at = np.argwhere(np.abs(pixels[48, :, :3] - pixels[0, 0, :3]).max(axis=1) > 0.05).ravel()
    left, right = pixels[48, at[2]], pixels[48, at[-3]]
    assert left[2] > 3 * left[0] and right[0] > 3 * right[2]
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    _run("lookdev.toon_remove")
    assert toon_nodes.LINE_ATTR not in coat.data.attributes
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    assert toon_nodes.LINE_ATTR in coat.data.attributes
    _run("lookdev.toon_outline", objects="Coat", color="#00FF00")
    assert toon_nodes.LINE_ATTR not in coat.data.attributes


def _neutral(core):
    """Turns off what would hide a small change of colour."""
    for name in ("Reflection", "Sheen", "Rim", "Edge Light", "Contact", "Keep Hue", "Specular", "Deep Shade"):
        core.inputs[name].default_value = 0.0


def test_ramp_tints_the_edge_of_the_light_and_nothing_else(enabled, tmp_path):
    coat = _ball("Coat", color=(0.5, 0.5, 0.5, 1))
    _camera()
    _run("lookdev.toon_light")
    _run("lookdev.toon_apply", objects="Coat", style="cel", outline=0.0)
    _neutral(_core(coat))
    _core(coat).inputs["Softness"].default_value = 0.5
    before = _render(tmp_path / "a.exr", 64)[..., :3]
    # Grey, a red band across the edge, grey again.
    file = _picture(
        tmp_path / "ramp.png",
        lambda u, v: (0 * u + 1.0, 1.0 - (abs(u - 0.5) < 0.12), 1.0 - (abs(u - 0.5) < 0.12)),
    )
    _run("lookdev.toon_ramp", objects="Coat", ramp=file)
    after = _render(tmp_path / "b.exr", 64)[..., :3]
    redder = (after[..., 0] - after[..., 2]) - (before[..., 0] - before[..., 2])
    assert (redder > 0.1).sum() > 40  # the band is there
    ball = np.abs(before - before[0, 0]).max(axis=2) > 0.02
    assert (np.abs(after - before).max(axis=2)[ball] < 0.01).mean() > 0.3  # and is only a band
    _run("lookdev.toon_ramp", objects="Coat", ramp="none")
    assert np.abs(_render(tmp_path / "c.exr", 64)[..., :3] - before).max() < 0.01
    assert not [n for n in coat.data.materials[0].node_tree.nodes if n.type.startswith("CLOSURE")]


def test_shade_table_says_the_shade_of_each_colour(enabled, tmp_path):
    coat = _ball("Coat", color=(0.6, 0.2, 0.2, 1))
    _camera()
    _run("lookdev.toon_apply", objects="Coat", style="cel", outline=0.0)
    _neutral(_core(coat))
    _run("lookdev.toon_light", azimuth=math.pi, elevation=0.0)  # from behind: all in the shade
    size = 16
    image = bpy.data.images.new("table", size * size, size)
    pixels = np.ones((size, size * size, 4), np.float32)
    row, column = np.mgrid[0:size, 0 : size * size]
    red, green, blue = column % size, size - 1 - row, column // size  # green runs down, as games store it
    # Red becomes blue: the channels change places.
    pixels[..., 0], pixels[..., 1], pixels[..., 2] = blue / 15, green / 15, red / 15
    image.pixels.foreach_set(pixels.ravel())
    image.file_format, file = "PNG", str(tmp_path / "table.png")
    image.save(filepath=file)
    bpy.data.images.remove(image)
    _run("lookdev.toon_ramp", objects="Coat", table=file)
    middle = _render(tmp_path / "a.exr", 64)[32, 32, :3]
    assert middle == pytest.approx((0.2, 0.2, 0.6), abs=0.03)


def test_keep_hue_leaves_greys_to_the_tint(enabled):
    from mrelay.lookdev import shader_nodes, toon_shaders

    group = bpy.data.node_groups.new("shade", "ShaderNodeTree")

    def shade(base, keep):
        given = dict(base=base, raw=base, tint=(0.6, 0.6, 0.8), keep=keep, table=(0.5,) * 3, use=0.0)
        return np.array(shader_nodes.draw(toon_nodes._Tree(group), toon_shaders.SHADE, **given)["shade"])

    grey, red = (0.5, 0.5, 0.5), (0.7, 0.1, 0.1)
    assert shade(grey, 1.0) == pytest.approx(shade(grey, 0.0))
    kept, plain = shade(red, 1.0), shade(red, 0.0)
    assert kept[0] / kept[2] > 1.3 * plain[0] / plain[2]


def test_hair_shines_twice_and_lines_darken_it(enabled, tmp_path):
    hair = _ball("Hair", color=(0.3, 0.12, 0.1, 1))
    _camera()
    _run("lookdev.toon_light")
    _run("lookdev.toon_apply", objects="Hair", style="pbr", outline=0.0)
    core = _core(hair)
    _neutral(core)
    for name in ("Ramp Use", "Strand Detail", "Strand Lines", "Strand Shine"):
        core.inputs[name].default_value = 0.0
    core.inputs["Shine Color"].default_value = (0, 1, 0, 1)
    core.inputs["Second Color"].default_value = (0, 0, 8, 1)
    dull = _render(tmp_path / "a.exr", 64)[..., :3]
    core.inputs["Strand Shine"].default_value = 1.0
    shiny = _render(tmp_path / "b.exr", 64)[..., :3] - dull
    first, second = (np.argwhere(shiny[..., k] > 0.5 * shiny[..., k].max()).mean(axis=0)[0] for k in (1, 2))
    assert min(shiny[..., 1].max(), shiny[..., 2].max()) > 0.1
    assert first > second + 1  # rows run upwards: the coloured one lies a little lower
    core.inputs["Strand Shine"].default_value = 0.0
    core.inputs["Strand Lines"].default_value = 1.0
    lined = _render(tmp_path / "c.exr", 64)[..., :3] - dull
    assert lined.min() < -0.03 and lined.max() < 0.01


def _strip_of_hair(name, turned=False):
    """A curved sheet whose picture runs along its length; turned: across it."""
    rows, columns = 24, 6
    points = [
        (0.5 * (c / (columns - 1) - 0.5), -math.sin(r / (rows - 1) * 1.5), 1.0 - 1.5 * r / (rows - 1))
        for r in range(rows)
        for c in range(columns)
    ]
    faces = [
        (r * columns + c, (r + 1) * columns + c, (r + 1) * columns + c + 1, r * columns + c + 1)
        for r in range(rows - 1)
        for c in range(columns - 1)
    ]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    layer = mesh.uv_layers.new().data
    for loop in mesh.loops:
        r, c = divmod(loop.vertex_index, columns)
        uv = (c / (columns - 1), 1 - r / (rows - 1))
        layer[loop.index].uv = uv[::-1] if turned else uv
    mesh.materials.append(bpy.data.materials.new(name))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def test_hair_follows_the_picture_only_where_locks_are_unwrapped_lengthwise(enabled):
    _strip_of_hair("Hair")
    _strip_of_hair("Hair2", turned=True)
    _run("lookdev.toon_apply", objects="Hair,Hair2", part="hair", style="pbr", outline=0.0)
    along, across = (_core(bpy.data.objects[n]).inputs["Strand UV"].default_value for n in ("Hair", "Hair2"))
    assert along == 1.0 and across == 0.0


def test_light_level_follows_how_bright_the_picture_is_painted(enabled, tmp_path):
    level = {}
    for name, value in (("Dark", 0.3), ("Pale", 0.95)):
        ball = _ball(name)
        _textured(ball, _picture(tmp_path / f"{name}.png", lambda u, v, k=value: (0 * u + k,) * 3))
    glove = _ball("Glove", color=(0.02, 0.02, 0.02, 1))
    shared = _ball("Coat")
    shared.data.materials[0] = glove.data.materials[0]
    _run("lookdev.toon_apply", objects="Dark,Pale,Glove,Coat", part="cloth", style="pbr", outline=0.0)
    for name in ("Dark", "Pale", "Glove"):
        level[name] = _core(bpy.data.objects[name]).inputs["Lit Gain"].default_value
    assert level["Dark"] == level["Glove"] == pytest.approx(toon.preset("cloth", "pbr")["Lit Gain"])
    assert level["Pale"] == pytest.approx(1.1)


def _write_pack(folder, *materials, **more):
    data = {"format": "mrelay-toon-pack", "version": 1, "materials": list(materials)} | more
    (folder / "pack.json").write_text(json.dumps(data), encoding="utf-8")
    return str(folder)


def test_pack_feeds_each_channel_to_its_input(enabled, tmp_path):
    coat, hair = _ball("Coat"), _ball("Hair")
    _camera()
    _picture(tmp_path / "masks.png", lambda u, v: (0 * u + 1.0, 0 * u + 0.5, 0 * u))
    _picture(tmp_path / "red.png", lambda u, v: (0 * u + 0.6, 0 * u, 0 * u))
    _run("lookdev.toon_apply", objects="Coat,Hair", style="pbr", outline=0.0)
    maps = {
        "base": "red.png",
        "normal": "masks.png:gg",
        "occlusion": "masks.png:b",
        "metal": "masks.png:-r",
        "shine_mask": "masks.png:g",
        "ramp": "red.png",
    }
    values = {"Lit Gain": 1.5, "Shine Color": "#FF0000"}
    folder = _write_pack(tmp_path, {"match": "coat*", "part": "cloth", "maps": maps, "values": values})
    result = _run("lookdev.toon_pack", folder=folder)
    assert result.outputs["materials"] == 1 and len(result.outputs["left"]) == 1
    core = _core(coat)
    for name in ("Base Color", "Normal", "Occlusion", "Metal", "Shine Mask", "Ramp"):
        assert core.inputs[name].is_linked, name
    assert core.inputs["Lit Gain"].default_value == pytest.approx(1.5)
    assert core.inputs["Shine Color"].default_value[1] == pytest.approx(0.0, abs=1e-6)
    assert not _core(hair).inputs["Occlusion"].is_linked
    hair.hide_render = True
    # No light gets where the mask is black, though the lamp stands in front.
    _run("lookdev.toon_light", azimuth=0.0, elevation=0.0)
    _neutral(core)
    core.inputs["Sky Light"].default_value, core.inputs["Shade Gain"].default_value = 0.0, 1.0
    shut = _render(tmp_path / "a.exr", 64)[32, 32, 0]
    core.id_data.links.remove(core.inputs["Occlusion"].links[0])
    assert _render(tmp_path / "b.exr", 64)[32, 32, 0] > 1.5 * shut
    lost = _run("lookdev.toon_export").outputs["not_exported"]
    assert any("Shine Mask" in x for x in lost)


@pytest.mark.parametrize(
    ("entry", "says"),
    [
        ({"part": "cloth", "maps": {"base": "none.png"}}, "none.png"),
        ({"part": "cloth", "maps": {"occlusion": "a.png"}}, "通道"),
        ({"part": "cloth", "maps": {"normal": "a.png:r"}}, "两个通道"),
        ({"part": "cloth", "maps": {"glitter": "a.png"}}, "glitter"),
        ({"part": "cloth", "maps": {"table": "a.png"}}, "配色表"),
        ({"part": "cloth", "maps": {"base": "../a.png"}}, ""),
        ({"part": "cloth", "values": {"Nope": 1}}, "Nope"),
        ({"part": "wing"}, "部位"),
        ({"part": "hair"}, "对得上"),
    ],
)
def test_a_bad_pack_changes_nothing(enabled, tmp_path, entry, says):
    coat = _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat", style="pbr", outline=0.0)
    (tmp_path / "pack").mkdir()
    for at in (tmp_path, tmp_path / "pack"):
        _picture(at / "a.png", lambda u, v: (u, v, u))
    folder = _write_pack(tmp_path / "pack", {"part": "cloth", "values": {"Lit Gain": 3.0}} | entry)
    if entry != {"part": "hair"}:
        _write_pack(tmp_path / "pack", {"part": "cloth", "values": {"Lit Gain": 3.0}}, entry)
    before = _core(coat).inputs["Lit Gain"].default_value
    result = REGISTRY.invoke("lookdev.toon_pack", {"folder": folder}, bpy.context, actor="human")
    assert not result.ok and says in result.message
    assert _core(coat).inputs["Lit Gain"].default_value == before


def test_table_squares_do_not_run_into_each_other(enabled, tmp_path):
    """Where blue steps to the next square the place read jumps; a shrunk picture would mix in neighbours."""
    coat = _ball("Coat")
    _camera()
    _textured(coat, _picture(tmp_path / "a.png", lambda u, v: (0 * u + 0.2, 0 * u + 0.2, u), 256))
    _run("lookdev.toon_apply", objects="Coat", style="cel", outline=0.0)
    size = 16
    row, column = np.mgrid[0:size, 0 : size * size]
    pixels = np.ones((size, size * size, 4), np.float32)
    pixels[..., 0], pixels[..., 1], pixels[..., 2] = column % size / 15, row / 15, column // size / 15
    image = bpy.data.images.new("same", size * size, size)
    image.pixels.foreach_set(pixels.ravel())
    image.file_format, file = "PNG", str(tmp_path / "same.png")
    image.save(filepath=file)
    _run("lookdev.toon_ramp", objects="Coat", table=file)
    tree = coat.data.materials[0].node_tree
    core = _core(coat)
    glow = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(core.inputs["Shade Table"].links[0].from_socket, glow.inputs[0])
    out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
    tree.links.new(glow.outputs[0], out.inputs["Surface"])
    red = _render(tmp_path / "b.exr", 96)[48, 12:84, 0]
    assert red == pytest.approx(0.0331, abs=0.01)  # 0.2 as painted, in linear light


def test_each_brow_and_eye_layer_keeps_what_is_its_own(enabled):
    brows = [_ball("Brow1"), _ball("Brow2")]
    brows[1].data.materials[0] = brows[0].data.materials[0]
    eye = _ball("Eye")
    eye.data.materials.append(eye.data.materials[0])
    eye.data.polygons.foreach_set("material_index", [p.center.z > 0 for p in eye.data.polygons])
    _run("lookdev.toon_apply", objects="Brow1,Brow2", part="brow", outline=0.0)
    _run("lookdev.toon_apply", objects="Eye", part="eye", outline=0.0)
    assert brows[0].material_slots[0].material != brows[1].material_slots[0].material
    low, high = (
        toon_ops.npr_node(s.material).inputs["Head Center"].default_value[2] for s in eye.material_slots
    )
    assert high > low + 0.5


def test_objects_on_one_mesh_keep_their_line_colours(enabled, tmp_path):
    red = _ball("Red")
    _textured(red, _picture(tmp_path / "r.png", lambda u, v: (0 * u + 1.0, 0 * u, 0 * u)))
    blue = red.copy()
    blue.name = "Blue"
    bpy.context.scene.collection.objects.link(blue)
    blue.material_slots[0].link = "OBJECT"
    blue.material_slots[0].material = red.data.materials[0].copy()
    image = bpy.data.images.load(_picture(tmp_path / "b.png", lambda u, v: (0 * u, 0 * u, 0 * u + 1.0)))
    next(n for n in blue.material_slots[0].material.node_tree.nodes if n.type == "TEX_IMAGE").image = image
    _run("lookdev.toon_apply", objects="Red,Blue", part="cloth", outline=5.0)

    def line(obj):
        ink = toon_ops._modifier_values(obj, toon_ops.OUTLINE)["Material"]
        name = ink.node_tree.nodes["painted"].attribute_name
        return obj.data.attributes[name].data[0].color[:3]

    assert red.data == blue.data and line(red)[0] > line(red)[2] and line(blue)[2] > line(blue)[0]
    _run("lookdev.toon_remove")
    assert not [a for a in red.data.attributes if a.name.startswith(toon_nodes.LINE_ATTR)]
    assert not [m for m in bpy.data.materials if m.name.startswith(toon_ops.OUTLINE)]


def _table(file, size=4):
    image = bpy.data.images.new("t", size * size, size)
    image.file_format = "PNG"
    image.save(filepath=str(file))
    return str(file)


def test_ramps_and_tables_are_swapped_without_side_effects(enabled, tmp_path):
    coat = _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat", part="cloth", style="pbr", outline=0.0)
    core, tree = _core(coat), coat.data.materials[0].node_tree
    _run("lookdev.toon_ramp", objects="Coat", ramp=_picture(tmp_path / "a.png", lambda u, v: (u, u, u)))
    read = core.inputs["Ramp"].links[0].from_node.inputs["Color"].links[0].from_node
    tree.links.new(read.outputs["Color"], core.inputs["Base Color"])
    _run("lookdev.toon_ramp", objects="Coat", ramp="none")
    assert not core.inputs["Ramp"].is_linked and core.inputs["Base Color"].links[0].from_node == read
    toon_nodes.feed_ramp(tree, core.inputs["Ramp"], [(0.5, (1.0, 0.0, 0.0))])
    assert len(toon_nodes.ramp_source(core.inputs["Ramp"])) == 1

    image = bpy.data.images.load(_table(tmp_path / "t.png"))
    one = toon_nodes.table_group(image, np.eye(3), 4, True)
    assert toon_nodes.table_group(image, np.eye(3), 4, True) == one
    assert toon_nodes.table_group(image, np.eye(3) * 0.5, 4, True) != one
    assert toon_nodes.table_group(image, np.eye(3), 4, False) != one


def test_masks_read_from_alpha_or_colour_are_exported_as_they_look(enabled, tmp_path):
    coat = _ball("Coat")
    file = _picture(tmp_path / "a.png", lambda u, v: (0 * u + 0.8, 0 * u + 0.2, 0 * u))
    _textured(coat, file)
    _run("lookdev.toon_apply", objects="Coat", part="cloth", style="pbr", outline=0.0)
    core, tree = _core(coat), coat.data.materials[0].node_tree
    picture = core.inputs["Base Color"].links[0].from_node
    tree.links.new(picture.outputs["Alpha"], core.inputs["Roughness"])
    tree.links.new(picture.outputs["Color"], core.inputs["Metal"])
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    core = _core(coat)
    base, rough, metal = (
        core.inputs[n].links[0].from_node.image for n in ("Base Color", "Roughness", "Metal")
    )
    assert base.colorspace_settings.name == "sRGB" and base != rough
    assert rough.pixels[0] == pytest.approx(1.0) and rough.colorspace_settings.name == "Non-Color"
    assert metal.pixels[0] == pytest.approx(0.2126 * 0.604 + 0.7152 * 0.0331, abs=0.01)


def test_import_checks_the_table_and_line_targets_first(enabled, tmp_path):
    coat, other = _ball("Coat"), _ball("Other")
    _camera()
    _run("lookdev.toon_apply", objects="Coat,Other", part="cloth", outline=0.0)
    _run("lookdev.toon_ramp", objects="Coat", table=_table(tmp_path / "t.png"))
    _run("lookdev.toon_lines", objects="Other")
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    look = json.loads((folder / "look.json").read_text(encoding="utf-8"))
    _run("lookdev.toon_remove")
    bpy.data.objects.remove(other)
    result = _run("lookdev.toon_import", file=str(folder / "look.json"))
    assert "勾线没有还原" in result.message and toon_lines.find(bpy.context.scene) is None

    table = next(r["Shade Table"] for r in look["ramps"].values() if "Shade Table" in r)
    _picture(folder / table, lambda u, v: (u, u, u))
    for image in list(bpy.data.images):
        bpy.data.images.remove(image)
    before = coat.data.materials[0]
    result = REGISTRY.invoke(
        "lookdev.toon_import", {"file": str(folder / "look.json")}, bpy.context, actor="human"
    )
    assert not result.ok and "阴影配色表" in result.message and coat.data.materials[0] == before


@pytest.mark.parametrize("together", (False, True))
def test_lines_shared_by_two_scenes_leave_one_at_a_time(enabled, together):
    _ball("Coat")
    _camera()
    _run("lookdev.toon_apply", objects="Coat", part="cloth", outline=0.0)
    _run("lookdev.toon_lines")
    here = bpy.context.scene
    line = toon_lines.find(here)
    there = bpy.data.scenes.new("there")
    if together:  # both scenes show one collection that holds the lines
        both = bpy.data.collections.new("both")
        here.collection.objects.unlink(line)
        both.objects.link(line)
        for scene in (here, there):
            scene.collection.children.link(both)
    else:
        there.collection.objects.link(line)
    toon_lines.remove(there)
    assert toon_lines.find(there) is None and toon_lines.find(here) == line
    toon_lines.remove(here)
    assert toon_lines.find(here) is None


def test_ramps_and_table_come_back_and_bad_ones_are_refused(enabled, tmp_path):
    hair, skin = _ball("Hair"), _ball("Skin")
    _run("lookdev.toon_apply", objects="Hair,Skin", style="pbr", outline=0.0)
    file = _picture(tmp_path / "ramp.png", lambda u, v: (u, v, 0 * u))
    image = bpy.data.images.new("strip", 256, 16)
    image.file_format, table = "PNG", str(tmp_path / "strip.png")
    image.save(filepath=table)
    _run("lookdev.toon_ramp", objects="Hair", shine=file, table=table, strength=0.6, keep_hue=0.3)
    stops = toon_nodes.ramp_source(_core(skin).inputs["Ramp"])
    assert len(stops) == len(toon.RAMPS["skin"])
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    _run("lookdev.toon_remove")
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    core = _core(hair)
    assert toon_nodes.ramp_source(core.inputs["Shine Ramp"]).size[:] == (64, 64)
    assert toon_ops._table_image(core).size[:] == (256, 16)
    assert core.inputs["Shine Ramp Use"].default_value == pytest.approx(0.6)
    assert core.inputs["Keep Hue"].default_value == pytest.approx(0.3)
    for (a, x), (b, y) in zip(stops, toon_nodes.ramp_source(_core(skin).inputs["Ramp"]), strict=True):
        assert a == pytest.approx(b) and x == pytest.approx(y, abs=1e-4)
    for params in ({"table": file}, {"ramp": str(tmp_path / "none.png")}, {}):
        result = REGISTRY.invoke(
            "lookdev.toon_ramp", {"objects": "Hair", **params}, bpy.context, actor="human"
        )
        assert not result.ok


def test_outline_stays_closed_where_the_mesh_is_split(enabled):
    bpy.ops.mesh.primitive_cube_add()
    box = bpy.context.object
    box.name = "Coat"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.edge_split()
    bpy.ops.object.mode_set(mode="OBJECT")
    assert len(box.data.vertices) == 24
    _run("lookdev.toon_apply", objects="Coat", outline=20.0)
    mesh = box.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    hull = {tuple(round(x, 4) for x in v.co) for v in mesh.vertices if max(map(abs, v.co)) > 1.001}
    assert len(hull) == 8


def test_shade_follows_the_world(enabled):
    coat, skin = _ball("Coat"), _ball("Skin")
    _run("lookdev.toon_apply", objects="Coat,Skin", outline=0.0)
    world = bpy.context.scene.world
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.1, 0.4, 0.2, 1)
    count = len(bpy.data.scenes), len(bpy.data.objects), len(bpy.data.materials)
    _run("lookdev.toon_ambient", amount=1.0)
    assert tuple(_core(coat).inputs["World Color"].default_value)[:3] == pytest.approx(
        (0.25, 1, 0.5), abs=0.02
    )
    assert _core(coat).inputs["World Tint"].default_value > _core(skin).inputs["World Tint"].default_value > 0
    assert count == (len(bpy.data.scenes), len(bpy.data.objects), len(bpy.data.materials))


def test_clear_layer_does_not_hide_the_iris(enabled, tmp_path):
    iris, cornea = _ball("Iris", color=(0.1, 0.2, 0.8, 1)), _ball("Cornea", color=(0.4, 0.4, 0.4, 1))
    cornea.scale = (1.02, 1.02, 1.02)
    for obj in (iris, cornea):
        obj.data.materials[0].name = obj.name
    _camera()
    _run("lookdev.toon_apply", objects="Iris,Cornea", part="eye", outline=0.0)
    cornea.hide_render = True
    alone = _render(tmp_path / "a.exr", 64)[32, 32]
    cornea.hide_render = False
    both = _render(tmp_path / "b.exr", 64)[32, 32]
    assert _core(cornea).inputs["Clear"].default_value == 1.0
    assert both[2] >= alone[2] - 0.01 and both[2] > 1.5 * both[0]


def _rigged(obj):
    arm = bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig"))
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    bone = arm.data.edit_bones.new("Head")
    bone.head, bone.tail = (0, 0, -1), (0, 0.3, 1)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.vertex_groups.new(name="Head").add(range(len(obj.data.vertices)), 1.0, "REPLACE")
    mod = obj.modifiers.new("Rig", "ARMATURE")
    mod.object = arm
    obj.parent = arm
    return arm


def test_face_shading_and_patterns_turn_with_the_head_bone(enabled, tmp_path):
    face = _ball("Face")
    arm = _rigged(face)
    _camera()
    _run("lookdev.toon_apply", objects="Face", part="face", outline=0.0)
    core = _core(face)
    core.inputs["Hatch"].default_value, core.inputs["Hatch Scale"].default_value = 1.0, 6.0
    core.inputs["Reflection"].default_value = 0.0
    assert core.inputs["Head Follow"].default_value == 1.0
    still = _render(tmp_path / "a.exr", 64)
    # Turning the character and turning its head bone by as much must look the same.
    bone = arm.pose.bones["Head"]
    turn = math.radians(50)
    arm.rotation_euler.z = turn
    whole = _render(tmp_path / "b.exr", 64)
    arm.rotation_euler.z = 0.0
    bpy.context.view_layer.update()
    pivot = bone.matrix.copy()
    spin = Matrix.Translation(pivot.translation) @ Matrix.Rotation(turn, 4, "Z")
    bone.matrix = spin @ Matrix.Translation(-pivot.translation) @ pivot
    bpy.context.view_layer.update()
    head = _render(tmp_path / "c.exr", 64)
    assert np.quantile(np.abs(head - whole), 0.99) < 0.02
    assert np.abs(head - still).max() > 0.05
    _run("lookdev.toon_remove")
    assert not [o for o in bpy.data.objects if toon_ops.HEAD in o]
    assert not face.add_rest_position_attribute


def test_blender_only_effects_come_back(enabled):
    hair = _ball("Hair")
    _run("lookdev.toon_apply", objects="Hair", style="pbr")
    _core(hair).inputs["Iridescence"].default_value = 0.4
    _core(hair).inputs["Metal Color"].default_value = (0.1, 0.2, 0.3, 1)
    result = _run("lookdev.toon_export")
    assert "Iridescence" in result.message
    _run("lookdev.toon_remove")
    _run("lookdev.toon_import", file=str(Path(result.outputs["folder"]) / "look.json"))
    core = _core(hair)
    assert core.inputs["Iridescence"].default_value == pytest.approx(0.4)
    assert core.inputs["Strand Detail"].default_value == pytest.approx(
        toon.preset("hair", "pbr")["Strand Detail"]
    )
    assert tuple(core.inputs["Metal Color"].default_value)[:3] == pytest.approx((0.1, 0.2, 0.3))


def _picture(path, function, size=64):
    """A picture whose pixel at (u, v) is function(u, v)."""
    at = (np.arange(size) + 0.5) / size
    u, v = np.meshgrid(at, at)
    pixels = np.ones((size, size, 4), np.float32)
    pixels[..., :3] = np.stack(function(u, v), axis=-1)
    image = bpy.data.images.new("picture", size, size)
    image.pixels.foreach_set(pixels.ravel())
    image.file_format = "PNG"
    image.save(filepath=str(path))
    bpy.data.images.remove(image)
    return str(path)


def _lit_share(obj, folder, azimuth):
    """How bright the left and the right half of the picture are under the key light."""
    _run("lookdev.toon_light", azimuth=azimuth, elevation=0.0)
    pixels = _render(folder / f"{azimuth}.exr", 64)
    return pixels[24:40, 12:28, 0].mean(), pixels[24:40, 36:52, 0].mean()


def test_face_map_shades_by_the_picture_and_mirrors_with_the_light(enabled, tmp_path):
    face = _ball("Face")
    _camera()
    _run("lookdev.toon_apply", objects="Face", part="face", outline=0.0)
    core = toon_ops.npr_node(face.data.materials[0])
    core.inputs["Rim"].default_value = core.inputs["Edge Glow"].default_value = 0.0
    layer = face.data.uv_layers.active.data
    for loop in face.data.loops:  # seen from the front: u from left to right
        layer[loop.index].uv = (face.data.vertices[loop.vertex_index].co.x / 2 + 0.5, 0.5)
    file = _picture(tmp_path / "sdf.png", lambda u, v: [np.where(u > 0.5, 0.9, 0.1)] * 3)
    _run("lookdev.toon_maps", objects="Face", face_map=file)
    left, right = _lit_share(face, tmp_path, 1.5708)
    assert right > left * 1.08
    left, right = _lit_share(face, tmp_path, -1.5708)
    assert left > right * 1.08
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    before = _render(tmp_path / "before.exr", 64)
    _run("lookdev.toon_maps", objects="Face", face_map="none")
    assert not core.inputs["Face Map"].is_linked and core.inputs["Face Map Use"].default_value == 0
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    assert np.abs(_render(tmp_path / "after.exr", 64) - before).max() < 0.01


def test_a_face_map_drawn_for_the_other_side_is_told_apart(enabled, tmp_path):
    """Two pictures that mirror each other say the same: each was drawn for a light on its bright side."""
    face = _ball("Face")
    _camera()
    _run("lookdev.toon_apply", objects="Face", part="face", outline=0.0)
    layer = face.data.uv_layers.active.data
    for loop in face.data.loops:
        layer[loop.index].uv = (face.data.vertices[loop.vertex_index].co.x / 2 + 0.5, 0.5)
    seen = {}
    for name, bright in (("left", lambda u: u > 0.5), ("right", lambda u: u < 0.5)):
        file = _picture(tmp_path / f"{name}.png", lambda u, v, b=bright: [np.where(b(u), 0.9, 0.1)] * 3)
        _run("lookdev.toon_maps", objects="Face", face_map=file)
        assert _core(face).inputs["Face Map Mirrored"].default_value == (name == "right")
        seen[name] = _render(tmp_path / f"{name}.exr", 64)
    assert np.abs(seen["left"] - seen["right"]).max() < 0.02


def test_the_side_of_a_face_map_belongs_to_its_layout(enabled, tmp_path):
    """One picture on two faces laid out the other way round: each keeps its own side."""
    file = _picture(tmp_path / "map.png", lambda u, v: [np.where(u > 0.5, 0.9, 0.1)] * 3)
    faces = [_ball(name) for name in ("FaceA", "FaceB")]
    for face, way in zip(faces, (1, -1), strict=True):
        layer = face.data.uv_layers.active.data
        for loop in face.data.loops:
            layer[loop.index].uv = (way * face.data.vertices[loop.vertex_index].co.x / 2 + 0.5, 0.5)
    _run("lookdev.toon_apply", objects="FaceA,FaceB", part="face", outline=0.0)
    _run("lookdev.toon_maps", objects="FaceA,FaceB", face_map=file)
    assert [_core(f).inputs["Face Map Mirrored"].default_value for f in faces] == [0.0, 1.0]
    # Set by hand it stays, whatever else is put on.
    side = _core(faces[0]).inputs["Face Map Mirrored"]
    side.default_value = 1.0
    _run("lookdev.toon_maps", objects="FaceA", matcap=file)
    coat = _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat", part="cloth", outline=0.0)
    folder = _write_pack(tmp_path, {"match": "coat*", "part": "cloth", "maps": {"base": "map.png"}})
    _run("lookdev.toon_pack", folder=folder)
    assert _core(coat).inputs["Base Color"].is_linked and side.default_value == 1.0


def test_face_maps_that_cannot_be_judged_are_left_alone(enabled, tmp_path):
    file = _picture(tmp_path / "map.png", lambda u, v: [u] * 3)
    face = _ball("Face")
    _run("lookdev.toon_apply", objects="Face", part="face", outline=0.0)
    core = _core(face)
    mix = core.id_data.nodes.new("ShaderNodeMix")
    core.id_data.links.new(mix.outputs[0], core.inputs["Face Map"])
    assert toon_ops._face_picture(core) is None
    _run("lookdev.toon_maps", objects="Face", matcap=file)
    assert core.inputs["Face Map"].links[0].from_node == mix
    core.id_data.nodes.remove(mix)
    face.data.uv_layers.remove(face.data.uv_layers[0])
    folder = _write_pack(tmp_path, {"match": "face*", "part": "face", "maps": {"face_map": "map.png"}})
    _run("lookdev.toon_pack", folder=folder)
    assert core.inputs["Face Map"].is_linked


def test_light_from_above_and_metal_under_a_blue_sky(enabled, tmp_path):
    ball = _ball("Coat", color=(0.3, 0.3, 0.3, 1))
    _camera()
    _run("lookdev.toon_apply", objects="Coat", part="cloth", style="pbr", outline=0.0)
    bpy.data.objects[toon_ops.SUN].matrix_world = Matrix.Rotation(1.5708, 4, "X")  # level, from the front
    inputs = _core(ball).inputs
    inputs["Contact"].default_value = inputs["Reflection"].default_value = 0.0

    def look(name):
        image = _render(tmp_path / f"{name}.exr")[..., :3]
        return image[66:72, 45:51].mean((0, 1)), image[24:30, 45:51].mean((0, 1))  # rows from below

    above, below = look("sky")
    assert above.mean() > below.mean() * 1.3
    inputs["Sky Light"].default_value = 0.0
    above, below = look("even")
    assert above.mean() < below.mean() * 1.15
    inputs["Metal"].default_value, inputs["Metal Real"].default_value = 1.0, 0.0
    inputs["World Color"].default_value = (0.3, 0.5, 1.0, 1.0)
    above, _ = look("steel")
    assert above[2] > above[0] * 1.5


def test_cloth_against_the_light_keeps_its_colour_towards_the_camera(enabled, tmp_path):
    ball = _ball("Coat", color=(0.08, 0.4, 0.4, 1))
    _camera()
    _run("lookdev.toon_apply", objects="Coat", part="cloth", style="pbr", outline=0.0)
    _run("lookdev.toon_light", azimuth=math.pi, elevation=0.0)  # from behind: all shade
    core = _core(ball)
    for name in ("Contact", "Reflection", "Rim", "Keep Hue", "Sky Shade"):
        core.inputs[name].default_value = 0.0
    core.inputs["Shade Tint"].default_value = (0.3, 0.1, 0.5, 1.0)  # a shade of quite another hue

    def look(form):
        core.inputs["Shade Form"].default_value = form
        image = _render(tmp_path / "form.exr")[..., :3]
        spots = image[58:64, 45:51], image[14:20, 45:51]  # towards the camera and up; turned down and away
        return [s[..., 1].mean() / s[..., 2].mean() for s in spots]

    front, under = look(0.0)
    assert front == pytest.approx(under, rel=0.05) and front < 0.3
    front, under = look(1.0)
    assert front > 0.7 and under < 0.35


def test_the_hue_of_the_band_stays_out_of_cast_shadow(enabled, tmp_path):
    ball = _ball("Coat", color=(0.5, 0.5, 0.5, 1))
    bpy.ops.mesh.primitive_cube_add(size=0.8, location=(0, -4.0, 0))
    plate = bpy.context.object
    plate.scale.y = 0.05
    _camera()
    bpy.context.scene.camera.location.y = -3.0  # between the plate and the ball
    _run("lookdev.toon_apply", objects="Coat", part="cloth", style="pbr", outline=0.0)
    _run("lookdev.toon_light", azimuth=0.0, elevation=0.0)
    band = _picture(tmp_path / "band.png", lambda u, v: (u * 0 + 0.2, u * 0 + 0.2, u * 0 + 1.0))
    _run("lookdev.toon_ramp", objects="Coat", ramp=band)
    core = _core(ball)
    for name in ("Contact", "Reflection", "Rim", "Shade Form"):
        core.inputs[name].default_value = 0.0
    core.inputs["Ramp Use"].default_value = 1.0
    core.inputs["Shade Tint"].default_value = core.inputs["Shade Light"].default_value = (1, 1, 1, 1)

    def blue():
        spot = _render(tmp_path / "cast.exr")[46:50, 46:50, :3].mean((0, 1))
        return spot[2] / spot[0]

    assert blue() == pytest.approx(1.0, abs=0.1)
    plate.hide_render = True
    assert blue() > 1.5


def test_thin_sheets_on_the_face_hide_their_backs(enabled):
    for name, turn in (("Brow", 1.5708), ("BrowInsideOut", -1.5708)):
        bpy.ops.mesh.primitive_plane_add(size=0.3, rotation=(turn, 0, 0))
        bpy.context.object.name = name
        bpy.context.view_layer.update()
        _run("lookdev.toon_apply", objects=name, part="brow")
        mat = bpy.data.objects[name].material_slots[0].material
        assert mat.use_backface_culling == (name == "Brow")
    _run("lookdev.toon_apply", objects="Brow", part="cloth")
    assert not bpy.data.objects["Brow"].material_slots[0].material.use_backface_culling


def test_matcap_is_looked_up_by_the_normal_the_eye_sees(enabled, tmp_path):
    ring = _ball("Ring")
    _camera()
    _run("lookdev.toon_apply", objects="Ring", part="metal", outline=0.0)
    core = toon_ops.npr_node(ring.data.materials[0])
    for name in ("Rim", "Contact", "Edge Light", "Specular"):
        core.inputs[name].default_value = 0.0
    core.inputs["Base Color"].default_value = (1, 1, 1, 1)
    core.inputs["Shade Tint"].default_value = (1, 1, 1, 1)
    file = _picture(tmp_path / "cap.png", lambda u, v: (u, v, 0 * u))
    _run("lookdev.toon_maps", objects="Ring", matcap=file)
    pixels = _render(tmp_path / "cap.exr", 64)
    assert pixels[32, 50, 0] > 2 * pixels[32, 14, 0] and pixels[50, 32, 1] > 2 * pixels[14, 32, 1]
    root = ET.parse(Path(_run("lookdev.toon_export").outputs["folder"]) / "look.mtlx").getroot()
    image = next(n for n in root.findall("image") if n.get("name").endswith("matcap_image"))
    assert image.find("input[@name='texcoord']") is not None


def test_maps_check_the_file_and_the_face(enabled, tmp_path):
    _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat", part="cloth")
    file = _picture(tmp_path / "sdf.png", lambda u, v: (u, u, u), 8)
    for given in ({}, {"matcap": str(tmp_path / "no.png")}, {"face_map": file}):
        assert not REGISTRY.invoke(
            "lookdev.toon_maps", {"objects": "Coat", **given}, bpy.context, actor="human"
        ).ok


def test_aces_view_working_space_and_file(enabled, tmp_path):
    coat = _ball("Coat")
    _camera()
    scene = bpy.context.scene
    _run("lookdev.toon_apply", objects="Coat", outline=0.0)
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    plain = toon_ops.npr_node(coat.data.materials[0]).inputs["Base Color"].default_value[:]
    try:
        _run("lookdev.toon_color", view="aces2", working="acescg", output="aces")
        color = toon_ops.npr_node(coat.data.materials[0]).inputs["Base Color"].default_value[:]
        assert np.abs(np.array(color[:3]) - np.array(toon_code.AP1) @ plain[:3]).max() < 1e-3
        settings = scene.render.image_settings
        assert settings.file_format == "OPEN_EXR"
        assert settings.linear_colorspace_settings.name == "ACES2065-1"
        _run("lookdev.toon_light", color="#FF0000")
        assert scene.view_settings.view_transform == "ACES 2.0"
        assert tuple(scene.objects[toon_ops.SUN].data.color) == pytest.approx(
            (0.6131, 0.0702, 0.0206), abs=1e-3
        )
        text = (Path(_run("lookdev.toon_export").outputs["folder"]) / "look.mtlx").read_text("utf-8")
        assert toon_mtlx.space(text) == "acescg"
        _run("lookdev.toon_import", file=str(folder / "look.json"))  # written in Rec.709
        again = toon_ops.npr_node(coat.data.materials[0]).inputs["Base Color"].default_value[:]
        assert again == pytest.approx(color, abs=1e-3)
        _run("lookdev.toon_remove")
        assert scene.view_settings.view_transform != "ACES 2.0"
    finally:
        _run("lookdev.toon_color", view="keep", working="rec709")


@pytest.mark.parametrize("view", ["aces1", "aces2"])
def test_view_table_gives_what_blender_shows(enabled, tmp_path, view):
    _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat")
    _run("lookdev.toon_color", view=view)
    folder = Path(_run("lookdev.toon_export").outputs["folder"])
    rows = (folder / "view.cube").read_text("utf-8").splitlines()[4:]
    n = toon_code.SIZE
    table = np.array([[float(x) for x in row.split()] for row in rows]).reshape(n, n, n, 3)
    colors = np.random.default_rng(1).uniform(0, 1.2, (64, 3)).astype(np.float32)
    image = bpy.data.images.new("colors", 64, 1, float_buffer=True)
    image.colorspace_settings.name = "Linear Rec.709"
    image.pixels.foreach_set(np.c_[colors, np.ones(64, np.float32)].ravel())
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "PNG"
    image.save_render(str(tmp_path / "shown.png"), scene=scene)
    shown = bpy.data.images.load(str(tmp_path / "shown.png"))
    shown.colorspace_settings.name = "Non-Color"
    want = np.array(shown.pixels[:]).reshape(64, -1)[:, :3]
    ap1 = colors @ np.array(toon_code.AP1).T
    at = np.where(ap1 > 0.0078125, (np.log2(ap1) + 9.72) / 17.52, ap1 * 10.5402377 + 0.0729055) * (n - 1)
    low = np.floor(at).astype(int)
    got = np.zeros((64, 3))
    for corner in np.ndindex(2, 2, 2):
        weight = np.prod(np.where(corner, at - low, 1 - (at - low)), axis=1, keepdims=True)
        r, g, b = (low + corner).T
        got += weight * table[b, g, r]
    assert np.abs(got - want).max() < 0.04 and np.abs(got - want).mean() < 0.008


@pytest.mark.skipif(sys.platform != "win32", reason="needs Direct3D's compiler")
def test_unreal_source_compiles():
    import ctypes

    source = toon_code.source("hlsl", "lin_rec709", toon_mtlx.SAME, toon_mtlx.SAME)
    source += "float4 main(float3 n : NORMAL) : SV_Target { MRelayToon t = mrelay_toon_defaults();"
    source += " t.normal = n; t.wobble = n.x; return float4(mrelay_view_point(mrelay_toon(t)), 1); }"
    data, code, errors = source.encode(), ctypes.c_void_p(), ctypes.c_void_p()
    compile_ = ctypes.windll.LoadLibrary("d3dcompiler_47.dll").D3DCompile
    compile_.argtypes = [ctypes.c_char_p, ctypes.c_size_t, *[ctypes.c_void_p] * 3, *[ctypes.c_char_p] * 2]
    compile_.argtypes += [ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    result = compile_(
        data, len(data), None, None, None, b"main", b"ps_5_0", 0, 0, ctypes.byref(code), ctypes.byref(errors)
    )
    said = ""
    if errors.value:
        table = ctypes.cast(
            ctypes.cast(errors, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p)
        )
        said = ctypes.string_at(ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(table[3])(errors))
    assert result == 0, said


def _differences(a, b, at=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in a.keys() | b.keys() for d in _differences(a.get(k), b.get(k), f"{at}/{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return [d for n, (x, y) in enumerate(zip(a, b, strict=True)) for d in _differences(x, y, f"{at}/{n}")]
    numbers = isinstance(a, (int, float)) and isinstance(b, (int, float))
    same = abs(a - b) < 1e-4 if numbers else a == b
    return [] if same else [f"{at}: {a} -> {b}"]


def _evaluate(text, name, normal, position, view):
    """Runs the surface colour of a material through the MaterialX graph, over arrays of points."""
    root = ET.fromstring(text)
    graph = root.find(f"nodegraph[@nodedef='ND_{toon_mtlx.NODE}']")
    values = toon_mtlx.parse(text)[name]["values"]
    given = {toon_mtlx.key(k): np.array(v) for k, v in values.items()} | {"normal": normal}
    for node in root.find(f"nodegraph[@name='{toon_mtlx.SCENE}']").findall("constant"):
        given[node.get("name")[2:]] = np.array([float(x) for x in node.find("input").get("value").split(",")])
    nodes, memo = {n.get("name"): n for n in graph}, {}

    def dot(a, b):
        return (a * b).sum(axis=-1, keepdims=True)

    def smooth(x, lo, hi):
        t = np.clip((x - lo) / (hi - lo), 0, 1)
        return t * t * (3 - 2 * t)

    ops = {
        "multiply": lambda a: a["in1"] * a["in2"],
        "add": lambda a: a["in1"] + a["in2"],
        "subtract": lambda a: a["in1"] - a["in2"],
        "dotproduct": lambda a: dot(a["in1"], a["in2"]),
        "normalize": lambda a: a["in"] / np.linalg.norm(a["in"], axis=-1, keepdims=True),
        "smoothstep": lambda a: smooth(a["in"], a["low"], a["high"]),
        "mix": lambda a: a["bg"] * (1 - a["mix"]) + a["fg"] * a["mix"],
        "extract": lambda a: a["in"][..., 2:3],
        "absval": lambda a: np.abs(a["in"]),
        "clamp": lambda a: np.clip(a["in"], 0, 1),
        "reflect": lambda a: a["in"] - 2 * dot(a["in"], a["normal"]) * a["normal"],
        "noise3d": lambda a: np.zeros_like(position[..., :1]),
        "position": lambda a: position,
        "viewdirection": lambda a: -view,
        "transformnormal": lambda a: a["in"],  # the ball stands unturned at the origin
        "floor": lambda a: np.floor(a["in"]),
        "max": lambda a: np.maximum(a["in1"], a["in2"]),
        "min": lambda a: np.minimum(a["in1"], a["in2"]),
        "divide": lambda a: a["in1"] / a["in2"],
        "exp": lambda a: np.exp(a["in"]),
        "ifgreater": lambda a: np.where(a["value1"] > a["value2"], a["in1"], a["in2"]),
        "roughness_anisotropy": lambda a: a["roughness"],
        "generalized_schlick_bsdf": lambda a: 0 * a["weight"],  # the test turns it off
        "uniform_edf": lambda a: a["color"],
        "surface": lambda a: a["edf"],
    }

    def value(ref):
        if ref not in memo:
            args = {}
            for i in nodes[ref].findall("input"):
                if i.get("nodename"):
                    args[i.get("name")] = value(i.get("nodename"))
                elif i.get("interfacename"):
                    args[i.get("name")] = given[i.get("interfacename")]
                elif i.get("type") not in ("string", "integer"):
                    args[i.get("name")] = np.array([float(x) for x in i.get("value").split(",")])
            memo[ref] = ops[nodes[ref].tag](args)
        return memo[ref]

    return value(graph.find("output").get("nodename"))


@pytest.mark.parametrize("mirrored", [0.0, 1.0])
def test_materialx_takes_the_same_side_for_a_light_in_the_middle(enabled, mirrored):
    ball = _ball("Face")
    _run("lookdev.toon_apply", objects="Face", part="face", outline=0.0)
    inputs = _core(ball).inputs
    inputs["Face Map"].default_value, inputs["Face Map Flipped"].default_value = 0.0, 1.0
    inputs["Face Map Use"].default_value, inputs["Face Map Mirrored"].default_value = 1.0, mirrored
    root = ET.fromstring(
        (Path(_run("lookdev.toon_export").outputs["folder"]) / "look.mtlx").read_text("utf-8")
    )
    (light,) = root.findall(".//constant[@name='c_light_direction']/input")
    point = np.array([[0.0, -1.0, 0.0]])
    seen = {}
    for x in (-0.001, 0.0, 0.001):
        light.set("value", f"{x}, 1.0, 0.0")
        text = ET.tostring(root, encoding="unicode")
        (name,) = toon_mtlx.parse(text)
        seen[x] = _evaluate(text, name, point, point, np.array([[0.6, -0.8, 0.0]]))
    # Blender counts a light straight behind as not at the left.
    assert np.allclose(seen[0.0], seen[-0.001], atol=0.01)
    assert np.abs(seen[0.0] - seen[0.001]).max() > 0.1


@pytest.mark.parametrize("style", toon.STYLES)
@pytest.mark.parametrize("part", toon.PARTS)
def test_materialx_graph_matches_the_render(enabled, tmp_path, part, style):
    ball = _ball("Thing")
    _camera()
    _run("lookdev.toon_apply", objects="Thing", part=part, style=style, outline=0.0)
    _run("lookdev.toon_light", azimuth=0.7, elevation=0.6, color="#FFD0A0")
    core = toon_ops.npr_node(ball.data.materials[0])
    core.inputs["Hair Ring"].default_value = 0.0  # its noise differs between the two by nature
    for name in ("Cast Shadow", "Contact", "Rim Reach", "Reflection", "Edge Light"):
        core.inputs[name].default_value = 0.0  # the host's to supply
    for name, value in toon.EXTRAS.items():  # what MaterialX cannot say, at rest
        core.inputs[name].default_value = value
    for name, value in toon.EXTRA_COLORS.items():
        core.inputs[name].default_value = (*value, 1.0)
    core.inputs["Hatch"].default_value, core.inputs["Hatch Scale"].default_value = 0.8, 2.0
    core.inputs["Head Center"].default_value = (0, 0, 0)
    # Wide enough to be measured.
    core.inputs["Rim Width"].default_value = 0.6
    core.inputs["Softness"].default_value = 0.3
    core.inputs["Base Color"].default_value = (0.7, 0.6, 0.5, 1)
    core.inputs["Sheen"].default_value = 0.5
    core.inputs["Sheen Color"].default_value = (0.2, 0.1, 0.3, 1)
    core.inputs["Matcap"].default_value, core.inputs["Matcap Strength"].default_value = (
        (0.3, 0.5, 0.7, 1),
        0.5,
    )
    if part == "hair":
        core.inputs["Strand Shine"].default_value, core.inputs["Strand Width"].default_value = 0.3, 1.0
    if part == "face":
        core.inputs["Face Map Use"].default_value = 0.6
        core.inputs["Face Map"].default_value, core.inputs["Face Map Flipped"].default_value = 0.35, 0.9
    if core.inputs["Edge Glow"].default_value > 0:
        core.inputs["Edge Glow"].default_value = 1.0
    size = 128
    pixels = _render(tmp_path / "ball.exr", size)
    text = (Path(_run("lookdev.toon_export").outputs["folder"]) / "look.mtlx").read_text("utf-8")
    at = ((np.arange(size) + 0.5) / size - 0.5) * 2.2
    x, z = np.meshgrid(at, at)
    radius = np.sqrt(x**2 + z**2)
    normal = np.stack([x, -np.sqrt(np.clip(1 - radius**2, 1e-6, None)), z], axis=-1)
    view = np.broadcast_to(np.array([0.0, -1.0, 0.0]), normal.shape)
    (name,) = toon_mtlx.parse(text)
    want = np.clip(_evaluate(text, name, normal, normal, view), 0, None)
    want = np.broadcast_to(want, (size, size, 3)).copy()
    want[radius > 0.98] = np.nan
    # A pixel on a hard edge mixes both sides: compare only where the neighbours agree.
    around = [np.roll(want, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    with np.errstate(invalid="ignore"):
        calm = (np.max(around, axis=0) - np.min(around, axis=0)).max(axis=2) < 0.04
    assert calm.sum() > 0.35 * size * size
    error = np.abs(pixels[..., :3] - want).max(axis=2)[calm]
    assert np.quantile(error, 0.995) < 0.03, error.max()
