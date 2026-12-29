# SPDX-License-Identifier: GPL-3.0-only
"""lookdev.toon_pbr_metal: real metal laid over toon materials."""

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.lookdev import metal_ops, toon_ops  # noqa: E402


def _run(op, **values):
    return REGISTRY.invoke(op, values, bpy.context, actor="human")


@pytest.fixture
def ball(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)

    def make(name, metal, color=(1.0, 0.7, 0.3, 1), x=0.0, toon=True):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, location=(x, 0, 0))
        obj = bpy.context.object
        obj.name = name
        bpy.ops.object.shade_smooth()
        mat = bpy.data.materials.new(name)
        obj.data.materials.append(mat)
        shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        shader.inputs["Base Color"].default_value = color
        shader.inputs["Metallic"].default_value = metal
        shader.inputs["Roughness"].default_value = 0.4
        if toon:
            assert _run("lookdev.toon_apply", objects=name, part="cloth", style="pbr", outline=0.0).ok
        return obj

    return make


def _node(obj):
    return obj.material_slots[0].material.node_tree.nodes.get(metal_ops.METAL)


def test_only_materials_with_metal_get_it(ball):
    gold, cloth = ball("Gold", 1.0), ball("Cloth", 0.0, x=3)
    result = _run("lookdev.toon_pbr_metal", objects="Gold,Cloth", brushed=0.5)
    assert result.ok and len(result.outputs["materials"]) == 1
    assert _node(cloth) is None
    assert _node(gold).inputs["Brushed"].default_value == 0.5
    assert _node(gold).inputs["Roughness"].default_value == pytest.approx(0.4)
    assert not _run("lookdev.toon_pbr_metal", objects="Cloth").ok


def test_it_follows_new_pictures_and_comes_off_again(ball):
    gold = ball("Gold", 1.0)
    core = toon_ops.npr_node(gold.material_slots[0].material)
    tree = core.id_data
    surface = core.outputs["Shader"].links[0].to_socket
    assert _run("lookdev.toon_pbr_metal", objects="Gold").ok
    picture = tree.nodes.new("ShaderNodeTexImage")
    tree.links.new(picture.outputs[0], core.inputs["Base Color"])
    assert _run("lookdev.toon_apply", objects="Gold", part="cloth", style="pbr", outline=0.0).ok
    assert _run("lookdev.toon_pbr_metal", objects="Gold").ok
    assert sum(n.name.startswith(metal_ops.METAL) for n in tree.nodes) == 1
    assert _node(gold).inputs["Base Color"].links[0].from_node == picture
    assert _run("lookdev.toon_pbr_metal", objects="Gold", strength=0.0).ok
    assert _node(gold) is None and surface.links[0].from_node == core


def test_metal_picked_by_colour_counts(ball):
    gold = ball("Gold", 0.0)
    core = toon_ops.npr_node(gold.material_slots[0].material)
    core.inputs["Metal Color"].default_value = (1.0, 0.7, 0.3, 1)
    core.inputs["Metal Range"].default_value = 0.2
    assert _run("lookdev.toon_pbr_metal", objects="Gold").ok
    assert _node(gold).inputs["Metal Range"].default_value == pytest.approx(0.2)


def test_it_renders_like_blenders_own_metal(ball, tmp_path):
    plain = ball("Plain", 1.0, toon=False)
    gold = ball("Gold", 1.0)
    scene = bpy.context.scene
    for obj in list(scene.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj)
    lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", "POINT"))
    lamp.data.energy, lamp.location = 800, (-3, -5, 4)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.location, camera.rotation_euler = (0, -6, 0), (np.pi / 2, 0, 0)
    for obj in (lamp, camera):
        scene.collection.objects.link(obj)
    scene.camera = camera
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = scene.render.resolution_y = 96

    def shot(shown, name):
        for obj in (plain, gold):
            obj.hide_render = obj is not shown
        scene.render.filepath = str(tmp_path / name)
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(str(tmp_path / name))
        pixels = np.empty(96 * 96 * 4, np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(96, 96, 4)[30:66, 30:66, :3]

    wanted, before = shot(plain, "plain.png"), shot(gold, "toon.png")
    assert _run("lookdev.toon_pbr_metal", objects="Gold").ok
    after = shot(gold, "metal.png")
    assert np.abs(after - wanted).mean() < 0.02
    assert np.abs(before - wanted).mean() > 3 * np.abs(after - wanted).mean()
