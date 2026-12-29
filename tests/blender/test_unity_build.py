# SPDX-License-Identifier: GPL-3.0-only
"""tools/unity_build.py on a small made-up scene: what a folder of unity_unpack.py becomes in Blender."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("unity_build", ROOT / "tools" / "unity_build.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

EYE = np.eye(4)


def _picture(path, *rgb):
    image = bpy.data.images.new(path.stem, 4, 4)
    image.pixels.foreach_set(np.tile(np.array((*rgb, 1), np.float32), 16))
    image.file_format, image.filepath_raw = "PNG", str(path)
    image.save()
    bpy.data.images.remove(image)


def _placed(x):
    out = EYE.copy()
    out[0, 3] = x
    return out.tolist()


@pytest.fixture
def folder(tmp_path):
    """Two walls of one mesh in two paints, a glowing sheet, one that is only there to hide, and a lamp."""
    for part in ("meshes", "textures"):
        (tmp_path / part).mkdir()
    co = np.array(((-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)), np.float32)
    np.savez(
        tmp_path / "meshes/0000.npz",
        co=co,
        tri=np.array(((0, 1, 2), (0, 2, 3)), np.int32),
        slot=np.zeros(2, np.int32),
        normal=np.tile(np.array((0, -1, 0), np.float32), (4, 1)),
        uv0=np.array(((0, 0), (1, 0), (1, 1), (0, 1)), np.float32),
        color=np.ones((4, 4), np.float32),
    )
    _picture(tmp_path / "textures/a.png", 0.5, 0.5, 0.5)
    _picture(tmp_path / "textures/rough.png", 0.25, 0.25, 0.25)
    spec = importlib.util.spec_from_file_location("unity_unpack", ROOT / "tools" / "unity_unpack.py")
    unpack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(unpack)
    surface = {"kind": "surface", "shader": "s", "two_sided": False}
    files = {"base": "textures/a.png", "roughness": "textures/rough.png"}
    sheet = {"kind": "effect", "shader": "v", "two_sided": True, "files": {}}
    look = unpack.effect({"_DstBlend": 1.0}, {"_TintColor": (0, 2, 0, 1)}, {})
    materials = [
        surface | {"name": "M_wall", "files": files, "metal": 0.0, "occlusion": 1.0},
        surface | {"name": "M_plain", "files": {}, "metal": 1.0, "roughness": 0.3, "color": [1, 0, 0, 1]},
        sheet | {"name": "M_glow", "effect": look},
        sheet | {"name": "M_hide", "effect": look | {"blend": "none"}},
    ]
    nodes = [{"name": "root", "parent": None, "matrix": _placed(0)}]
    nodes += [
        {"name": n, "parent": 0, "matrix": _placed(x), "mesh": 0, "materials": [m], "hidden": h}
        for n, x, m, h in (
            ("a", 0, 0, False),
            ("b", 3, 1, False),
            ("c", 6, 2, True),
            ("d", 9, 3, False),
            ("e", 40, 0, False),
        )
    ]
    box = np.column_stack((np.eye(3) / 5, np.zeros(3)))
    lamp = {
        "type": "tube",
        "length": 3,
        "color": [1, 1, 1],
        "watts": 90,
        "reach": 9,
        "aim": [1, 0, 0],
        "place": [0, -3, 0],
    }
    lamps = [lamp | {"box": box.tolist()}]
    scene = {
        "format": "mrelay-unity-scene",
        "version": 1,
        "source": "small.zipmod",
        "nodes": nodes,
        "lights": lamps,
    }
    scene |= {"materials": materials, "meshes": [{"name": "wall", "file": "meshes/0000.npz"}]}
    (tmp_path / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    lines = [
        unpack.entry(m["name"], m["files"], m, {}, baked=True) for m in materials if m["kind"] == "surface"
    ]
    pack = {"format": "mrelay-toon-pack", "version": 1, "materials": lines}
    (tmp_path / "pack.json").write_text(json.dumps(pack), encoding="utf-8")
    # Light from Unity's grid: 0.5 everywhere, 1 more on what faces Unity's +x, which is Blender's -X.
    cells = np.zeros((3, 2, 2, 2, 4), np.float16)
    cells[..., 3], cells[0, ..., 0] = 0.5, 1.0
    np.savez(tmp_path / "baked.npz", light=cells, start=np.full(3, -50.0), inverse=np.full(3, 0.01), gain=1.0)
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    return tmp_path


def test_things_keep_their_place_mesh_and_paint(enabled, folder):
    objects = {o.name: o for o in tool.build(folder, "plain")}
    assert set(objects) == {"a", "b", "c", "e"}  # d only hid what was behind it
    assert objects["a"].data == objects["b"].data
    assert objects["b"].material_slots[0].material.name == "M_plain"
    assert objects["a"].material_slots[0].material.name == "M_wall"
    assert objects["b"].matrix_world.translation.x == pytest.approx(3) and objects["c"].hide_render
    mesh = objects["a"].data
    assert mesh.polygons[0].normal.y == pytest.approx(-1) and "UV0" in mesh.uv_layers
    lamps = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert len(lamps) == tool.BEADS and sum(o.data.energy for o in lamps) == pytest.approx(90)
    assert {o.name for o in lamps[0].light_linking.receiver_collection.objects} == {
        "a",
        "b",
    }  # e is out of the box


def test_toon_materials_reach_every_object_and_the_scene_keeps_its_light(enabled, folder):
    objects = {o.name: o for o in tool.build(folder, "toon")}
    shown = {n: o.material_slots[0].material for n, o in objects.items()}
    assert shown["a"].name.startswith("NPR·M_wall") and shown["e"] == shown["a"]
    assert shown["b"].name.startswith("NPR·M_plain") and shown["c"].name == "M_glow"
    core = next(n for n in shown["a"].node_tree.nodes if n.type == "GROUP" and "Lit Gain" in n.inputs)
    assert core.inputs["Emission"].links[0].from_node.name == tool.GLOW
    assert core.inputs["Roughness"].is_linked and core.inputs["Rim"].default_value == 0
    metal = next(n for n in shown["b"].node_tree.nodes if n.type == "GROUP" and "Lit Gain" in n.inputs)
    assert metal.inputs["Metal"].default_value == 1 and metal.inputs["Metal Real"].default_value == 1
    assert metal.inputs["Metal Studio"].default_value == 0
    scene = bpy.context.scene
    assert scene.world.name == "Sky"
    assert not [o for o in scene.objects if o.type == "LIGHT" and o.data.type == "SUN" and not o.hide_render]


def _change(folder, change):
    file = folder / "scene.json"
    scene = json.loads(file.read_text(encoding="utf-8"))
    change(scene)
    file.write_text(json.dumps(scene), encoding="utf-8")


def test_a_cut_out_stays_cut_after_the_pack(enabled, folder):
    def cut(scene):
        scene["materials"][0]["files"]["alpha"] = "textures/a.png"
        scene["materials"][0]["cutoff"] = 0.3

    _change(folder, cut)
    pack = json.loads((folder / "pack.json").read_text(encoding="utf-8"))
    pack["materials"][0]["maps"]["alpha"] = "textures/a.png:r"
    (folder / "pack.json").write_text(json.dumps(pack), encoding="utf-8")
    objects = {o.name: o for o in tool.build(folder, "toon")}
    tree = objects["a"].material_slots[0].material.node_tree
    core = next(n for n in tree.nodes if n.type == "GROUP" and "Lit Gain" in n.inputs)
    step = core.inputs["Alpha"].links[0].from_node
    assert step.operation == "GREATER_THAN" and step.inputs[1].default_value == pytest.approx(0.3)


@pytest.mark.parametrize("look", ["plain", "toon"])
def test_a_shared_mesh_has_room_for_the_longest_list(enabled, folder, look):
    def longer(scene):
        next(n for n in scene["nodes"] if n["name"] == "b")["materials"] = [0, 1]

    _change(folder, longer)
    objects = {o.name: o for o in tool.build(folder, look)}
    names = [s.material.name for s in objects["b"].material_slots]
    assert len(names) == 2 and names[0].endswith("M_wall") and names[1].endswith("M_plain")


def test_no_more_lamp_sets_than_blender_can_tell_apart():
    rows = np.random.default_rng(1).random((400, 12)) < 0.5
    out, extra = tool.fewer(rows, most=30)
    assert len(np.unique(out, axis=0)) <= 30
    assert (out | ~rows).all()  # nobody lost a lamp
    assert extra == (out & ~rows).sum()
    same, extra = tool.fewer(rows[:5], most=30)
    assert (same == rows[:5]).all() and extra == 0
    # 4 lamps matter, the other 8 are out of reach: 16 answers are all that is needed.
    near = np.zeros_like(rows)
    near[:, :4] = True
    out, extra = tool.fewer(rows, near, most=30)
    assert extra == 0 and (out == rows)[near].all()


def test_a_thing_can_be_kept_from_casting_a_shadow(enabled, folder):
    def change(scene):
        next(n for n in scene["nodes"] if n["name"] == "b")["shadow"] = False

    _change(folder, change)
    objects = {o.name: o for o in tool.build(folder, "plain")}
    assert objects["a"].visible_shadow and not objects["b"].visible_shadow


def test_baked_light_falls_by_the_side_a_wall_faces(enabled, folder):
    """Drawn through the group itself: +x of Unity is the bright side."""
    group = tool.baked_group(folder / "baked.npz")
    mat = bpy.data.materials.new("probe")
    n = tool.Nodes(mat.node_tree)
    mat.node_tree.nodes.clear()
    node = mat.node_tree.nodes.new("ShaderNodeGroup")
    node.node_tree = group
    n.feed(n.new("ShaderNodeNewGeometry", out=1), node.inputs[0])
    light, out = (mat.node_tree.nodes.new(k) for k in ("ShaderNodeEmission", "ShaderNodeOutputMaterial"))
    n.feed(node.outputs[0], light.inputs[0])
    n.feed(light.outputs[0], out.inputs[0])
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.data.materials.append(mat)
    seen = []
    for eye in ((-6, 0, 0), (0, -6, 0)):
        tool.shoot(folder, "probe", eye, (0, 0, 0), size=(32, 32))
        seen.append(tool._read(folder / "shots/probe.exr")[16, 16, :3])
    assert seen[0] == pytest.approx((1.5, 0.5, 0.5), abs=0.02)
    assert seen[1] == pytest.approx((0.5, 0.5, 0.5), abs=0.02)


def test_grading_reads_red_across_green_down_blue_by_square(enabled):
    size = 32
    g, column = np.mgrid[0:size, 0 : size * size]
    table = np.stack((column % size, g, column // size), -1) / (size - 1)
    light = np.array([[[0.02, 0.2, 1.0]]])
    wanted = np.log2(light * 5.555556 + 0.047996) * 0.0735 + 0.386036
    assert tool.grade(light, table) == pytest.approx(wanted, abs=1e-4)


def test_a_folder_of_something_else_is_refused(enabled, tmp_path):
    (tmp_path / "scene.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        tool.build(tmp_path)


def test_a_library_works_in_a_file_that_has_nothing_of_the_scene(enabled, folder, tmp_path):
    """What stands far from its own origin comes back to it; the scene's lamps and baked light stay behind."""
    with np.load(folder / "meshes/0000.npz") as kept:
        data = dict(kept)
    np.savez(folder / "meshes/0000.npz", **data | {"co": data["co"] + np.array((90, 0, 0), np.float32)})
    file = tmp_path / "library" / "small.blend"
    mats, things = tool.library(folder, file, thumbs=16)
    assert {m.name for m in mats} == {"NPR·M_wall", "NPR·M_plain"}
    assert {o.name for o in things} == {"a", "b", "c"}  # e is a again, d draws nothing
    assert max(abs(v.co.x) for v in things[0].data.vertices) == pytest.approx(1)
    assert all(t.asset_data and any(t.preview.image_pixels_float) for t in (*mats, *things))
    shelves = (file.parent / "blender_assets.cats.txt").read_text(encoding="utf-8")
    assert all(t.asset_data.catalog_id in shelves for t in (*mats, *things))
    tool._catalog(file.parent, "small/材质")  # asked again: no second shelf
    assert (file.parent / "blender_assets.cats.txt").read_text(encoding="utf-8") == shelves
    wall = next(m for m in mats if m.name == "NPR·M_wall")
    core = tool._core(wall)
    assert max(core.inputs["Shade Tint"].default_value[:3]) > 0 and core.inputs["Roughness"].is_linked
    assert not [n for n in wall.node_tree.nodes if getattr(n, "uv_map", "")]
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(file))
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    with bpy.data.libraries.load(str(file)) as (_, into):
        into.materials = ["NPR·M_wall"]
    assert into.materials[0] and not [o for o in bpy.data.objects if o.name.startswith("Lamp")]
    pictures = [i for i in bpy.data.images if i.source == "FILE"]
    assert pictures and all(i.packed_file for i in pictures)
