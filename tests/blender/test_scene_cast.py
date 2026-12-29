# SPDX-License-Identifier: GPL-3.0-only
"""tools/scene_cast.py: the figure of test_pmx_build.py in the scene of test_unity_build.py."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

ROOT = Path(__file__).resolve().parents[2]


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load(ROOT / "tools" / "scene_cast.py")
_people, _places = (_load(Path(__file__).with_name(f"test_{n}_build.py")) for n in ("pmx", "unity"))
figure, folder = _people.figure, _places.folder
LAMP = {
    "type": "point",
    "color": [1, 0.5, 0],
    "watts": 4 * math.pi**2,
    "reach": 5,
    "aim": [0, 0, -1],
    "place": [0, 0, 2],
}


@pytest.fixture
def stage(enabled, figure, folder):
    """The scene open, a floor 0.3 up in it, and the figure in a file beside it."""
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    _people.tool.build(figure, "toon")
    file = folder / "doll.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(file))
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    tool.unity_build.build(folder, "toon")
    bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, 0.3))
    bpy.context.object["unity_kind"] = "surface"
    return folder, file


def _core(obj):
    return tool.unity_build._core(obj.material_slots[0].material)


def _is_toon(obj):
    return obj.type == "MESH" and _core(obj) is not None


def test_a_figure_stands_on_the_floor_in_the_light_of_the_place(stage):
    folder, file = stage
    walls = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    shelf, found = tool.cast(file, (1, -1), 90, folder)
    rig = next(o for o in shelf.objects if o.type == "ARMATURE")
    people = [o for o in shelf.objects if o.type == "MESH" and o.name.partition(".")[0] != tool.UNDER]
    assert found["floor"] == pytest.approx(0.3) and rig.matrix_world.translation.z == pytest.approx(0.3)
    assert (rig.matrix_world.to_3x3() @ tool.Vector((0, -1, 0))).x == pytest.approx(1)  # 90 looks along +X
    for obj in people:
        core = _core(obj)
        assert core.inputs["World Color"].is_linked and core.inputs["World Tint"].default_value == 1
        asked = obj.material_slots[0].material.node_tree.nodes[tool.SHADE]
        assert asked.node_tree.name == tool.unity_build.BAKED
        face = obj.material_slots[0].material[tool._part_key()] == "face"
        assert asked.inputs[0].is_linked != face  # the face is one tone, all else by how it is turned
        if face:
            assert tuple(asked.inputs[0].default_value) == pytest.approx((1, 0, 0), abs=1e-6)
    # Its key light is nobody else's, and the roof does not stop it.
    assert found["suns"] == 1
    sun = next(o for o in shelf.objects if o.type == "LIGHT")
    linking = sun.light_linking
    assert set(linking.receiver_collection.objects) == set(linking.blocker_collection.objects) == set(people)
    # The lamp in reach lights it beside the walls it lit before.
    lit = set(bpy.data.collections["Lit by 0"].objects)
    assert found["lamps"] == 1 and set(people) <= lit and lit & set(walls)


def test_out_of_reach_no_lamp_is_shared_and_two_do_not_share_a_light(stage):
    folder, file = stage
    first, near = tool.cast(file, (1, -1), 0, folder)
    second, far = tool.cast(file, (30, 0, 2), 0, folder)
    assert (near["lamps"], far["lamps"], far["floor"]) == (1, 0, 2)
    suns = [next(o for o in s.objects if o.type == "LIGHT") for s in (first, second)]
    assert suns[0] != suns[1] and suns[0].data != suns[1].data
    with pytest.raises(SystemExit, match="没有地面"):
        tool._floor(400, 0)


def test_the_light_read_here_is_the_light_the_nodes_draw(folder):
    """The same two numbers test_unity_build.py finds in a picture of the node group."""
    baked = tool.Baked(folder / "baked.npz")
    assert baked.at((0, 0, 0), (-1, 0, 0)) == pytest.approx((1.5, 0.5, 0.5))
    assert baked.at((0, 0, 0), (0, -1, 0)) == pytest.approx((0.5, 0.5, 0.5))


def test_the_key_takes_the_colour_of_the_strongest_light_but_never_stands_behind():
    front, warm = (0, -1, 0), np.array((1, 0.5, 0.25))
    way, color = tool.key_light(lambda w: warm * max(w[0], 0), front)
    assert way.x > 0.5 and way.y < 0 and way.z > 0
    assert color[0] > color[1] > color[2] and color.max() <= 1
    way, behind = tool.key_light(lambda w: warm * max(w[1], 0), front)
    assert way.y < 0 and behind[0] > 1.5 * behind[2]  # all light from behind: its colour still tells
    above = tool.key_light(lambda w: warm * (w[2] > 0.9), front)[1]
    assert above[0] > 1.5 * above[2]
    dim, dark = (tool.key_light(lambda w, k=k: warm * k, front)[1].max() for k in (0.2, 0))
    assert color.max() > dim > dark == pytest.approx(tool.DIMMEST)


def test_strength_of_the_place_reaches_paint_eyes_and_shines(stage):
    """The core asks the key light for its colour alone: a strength set anywhere else would do nothing."""
    folder, file = stage
    seen = []
    for level in (0.02, 1.0):
        cells = np.zeros((3, 2, 2, 2, 4), np.float16)
        cells[..., 3] = np.array((0.5, 1, 0.5)).reshape(3, 1, 1, 1) * level
        np.savez(
            folder / "baked.npz", light=cells, start=np.full(3, -50.0), inverse=np.full(3, 0.01), gain=1.0
        )
        shelf, found = tool.cast(file, (30, 0, 2), 0, folder)
        sun = next(o for o in shelf.objects if o.type == "LIGHT")
        assert tuple(sun.data.color) == pytest.approx(tuple(found["color"]))
        rims = [_core(o).inputs["Rim"].default_value for o in shelf.objects if _is_toon(o)]
        face = next(o for o in shelf.objects if o.type == "MESH" and "顏" in o.name)
        share = _core(face).inputs["Base Color"].links[0].from_node.inputs[1].default_value
        assert share[0] > share[1] == 1  # green light: skin keeps its red
        seen.append((max(sun.data.color), max(rims)))  # a face has none
    assert seen[0][0] < 0.5 < seen[1][0]
    assert seen[0][1] / seen[1][1] == pytest.approx(seen[0][0] / seen[1][0], rel=0.01)


def test_a_wall_stops_a_lamp(stage):
    lamp = {"place": [30, 0, 3]}
    assert tool._open((30, 0, 1), lamp)
    bpy.ops.mesh.primitive_plane_add(size=2, location=(30, 0, 2))
    wall = bpy.context.object
    wall["unity_kind"] = "surface"
    bpy.context.view_layer.update()
    assert not tool._open((30, 0, 1), lamp)
    wall["unity_kind"] = "effect"  # a flame or a beam
    assert tool._open((30, 0, 1), lamp)


def test_a_lamp_falls_off_and_keeps_to_its_reach_and_cone():
    up, at = np.array((0, 0, 1.0)), np.zeros(3)
    assert tool.lamp_light([LAMP], at, up) == pytest.approx((0.25, 0.125, 0))
    assert not tool.lamp_light([LAMP], at, -up).any()
    assert not tool.lamp_light([LAMP | {"reach": 1.5}], at, up).any()
    spot = LAMP | {"type": "spot", "angle": 0.5}
    assert tool.lamp_light([spot], at, up).any()
    assert not tool.lamp_light([spot | {"aim": [1, 0, 0]}], at, up).any()
