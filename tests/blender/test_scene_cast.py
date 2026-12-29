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


def test_the_key_comes_from_the_bright_side_and_never_from_behind():
    front = (0, -1, 0)
    way, color, _ = tool.key_light(lambda w: np.array((1, 0.5, 0.5)) * max(w[0], 0), front)
    assert way.x > 0.5 and way.y < 0 and way.z > 0 and color[0] == 1 and color[1] < 1
    way, _, _ = tool.key_light(lambda w: np.ones(3) * max(w[1], 0), front)  # all light from behind
    assert way.y < 0
    assert tool.key_light(lambda w: np.zeros(3), front)[2] == tool.DIMMEST > 0


def test_a_lamp_falls_off_and_keeps_to_its_reach_and_cone():
    up, at = np.array((0, 0, 1.0)), np.zeros(3)
    assert tool.lamp_light([LAMP], at, up) == pytest.approx((0.25, 0.125, 0))
    assert not tool.lamp_light([LAMP], at, -up).any()
    assert not tool.lamp_light([LAMP | {"reach": 1.5}], at, up).any()
    spot = LAMP | {"type": "spot", "angle": 0.5}
    assert tool.lamp_light([spot], at, up).any()
    assert not tool.lamp_light([spot | {"aim": [1, 0, 0]}], at, up).any()
