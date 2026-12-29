# SPDX-License-Identifier: GPL-3.0-only
"""The drawing tools: distances against the plain formula, curvature by its sign, one laid on a material."""

import math

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import shader_nodes, toon_nodes, toon_ops, toon_tools
from test_toon import _ball, _camera, _render, _run


@pytest.fixture(autouse=True)
def empty_scene(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj)


@pytest.mark.parametrize("kind", toon_tools.MODES)
def test_every_tool_can_be_made(enabled, kind):
    for mode in toon_tools.MODES[kind]:
        group = toon_tools.tool_group(kind, mode, detail=2)
        items = [(i.in_out, i.name) for i in group.interface.items_tree]
        assert len(set(items)) == len(items), (mode, items)
        assert {way for way, _ in items} == {"INPUT", "OUTPUT"}, mode
        begin = next(n for n in group.nodes if n.type == "GROUP_INPUT")
        end = next(n for n in group.nodes if n.type == "GROUP_OUTPUT")
        assert all(s.is_linked for s in (*begin.outputs, *end.inputs) if s.type != "CUSTOM"), mode
        assert toon_tools.tool_group(kind, mode, detail=2) == group


def _worked(file, entry, out="dist", **given):
    """What the code gives for plain numbers: all is worked out while drawing."""
    t = toon_nodes._Tree(bpy.data.node_groups.new("x", "ShaderNodeTree"))
    program = toon_tools._program("common", file)
    names = {p.name: p.size for p in program.entry(entry).params if p.way == "in"}
    ready = {name: (0.0,) * size if size > 1 else 0.0 for name, size in names.items()}
    ready |= {"size": 1.0} if "size" in names else {}
    given = {out: 0.0, **ready, "invert": -1.0, **given}
    known = {p.name for p in program.entry(entry).params}
    return shader_nodes.draw(t, program, entry, **{k: v for k, v in given.items() if k in known})[out]


QUAD = [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.5, 0.0), (-0.5, 0.5, 0.0)]


@pytest.mark.parametrize(
    "shape, given, want",
    [
        ("2d_circle", {"co": (3.0, 4.0, 9.0), "radius": 2.0}, 3.0),
        ("2d_circle", {"co": (3.0, 4.0, 0.0), "radius": 1.0, "size": 2.0}, 3.0),
        ("2d_circle", {"co": (1.0, 0.0, 0.0), "radius": 0.5, "lw": 0.2}, 0.4),
        ("2d_circle", {"co": (1.0, 0.0, 0.0), "radius": 0.5, "invert": 1.0}, -0.5),
        ("2d_rectangle", {"co": (4.0, 5.0, 0.0), "v1": 2.0, "v2": 2.0}, 5.0),
        ("3d_sphere", {"co": (2.0, 3.0, 6.0), "radius": 1.0}, 6.0),
        ("3d_box", {"co": (0.0, 0.0, 0.1), "v1": 2.0, "v2": 2.0, "v3": 1.0}, -0.4),
        ("3d_torus", {"co": (2.0, 0.0, 0.0), "radius": 1.0, "v1": 0.25}, 0.75),
        ("3d_plane", {"co": (1.0, 2.0, 3.0), "p1": (0.0, 0.0, 5.0)}, 3.0),
        *(
            (
                "2d_bezier",
                {"co": co, "p1": (-1.0, 0.0, 0.0), "p2": control, "p3": (1.0, 0.0, 0.0)},
                far,
            )
            for co, control, far in (
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.0),  # Point B lies on the curve
                ((0.0, 0.5, 0.0), (0.0, 1.0, 0.0), 0.0),
                ((0.0, 0.2, 0.0), (0.0, 0.0, 0.0), 0.2),  # a straight one
            )
        ),
        ("2d_ellipse", {"co": (0.75, 0.0, 0.0), "v1": 2.0, "v2": 0.0}, 0.0),
        *(
            (
                "2d_quad",
                {"co": (0.0, 0.2, 0.0), **dict(zip(("p1", "p2", "p3", "p4"), points, strict=True))},
                -0.3,
            )
            for points in (QUAD, QUAD[::-1])
        ),
    ],
)
def test_shapes_measure_distance(enabled, shape, given, want):
    assert _worked("shapes", f"node_sdf_prim_{shape}", **given) == pytest.approx(want, abs=1e-5)


@pytest.mark.parametrize(
    "mode, given, want",
    [
        ("union", {}, 0.2),
        ("intersect", {}, 0.5),
        ("diff", {}, 0.2),
        ("dilate", {"v": 0.1}, 0.4),
        ("annular", {"v": 0.2}, 0.4),
        ("union_smooth", {"v": 0.0001}, 0.2),
        ("blend", {"v": 0.5}, 0.35),
        ("invert", {}, -0.5),
    ],
)
def test_shapes_combine(enabled, mode, given, want):
    a, b = (0.5, 0.2) if mode != "diff" else (0.2, 0.5)
    got = _worked("combine", f"node_sdf_op_{mode}", a=a, b=b, n=1.0, **given)
    assert got == pytest.approx(want, abs=1e-3)


def test_moves_leave_the_place_alone_at_rest(enabled):
    p = (0.2, 0.3, 0.4)
    still = _worked("move", "node_sdf_vector_op_radial_shear", out="vout", p=p, pos=(0.0, 0.0, 0.0), d=0.0)
    assert tuple(still) == pytest.approx(p, abs=1e-6)
    for cell in range(12):  # flipped, never turned: across stays across
        x, y, _ = _worked(
            "move", "node_sdf_vector_op_random_uv_flip", out="vout", p=p, p2=(cell, 0.0, 0.0), pos=p, d=0.0
        )
        assert min(abs(x - 0.2), abs(x - 0.8)) < 1e-5 and min(abs(y - 0.3), abs(y - 0.7)) < 1e-5


def test_hexagons_lie_either_way(enabled):
    flat, tall = (toon_tools.tool_group("hexagon", "hex", axis=axis) for axis in ("xyz", "yxz"))
    assert flat != tall and toon_tools.tool_group("hexagon", "hex", axis="yzx") == tall


def test_a_wrong_output_leaves_nothing_behind(enabled):
    before = set(bpy.data.node_groups)
    given = {"kind": "shape", "mode": "circle", "output": "typo"}
    result = REGISTRY.invoke("lookdev.toon_tool", given, bpy.context, actor="human")
    assert not result.ok and "typo" in result.message and set(bpy.data.node_groups) == before
    kept = toon_tools.tool_group("shape", "circle")
    assert not REGISTRY.invoke("lookdev.toon_tool", given, bpy.context, actor="human").ok
    assert kept.name in bpy.data.node_groups


def test_oklab_follows_the_working_space(enabled, tmp_path):
    group = toon_tools.tool_group("ramp", "linear", stops=2)
    mat = bpy.data.materials.new("ramp")
    t = toon_nodes._Tree(mat.node_tree)
    mat.node_tree.nodes.clear()
    node = t.node("ShaderNodeGroup", node_tree=group)
    shown = t.node("ShaderNodeEmission", {0: node.outputs[0]}).outputs[0]
    t.node("ShaderNodeOutputMaterial", {0: shown})
    bpy.ops.mesh.primitive_plane_add(size=4, rotation=(math.pi / 2, 0, 0))
    bpy.context.object.data.materials.append(mat)
    _camera()
    bpy.ops.wm.set_working_color_space(working_space="ACEScg", convert_colors=True)
    try:
        ends = [toon_nodes.scene_color(c)[:3] for c in ((0.0, 0.0, 1.0), (1.0, 1.0, 1.0))]
        for name, color in zip(("Color 1", "Color 2"), ends, strict=True):
            node.inputs[name].default_value = (*color, 1.0)
        for made in (group, toon_tools.tool_group("ramp", "linear", stops=2)):  # made before, asked for after
            node.node_tree = made
            for fac, want in ((0.0, ends[0]), (0.5, (0.281338, 0.361031, 0.986199)), (1.0, ends[1])):
                node.inputs["Fac"].default_value = fac
                pixel = _render(tmp_path / "a.exr", 8)[4, 4, :3]
                assert np.allclose(pixel, want, atol=0.004), (fac, pixel)
    finally:
        bpy.ops.wm.set_working_color_space(working_space="Linear Rec.709", convert_colors=True)


def test_colours_meet_in_oklab(enabled, tmp_path):
    group = toon_tools.tool_group("ramp", "linear", stops=2)
    mat = bpy.data.materials.new("ramp")
    t = toon_nodes._Tree(mat.node_tree)
    mat.node_tree.nodes.clear()
    node = t.node("ShaderNodeGroup", node_tree=group)
    node.inputs["Color 1"].default_value, node.inputs["Color 2"].default_value = (0, 0, 1, 1), (1, 1, 1, 1)
    shown = t.node("ShaderNodeEmission", {0: node.outputs[0]}).outputs[0]
    t.node("ShaderNodeOutputMaterial", {0: shown})
    bpy.ops.mesh.primitive_plane_add(size=4, rotation=(math.pi / 2, 0, 0))
    bpy.context.object.data.materials.append(mat)
    _camera()
    for fac, want in ((0.0, (0, 0, 1)), (0.5, (0.173, 0.364, 1.085)), (1.0, (1, 1, 1))):
        node.inputs["Fac"].default_value = fac
        assert np.allclose(_render(tmp_path / "a.exr", 8)[4, 4, :3], want, atol=0.02)


@pytest.mark.parametrize("engine", ["BLENDER_EEVEE", "CYCLES"])
def test_curvature_tells_edges_from_hollows(enabled, tmp_path, engine):
    mat = bpy.data.materials.new("bend")
    t = toon_nodes._Tree(mat.node_tree)
    mat.node_tree.nodes.clear()
    node = t.node("ShaderNodeGroup", node_tree=toon_tools.tool_group("curvature"))
    node.inputs["Distance"].default_value = 0.1
    both = t.node("ShaderNodeCombineColor", {0: node.outputs["Convex"], 1: node.outputs["Concave"]})
    t.node("ShaderNodeOutputMaterial", {0: t.node("ShaderNodeEmission", {0: both.outputs[0]}).outputs[0]})
    # Two walls meet in the middle with the hollow towards the camera; an upright bar stands out on the left.
    mesh = bpy.data.meshes.new("walls")
    points = [(-2, -1), (-1.4, -0.4), (-0.8, -1), (0, 0), (2, -2)]
    mesh.from_pydata(
        [(x, y, z) for z in (-2, 2) for x, y in points], [], [(k, k + 1, k + 6, k + 5) for k in range(4)]
    )
    obj = bpy.data.objects.new("walls", mesh)
    mesh.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    _camera(3.0)
    bpy.context.scene.render.engine = engine
    if engine == "CYCLES":
        bpy.context.scene.cycles.samples = 8
    row = _render(tmp_path / "a.exr")[48]
    at = lambda x: row[round((x / 3.0 + 0.5) * 95)]  # noqa: E731
    # Rays of EEVEE go through the picture and miss by a little.
    assert at(-0.8)[0] > 0.3 and at(-0.8)[0] > at(-0.8)[1] * 5
    assert at(0.0)[1] > 0.3 and at(0.0)[1] > at(0.0)[0] * 5
    assert max(at(0.7)[:2]) < 0.1
    assert max(row[-2][:2]) < 0.1  # the border of the picture is no edge


def test_a_tool_lies_on_one_input_and_comes_off(enabled, tmp_path):
    ball = _ball("Coat", color=(0.2, 0.2, 0.2, 1))
    _camera()
    _run("lookdev.toon_apply", objects="Coat", part="cloth", outline=0.0)
    mat = ball.material_slots[0].material
    core = toon_ops.npr_node(mat)
    before, count = tuple(core.inputs["Base Color"].default_value), len(mat.node_tree.nodes)
    linked = core.inputs["Base Color"].is_linked
    plain = _render(tmp_path / "plain.exr")
    given = {"objects": "Coat", "kind": "shape", "mode": "corner", "coords": "object", "into": "Base Color"}
    for _ in range(2):  # the second takes the place of the first
        _run("lookdev.toon_tool", color="#FF0000", **given)
    laid = _render(tmp_path / "laid.exr")
    assert laid[48, 30, 0] > laid[48, 30, 1] * 3
    assert np.allclose(laid[48, 66, :3], plain[48, 66, :3], atol=0.02)
    _run("lookdev.toon_tool", remove=True, **given)
    assert len(mat.node_tree.nodes) == count and core.inputs["Base Color"].is_linked == linked
    assert tuple(core.inputs["Base Color"].default_value) == before
    assert np.allclose(_render(tmp_path / "back.exr"), plain, atol=0.01)


def test_shapes_are_drawn_from_the_front(enabled, tmp_path):
    """front looks at the character as the camera does: a quarter that is up stays up."""
    _ball("Coat", color=(0.2, 0.2, 0.2, 1))
    _camera()
    _run("lookdev.toon_apply", objects="Coat", part="cloth", outline=0.0)
    given = {"objects": "Coat", "kind": "shape", "mode": "corner", "into": "Base Color", "color": "#FF0000"}
    seen = {}
    for coords in ("object", "front"):
        _run("lookdev.toon_tool", coords=coords, **given)
        image = _render(tmp_path / f"{coords}.exr")
        seen[coords] = image[..., 0] > image[..., 1] * 3
    upper, lower = ({c: s[rows].sum() for c, s in seen.items()} for rows in (slice(20, 44), slice(52, 76)))
    assert upper["object"] == pytest.approx(lower["object"], rel=0.15)
    assert min(upper["front"], lower["front"]) < max(upper["front"], lower["front"]) * 0.3


def test_water_runs_with_the_frames(enabled):
    _ball("Pond")
    done = _run("lookdev.toon_tool", objects="Pond", kind="water", mode="caustic")
    tree = bpy.data.materials[done.outputs["materials"][0]].node_tree
    node = next(n for n in tree.nodes if n.type == "GROUP" and n.node_tree.name == done.outputs["group"])
    bpy.context.scene.frame_set(48)
    bpy.context.view_layer.update()
    assert tree.evaluated_get(bpy.context.evaluated_depsgraph_get()) is not None
    assert tree.animation_data.drivers[0].driver.expression == "frame / 24" and "Time" in node.inputs


@pytest.mark.parametrize(
    "given, says",
    [
        ({"mode": "blob"}, "没有 blob"),
        ({"kind": "twirl", "objects": "Coat", "into": "Base Color"}, "不能当蒙版"),
        ({"objects": "Coat", "into": "Base Color"}, "没有卡通材质"),
        ({"into": "Base Color"}, "objects"),
        ({"objects": "Coat", "remove": True}, "into"),
    ],
)
def test_what_cannot_be_done_is_said(enabled, given, says):
    _ball("Coat")
    from mrelay.core.ops import REGISTRY

    groups = len(bpy.data.node_groups)
    result = REGISTRY.invoke("lookdev.toon_tool", given, bpy.context, actor="human")
    assert not result.ok and says in result.message
    assert len(bpy.data.node_groups) == groups
