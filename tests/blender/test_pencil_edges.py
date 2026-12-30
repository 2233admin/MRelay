"""The switches of the manual's Line Set › Edge that test_pencil.py leaves out."""

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from test_pencil import _bare, _camera, _cube, _kinds, _paint, _run, _strokes  # noqa: E402

RIMS = {"outline": 2.0, "inner": 2.0}


@pytest.fixture(autouse=True)
def empty(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    _camera()


def _long(kind, **params):
    """How long the lines of a kind are in the picture, those behind something included."""
    _run("lookdev.pencil_lines", **_bare(**params))
    found = [p[:, [0, 2]] for side in (False, True) for k, p, *_ in _strokes(hidden=side) if k == kind]
    return sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in found)


def _flag(obj, name, edges):
    """Says of every edge whether it is one of `edges`."""
    mesh = obj.data
    values = [k in edges for k in range(len(mesh.edges))]
    mesh.attributes.new(name, "BOOLEAN", "EDGE").data.foreach_set("value", values)
    mesh.update()


@pytest.mark.parametrize("how", [{"merge": True}, {"groups": "一组"}])
def test_objects_that_belong_together_have_one_outline(how):
    group = bpy.data.collections.new("一组")
    bpy.context.scene.collection.children.link(group)
    for name, at in (("Left", (-0.3, 0, 0)), ("Right", (0.4, 0.3, 0.2))):
        group.objects.link(_cube(name, at, 1.0))
    assert _long("inner", **RIMS) == 0  # each has its own outline, also where it lies on the other
    alone = _long("outline", **RIMS)
    assert _long("inner", **RIMS, **how) > 0.1
    assert _long("outline", **RIMS, **how) < alone - 0.1


def test_objects_outside_the_collection_keep_their_outline():
    bpy.context.scene.collection.children.link(bpy.data.collections.new("空的"))
    _cube("Left", (-0.3, 0, 0), 1.0)
    _cube("Right", (0.4, 0.3, 0.2), 1.0)
    assert _long("inner", **RIMS, groups="空的") == 0


def test_the_rim_of_a_sheet_need_not_be_an_inner_line():
    _cube("Back", (0, 1.5, 0), 2.0)
    bpy.ops.mesh.primitive_plane_add(size=0.6, location=(0, -1.5, 0), rotation=(1.3, 0, 0.3))
    _paint(bpy.context.object, "Sheet", (0.5, 0.5, 0.5, 1))
    assert _long("inner", **RIMS, merge=True) == pytest.approx(2.35, abs=0.15)  # all round the sheet
    outline = _long("outline", **RIMS, merge=True)
    assert _long("inner", **RIMS, merge=True, open_inner=False) == 0
    assert _long("outline", **RIMS, merge=True, open_inner=False) == pytest.approx(outline, rel=0.01)


def test_marked_edges_are_drawn_and_no_others():
    box = _cube("Box", size=1.0)
    assert _long("marked", marked=2.0, hidden=1.0) == 0
    _flag(box, "freestyle_edge", range(12))
    every = _long("marked", marked=2.0, hidden=1.0)
    box.data.attributes.remove(box.data.attributes["freestyle_edge"])
    _flag(box, "freestyle_edge", range(6))
    some = _long("marked", marked=2.0, hidden=1.0)
    assert _kinds() == {"marked"} and 0.3 * every < some < 0.8 * every


def test_a_mesh_can_say_which_edges_make_its_wireframe():
    box = _cube("Box", size=1.0)
    every = _long("wire", wire=2.0, hidden=1.0)
    _flag(box, "pencil_wire_edge", range(6))
    some = _long("wire", wire=2.0, hidden=1.0)
    assert _kinds() == {"wire"} and 0.3 * every < some < 0.8 * every
    box.data.attributes.remove(box.data.attributes["pencil_wire_edge"])
    _flag(box, "pencil_wire_edge", ())
    assert _long("wire", wire=2.0, hidden=1.0) == 0
