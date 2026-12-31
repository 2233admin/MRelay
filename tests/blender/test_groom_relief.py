"""`groom.groove` and `groom.layer`: valleys inside a lock, and hair lying on hair."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
from test_groom_author import call, ok  # noqa: E402

empty, head = test_groom_author.empty, test_groom_author.head
WIDE, TALL = 25, 30


def sheet(name, out, wide=0.8, bulge=0.0, columns=WIDE):
    """A sheet in front of the face, in head units turned back into the scene. `out`: how far in front."""
    from mrelay.character.groom import author, live

    author._place(bpy.context)
    where = live.frame(bpy.context.scene, [])
    x, z = np.meshgrid(np.linspace(-wide, wide, columns), np.linspace(0.6, -0.6, TALL))
    y = -out - bulge * (1 - (x / wide) ** 2)
    p = np.stack([x, y, z], -1).reshape(-1, 3)
    p = (p + 0.0) / where.scale + where.middle
    faces = [
        (r * columns + c, (r + 1) * columns + c, (r + 1) * columns + c + 1, r * columns + c + 1)
        for r in range(TALL - 1)
        for c in range(columns - 1)
    ]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(p.tolist(), [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def units(obj):
    from mrelay.character.groom import live, store

    where = live.frame(bpy.context.scene, [])
    return (store.world(obj)[0] - where.middle) * where.scale


@pytest.fixture
def front(enabled, empty, head):
    from mrelay.character.groom import author, views

    view = views.View(0.0, 500, 500, 100)
    bpy.context.scene[author.VIEWS] = views.dump({"front": view})
    return view


def test_a_valley_deepens_towards_the_fork_and_leaves_the_rest(front):
    obj = sheet("片", 2)
    was = units(obj)
    line = {"view": "front", "points": [[500, 445], [500, 555]], "wide": 15, "deep": 10}
    ok("groom.groove", object="片", lines=json.dumps([line]))
    sunk = (units(obj) - was)[:, 1].reshape(TALL, WIDE)
    middle = sunk[:, WIDE // 2]
    assert middle[-1] == pytest.approx(0.1, abs=0.01)
    assert middle[1] < 0.02 and (np.diff(middle) > -1e-4).all()
    assert np.abs(sunk[:, :8]).max() < 1e-5


def test_a_sheet_with_too_few_points_is_refused_untouched(front):
    obj = sheet("片", 2, columns=4)
    was = units(obj)
    line = {"view": "front", "points": [[500, 445], [500, 555]], "wide": 6, "deep": 10}
    said = call("groom.groove", object="片", lines=json.dumps([line]))
    assert not said.ok and "加密" in said.message
    assert "70%" in said.message and "半宽至少" in said.message
    assert np.allclose(units(obj), was)


def test_a_groove_on_the_net_needs_no_drawing_and_stops_at_its_end(head):
    from mrelay.character.groom import block

    ok("groom.cap", fit=False, look=False)
    obj = bpy.context.scene.objects["Hair.罩子"]
    net = block.Net.load(obj[block.KEY])
    was = units(obj)
    line = dict(lock=net.names[0], column=-1, rows=[1, 3], wide=0.1, deep=0.04)
    ok("groom.groove", object=obj.name, lines=json.dumps([line, line]))
    distance = np.linalg.norm(units(obj) - was, axis=1)
    path = distance[net.lines[0][-1]]
    assert path[1] < 1e-5 < path[2] < path[3]
    assert path[3] == pytest.approx(0.04, abs=1e-5)
    assert path[-1] < 1e-5 and distance.max() < 0.041


def test_a_bad_column_leaves_even_the_valid_groove_unapplied(head):
    from mrelay.character.groom import block

    ok("groom.cap", fit=False, look=False)
    obj = bpy.context.scene.objects["Hair.罩子"]
    net = block.Net.load(obj[block.KEY])
    was = units(obj)
    line = dict(lock=net.names[0], column=0, rows=[1, 3], wide=0.1, deep=0.04)
    for bad in (dict(rows=[3, 1]), dict(column=75), dict(view="back"), dict(start=2), dict(deep=-1)):
        said = call("groom.groove", object=obj.name, lines=json.dumps([line, line | bad]))
        assert not said.ok and next(iter(bad)) in said.message
        assert np.array_equal(units(obj), was)


@pytest.mark.parametrize("deep", [0.05, 0.3])
def test_the_upper_piece_comes_out_and_its_outline_stays(front, deep):
    low, top = sheet("里", 2, bulge=0.3), sheet("外", 2 + 0.3 - deep, wide=0.5)
    was, under = units(top), units(low)
    told = ok("groom.layer", order="里,外", keep="front", gap=0.03)
    now = units(top)
    assert np.allclose(now[:, [0, 2]], was[:, [0, 2]], atol=1e-4)
    assert np.allclose(units(low), under)
    row = told.outputs["pieces"][0]
    assert row["before"] > 0.2 and row["after"] == 0
    x = now[:, 0]
    assert (-now[:, 1] - (2 + 0.3 * (1 - (x / 0.8) ** 2))).min() > 0.02


def test_what_already_lies_apart_is_not_touched(front):
    sheet("里", 2)
    top = sheet("外", 2.2)
    was = units(top)
    ok("groom.layer", order='["里", "外"]', keep="front", gap=0.03)
    assert np.allclose(units(top), was, atol=1e-5)


def test_the_roots_may_stay_under(front):
    sheet("里", 2, bulge=0.3)
    top = sheet("外", 2.1, wide=0.4)
    was = units(top)
    ok("groom.layer", order="里,外", keep="front", tuck=0.4)
    moved = (was - units(top))[:, 1].reshape(TALL, WIDE)
    assert moved[0].max() < 0.01 and moved[-1].max() > 0.15
