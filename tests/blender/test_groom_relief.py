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


def test_a_seam_valley_follows_the_shared_edge_once_and_fades_out_at_the_cut():
    from mrelay.character.groom import block, relief

    q = np.arange(9 * 13).reshape(9, 13)
    p = np.array([[x, 0, -r] for x in range(9) for r in range(13)], float)
    net = block.Net(["带"], [q], p)
    net.fork(0, ["甲", "乙"], 10)
    before = net.points.copy()
    result = relief.seam_valleys(net, [0, 1], 0.75, 0.06)
    delta = net.points - before
    assert result["seams"] == [["甲", "乙"]]
    assert result["most"] == pytest.approx(0.06)
    left, right = net.lines
    np.testing.assert_allclose(delta[left[::-1]], delta[right])
    np.testing.assert_array_equal(delta[left[:, 10:]], 0)
    np.testing.assert_array_equal(delta[left[:2]], 0)
    assert np.all(np.diff(delta[left[-1, :9], 1]) > 0)
    assert 0 < delta[left[-2, 8], 1] < delta[left[-1, 8], 1] == pytest.approx(0.06)


def test_seams_on_a_hood_need_no_view_from_behind_and_validate_before_writing(front):
    from mrelay.character.groom import block

    ok("groom.cap", fit=False, look=False)
    obj = test_groom_author.hair_of("罩子")
    was = obj[block.KEY]
    spec = {"locks": ["后中右", "后中左"], "depth": 0.05}
    assert "seams" in call("groom.groove", object=obj.name).message
    for bad in ({"width": 2}, {"locks": ["后中右"]}, {"depth": -1}, {"locks": ["无"]}):
        assert not call("groom.groove", object=obj.name, seams=json.dumps(spec | bad)).ok
    assert not call("groom.groove", object=obj.name, seams=json.dumps(spec), lines="[]").ok
    assert obj[block.KEY] == was
    result = ok("groom.groove", object=obj.name, seams=json.dumps(spec))
    assert result.outputs["seams"] == [spec["locks"]]
    assert 0 < result.outputs["most"] <= 0.05
    assert obj[block.KEY] != was
    ok("groom.finish", thick=0.04, look=False)
    assert not call("groom.groove", object=obj.name, seams=json.dumps(spec)).ok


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


def test_drape_clears_a_support_inside_a_face_and_keeps_the_fork():
    from mrelay.character.groom import block, relief, views
    from mrelay.character.groom.guide import tree_of

    q = np.arange(25).reshape(5, 5)
    p = np.array([[x, 0, -r] for x in range(5) for r in range(5)], float)
    net = block.Net(["带"], [q], p)
    net.fork(0, ["甲", "乙"], 2)
    before = net.points.copy()
    pad = tree_of(
        [[x, -0.2, z] for x, z in [(1.4, -1.4), (1.6, -1.4), (1.6, -1.6), (1.4, -1.6)]], [[0, 1, 2, 3]]
    )
    info = relief.settle(net, [0, 1], [pad], views.View().eye, 0.04, 0.5)
    fixed = [i for g in net.lines for i in (*g[:, 0], *g[:, -1])] + [net.lines[0][-1, 2]]
    np.testing.assert_array_equal(before[fixed], net.points[fixed])
    np.testing.assert_array_equal(before[:, [0, 2]], net.points[:, [0, 2]])
    assert -net.points[net.lines[0][1:, 1:3], 1].mean() >= 0.24 - 1e-5
    assert info["short"] == 0
    assert np.abs(net.points - before).max() <= 0.5


def test_drape_reports_an_edge_when_the_gap_would_take_it_past_the_limit():
    from mrelay.character.groom import block, relief, views
    from mrelay.character.groom.guide import tree_of

    q = np.arange(8).reshape(2, 4)
    p = np.array([[x, 0, -r] for x in range(2) for r in range(4)], float)
    net = block.Net(["带"], [q], p)
    pad = tree_of(
        [[x, -0.19, z] for x, z in [(0.4, -0.9), (0.6, -0.9), (0.6, -1.1), (0.4, -1.1)]], [[0, 1, 2, 3]]
    )
    info = relief.settle(net, [0], [pad], views.View().eye, gap=0.06, most=0.2)
    assert info["short"] == 1 and info["fixed"] is False
    assert info["missing"] == pytest.approx(0.05, abs=1e-6)
    np.testing.assert_allclose(info["point"], [0.5, -0.2, -1])
    assert info["outward"] == pytest.approx(0.2)


@pytest.mark.parametrize("reverse", [False, True])
def test_drape_pulls_in_and_pushes_out_against_a_lock_on_the_same_sheet(front, reverse):
    from mrelay.character.groom import author, block, views

    scene = bpy.context.scene
    scene[author.VIEWS] = views.dump({"front": front, "side": views.View(90, 500, 500, 100)})

    def strip(width, depths, rows=range(450, 551, 20)):
        return {
            "body": [[500 - width, d, y, 500 + width, d, y] for d, y in zip(depths, rows, strict=True)],
            "columns": 3,
            "bow": [0] * 6,
        }

    depths = [242, 215, 265, 215, 265, 242]
    if reverse:
        # Leave the root on the wrong side. A pinned row cannot clear the support.
        depths[1:] = [500 - d for d in depths[1:]]
    locks = {"下": strip(40, [250] * 6, range(440, 561, 24)), "上": strip(30, depths)}
    spec = {"views": ["front", "side"], "protect": "front", "locks": locks}
    ok("groom.hood", panels=json.dumps(spec), look=False)
    obj = test_groom_author.hair_of("罩子")
    before = block.Net.load(obj[block.KEY])
    for bad in ({"locks": ["上"], "on": ["上"]}, {"locks": ["无"]}, {"locks": "上"}):
        assert not call("groom.layer", order=obj.name, keep="front", drape=json.dumps(bad)).ok
    drape = json.dumps({"locks": ["上"], "on": ["下"], "reverse": reverse})
    assert "order" in call("groom.layer", order="[[]]", keep="front", drape=drape).message
    assert not call("groom.layer", order=obj.name, drape=drape).ok
    assert before.dump() == obj[block.KEY]
    result = ok(
        "groom.layer",
        order=obj.name,
        keep="front",
        gap=0.06,
        most=0.5,
        drape=drape,
    )
    now = block.Net.load(obj[block.KEY])
    lower, upper = now.lines
    np.testing.assert_array_equal(now.points[lower], before.points[lower])
    np.testing.assert_array_equal(now.points[upper[:, [0, -1]]], before.points[upper[:, [0, -1]]])
    np.testing.assert_array_equal(front.pixels(now.points), front.pixels(before.points))
    depth = (now.points[upper] - now.points[lower]) @ front.eye
    assert min(result.outputs["inward"], result.outputs["outward"]) > 0.1
    if reverse:
        assert (-depth[:, 1:]).min() >= 0.06 - 1e-5
        assert result.outputs["short"] > 0
        assert result.outputs["missing"] == pytest.approx(0.14, abs=1e-5)
        assert result.outputs["fixed"] is True
        x, y = result.outputs["at"]
        assert 470 <= x <= 530 and y == 450
        assert "groom.sight" in result.message
    else:
        assert depth.min() >= 0.06 - 1e-5
        assert result.outputs["short"] == 0
        assert "at" not in result.outputs
    ok("groom.finish", thick=0.04, look=False)
    assert not call("groom.layer", order=obj.name, keep="front", drape=json.dumps({"locks": ["上"]})).ok
