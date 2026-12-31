"""The same sewn vertices and the same depth order from several drawings."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_block as block  # noqa: E402
from test_groom_author import call, ok  # noqa: E402

empty, head, folder, cap = block.empty, block.head, block.folder, block.cap


def grid():
    from mrelay.character.groom import store

    x, z = np.mgrid[-1:2, 1:-2:-1]
    return store.MIDDLE + 0.2 * np.stack([x, x * 0, z], -1).reshape(-1, 3), np.arange(9).reshape(3, 3)


def test_two_views_share_a_seam_and_disagree_in_height():
    from mrelay.character.groom import outline, views

    p, q = grid()
    front, side = views.View(0, 50, 50, 100), views.View(90, 80, 60, 100)
    targets = [
        (front, q[1], front.pixels(p[q[1]]) + np.array([6, -8]), 40),
        (side, q[1], side.pixels(p[q[1]]) + np.array([-6, 8]), 40),
    ]
    after = outline._solve(p, [q[:2], q[1:]], targets, [])
    assert np.allclose((after - p)[q[1]], [0.06, -0.06, 0], atol=0.003)
    assert np.all((after - p)[q[0], 0] > 0)
    assert np.all((after - p)[q[2], 1] < 0)


def test_order_is_one_sided_and_both_sheets_can_move():
    from mrelay.character.groom import outline, relief, views

    p, q = grid()
    tri = relief._triangles([[i, i + 1, i + 4, i + 3] for i in (0, 1, 3, 4)])
    front = views.View().eye
    layers = [(tri, tri + 9, front, 0.08, 0.4)]

    def fit(distance):
        both = np.vstack([p, p - distance * front])
        return outline._solve(both, [q, q + 9], [], layers) - both

    moved = fit(-0.04) @ front
    assert moved[4] > 0.055 and moved[13] < -0.055
    assert np.allclose(fit(0.23), 0, atol=1e-6)


def test_short_gaps_are_located_on_the_drawing_even_when_the_order_is_reversed():
    from mrelay.character.groom import outline, relief, views

    p, _ = grid()
    tri = relief._triangles([[i, i + 1, i + 4, i + 3] for i in (0, 1, 3, 4)])
    view = views.View(0, 71, 43, 100)
    below = p - 0.2 * view.eye
    below[4] = p[4] + 0.04 * view.eye
    order = dict(view="front", over=["面"], under=["里"], gap=0.08)
    layers = [(tri, tri + 9, view.eye, order["gap"], 0.4)]
    out = outline._spacing(np.vstack([p, below]), layers, [order], {"front": view})
    assert out["contacts"] > out["short"] > 0
    assert out["worst_gap"] == pytest.approx(0.12)
    layer = out["layers"][0]
    assert layer["view"] == "front" and layer["over"] == ["面"] and layer["under"] == ["里"]
    assert len(layer["places"]) == out["short"]
    for place in layer["places"]:
        assert place["at"] == [71, 43] and place["actual"] == pytest.approx(-0.04)


def test_two_objects_share_one_fit_and_one_depth_order(head, folder):
    from mrelay.character.groom import author, views
    from mrelay.character.groom.block import KEY, WHOLE, Net

    block.calibrated(folder)
    scene = bpy.context.scene
    seen = views.load(scene[author.VIEWS])[0]
    lines = []

    def middle(name):
        net = Net.load(scene.objects[name][KEY])
        return net.points[net.lines[net.at(name + "刘海中")][1, 2:5]]

    for name, view in (("外", "front"), ("里", "right")):
        locks = json.dumps({name + k: v for k, v in WHOLE.items()})
        ok("groom.cap", name=name, locks=locks, fit=False, loose=0.25, look=False)
        goal = seen[view].pixels(middle(name)) + np.array([6, 0])
        lines.append(
            dict(object=name, view=view, lock=name + "刘海中", column=1, row=2, points=goal.tolist())
        )
    assert np.allclose(middle("外"), middle("里"))
    order = dict(view="front", over=["外", "外刘海中"], under=["里", "里刘海中"], gap=0.08)
    out = ok("groom.outline", lines=json.dumps(lines), layers=json.dumps([order])).outputs
    assert out["contacts"] > 0
    assert out["layers"][0]["contacts"] == out["contacts"]
    assert len(out["layers"][0]["places"]) == out["short"]
    assert set(out["views"]) == {"front", "right"}
    for report in out["views"].values():
        assert report["after"] < report["before"]
    assert np.min((middle("外") - middle("里")) @ seen["front"].eye) > 0.04


def test_fitting_a_cap_reports_the_actual_sewn_edge_and_checks_inputs_before_writing(cap):
    from mrelay.character.groom import author, views

    scene = bpy.context.scene
    view = views.load(scene[author.VIEWS])[0]["front"]
    old = block.net()
    q = old.lines[old.at("刘海中")][0]
    asked = view.pixels(old.points[q]) + np.array([9, 0])
    line = dict(object=cap.name, lock="刘海中", column=0, view="front", points=asked.tolist())

    def fit(**over):
        return call("groom.outline", lines=json.dumps([line | over]))

    scene.mrelay_groom.held = '["front"]'
    assert not fit().ok
    scene.mrelay_groom.held = ""
    for bad in [dict(column=100), dict(row=1), dict(weight=-1), dict(points=[[0]]), dict(lock="无")]:
        assert not fit(**bad).ok
    same = json.dumps([dict(over=[cap.name], under=[cap.name], view="front", gap=0.05)])
    assert not call("groom.outline", lines=json.dumps([line]), layers=same).ok
    assert np.array_equal(old.points, block.net().points)
    report = ok("groom.outline", lines=json.dumps([line])).outputs["views"]["front"]
    gap = np.linalg.norm(view.pixels(block.net().points[q]) - asked, axis=1)
    assert report["n"] == len(q) and report["before"] == pytest.approx(9, abs=0.01)
    assert report["after"] == pytest.approx(gap.mean(), abs=0.015)
    assert report["worst"] == pytest.approx(gap.max(), abs=0.015)
    assert report["row"] == gap.argmax()
    assert report["after"] < report["before"]
    ok("groom.finish", thick=0.04, look=False)
    assert not fit().ok


def test_projecting_a_column_gives_ready_to_edit_pixels_and_leaves_the_sheet_alone(cap):
    from mrelay.character.groom import author, views

    scene = bpy.context.scene
    before = block.net()
    view = views.load(scene[author.VIEWS])[0]["right"]
    column = dict(object=cap.name, lock="刘海中", view="right", column=-1, row=2)
    args = dict(lines=json.dumps([column]), project=True)
    scene.mrelay_groom.held = '["right"]'
    assert not call("groom.outline", **args).ok
    scene.mrelay_groom.held = ""
    (line,) = ok("groom.outline", **args).outputs["lines"]
    assert np.array_equal(before.points, block.net().points)
    ids = before.lines[before.at("刘海中")][-1, 2:]
    assert line == column | {"points": view.pixels(before.points[ids]).round(2).tolist()}
    result = ok("groom.outline", lines=json.dumps([line]))
    assert result.outputs["views"]["right"]["before"] == 0
