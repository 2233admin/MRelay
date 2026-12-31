"""A lock made from its two edges lies where the edges are, in every picture they were marked in."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from test_groom_author import call, ok  # noqa: E402
from test_groom_views import calibrated  # noqa: E402

empty, head, folder = test_groom_author.empty, test_groom_author.head, test_groom_views.folder


@pytest.fixture
def drawn(head, folder):
    """Three curves in front of the face, two locks between them, as front and side would show them."""
    from mrelay.character.groom import block, store, views

    calibrated(folder)
    made, where, seen = block._start(bpy.context)
    t = np.linspace(0, 1, 12)
    tall = made.top - made.bottom
    curves = {}
    for i, (root, tip) in enumerate(((-0.3, -0.24), (-0.05, -0.1), (0.2, 0.05))):
        x = root + (tip - root) * t**1.5
        y = -np.sqrt(0.52**2 - x**2) - 0.12 * np.sin(np.pi * t) - 0.02 * i  # round the head, as hair lies
        curves[f"边{i}"] = store.MIDDLE + np.c_[x, y, 0.35 - 0.75 * t] * tall
    curves["边0"][-1] = curves["边1"][-1]  # the first lock ends in a point
    edges = {
        n: {v: seen[v].pixels(p).round(2).tolist() for v in ("front", "right")} for n, p in curves.items()
    }
    locks = {"甲": {"left": "边0", "right": "边1"}, "乙": {"left": "边1", "right": "边2"}}
    return curves, edges, locks, tall, (where, seen, store, views)


def make(edges, locks, **more):
    return ok(
        "groom.edges", edges=json.dumps(edges), locks=json.dumps(locks), look=False, **{"reach": 0, **more}
    )


def grids():
    from mrelay.character.groom import block

    net = block._read(bpy.data.objects["Hair.边线"], block._start(bpy.context)[1])
    return {n: net.points[q] for n, q in zip(net.names, net.lines, strict=True)}


def test_edges_seen_twice_are_where_they_are_and_neighbours_share_one(drawn):
    curves, edges, locks, tall, _ = drawn
    said = make(edges, locks)
    made = grids()
    for lock, spec in locks.items():
        for side, key in ((0, "left"), (-1, "right")):
            want = curves[spec[key]]
            row = made[lock][side][1:-1]
            far = np.linalg.norm(row[:, None] - want[None], axis=2)
            along = np.linalg.norm(np.diff(want, axis=0), axis=1).max()
            assert far.min(1).max() < 0.6 * along, (lock, key)
    assert np.abs(made["甲"][-1][2:-2] - made["乙"][0][2:-2]).max() < 0.02 * tall
    assert made["甲"].shape[0] > 3 and np.linalg.norm(made["甲"][-1, -1] - made["甲"][0, -1]) < 0.01 * tall
    assert {r["lock"] for r in said.outputs["widths"]} == {"甲", "乙"}
    assert all(0.8 < r["wide"] < 1.15 for r in said.outputs["widths"] if r["view"] == "front"), said.outputs[
        "widths"
    ]


def test_an_edge_seen_once_takes_its_depth_from_the_ones_beside_it(drawn):
    curves, edges, locks, tall, _ = drawn
    make({**edges, "边1": {"front": edges["边1"]["front"]}}, locks)
    got = grids()["乙"][0][3:-3]
    want = curves["边1"]
    depth = np.interp(-got[:, 2], -want[:, 2], want[:, 1])
    assert np.abs(got[:, 1] - depth).max() < 0.05 * tall


def test_a_lock_that_got_too_thick_is_reported(drawn):
    _, edges, locks, _, (where, seen, store, _) = drawn
    make(edges, locks)
    from mrelay.character.groom import edges as tool

    obj = bpy.data.objects["Hair.边线"]
    x = store.read(obj)
    p = where.into(obj, x[0])
    assert not tool.problems(obj, x, p, seen)
    own = np.unique([v for f, o in zip(x[1], x[5]["face"], strict=False) if o == 1 for v in f])
    fat = p.copy()
    fat[own, 0] = p[own, 0].mean() + 1.8 * (p[own, 0] - p[own, 0].mean())
    found = tool.problems(obj, x, fat, seen)
    assert {r["lock"] for r in found} >= {"乙"} and any("太粗" in r["text"] for r in found)


def test_an_edge_nobody_drew_is_named(drawn):
    edges = drawn[1]
    said = call(
        "groom.edges", edges=json.dumps(edges), locks=json.dumps({"丙": {"left": "边0", "right": "没画"}})
    )
    assert not said.ok and "没画" in said.message


def test_a_picture_of_a_tilted_head_is_calibrated_from_places_on_it(drawn):
    """The close-up of a sheet: the head is turned, nods, leans; a lock marked in it lies where it was."""
    curves, _, _, tall, (where, seen, store, views) = drawn
    real = views.View(-18.5, 310, 240, 90, seen["front"].path, -16.4, 12.2)
    spots = store.MIDDLE + tall * np.array(
        [[0.15, -0.5, 0.02], [-0.15, -0.5, 0.02], [0, -0.6, -0.1], [0, -0.5, -0.4], [0, 0, 0.5]]
    )
    points = [
        [((p - store.MIDDLE) / where.scale + where.middle).tolist(), real.pixels(p).tolist()] for p in spots
    ]
    said = ok("groom.views", path=real.path, views=json.dumps({"特写": {"points": points}}))
    got = said.outputs["views"]["特写"]
    assert abs(got["turn"] + 18.5) < 0.2 and abs(got["nod"] + 16.4) < 0.2 and abs(got["lean"] - 12.2) < 0.2
    # the tilted picture and the level one together give a place, although their heights do not agree
    lines = {"front": seen["right"].pixels(curves["边2"]), "特写": real.pixels(curves["边2"])}
    both = {"front": seen["right"], "特写": real}
    line, (far, _) = views.in_space(None, both, lines)
    gap = np.linalg.norm(line[:, None] - curves["边2"][None], axis=2).min(0)
    assert gap.max() < 0.03 * tall and far < 0.03 * tall
    assert not call("groom.views", path=real.path, views=json.dumps({"特写": {"points": points[:3]}})).ok


def test_the_views_kept_on_the_scene_come_back_tilted():
    from mrelay.character.groom import views

    one = views.View(30, 5, 6, 7, "a.png", 10, -20)
    two = views.load(views.dump({"a": one}))[0]["a"]
    p = np.random.default_rng(0).normal(size=(5, 3))
    assert np.allclose(one.pixels(p), two.pixels(p)) and np.allclose(one.up, two.up)
    assert np.allclose(one.pixels(one.plane(np.array([[1.0, 2], [30, 40]]))), [[1, 2], [30, 40]])
