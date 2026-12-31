"""The inner layer, and what `groom.steps` sees of layers and loose strands."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_block  # noqa: E402
from test_groom_author import call, ok  # noqa: E402

empty, head, cap = test_groom_block.empty, test_groom_block.head, test_groom_block.cap
folder = test_groom_block.folder


def _layers():
    return ok("groom.steps").outputs["layers"]


def test_the_inner_layer_hangs_whole_under_the_cut_one_and_is_replaced_when_run_again(cap):
    from mrelay.character.groom import block, live, under

    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.5, "后右|后中右": 0.5}), look=False)
    ok("groom.finish", denser=1, thick=0.06, look=False)
    before = _layers()
    first = ok("groom.under", look=False).outputs
    mine = [o for o in live.hair(bpy.context.scene) if under.MARK in o]
    assert [o.name for o in mine] == [first["object"]]
    _, where = live.place(bpy.context.scene)
    net = block._read(mine[0], where)
    assert all(net.joined(i)[1] == net.lines[i].shape[1] - 1 for i in range(len(net.lines) - 1))
    after = _layers()
    assert (
        after["single_behind"] < before["single_behind"] - 0.1
    )  # in a slit of the outer one it is seen alone
    skin = block._skin(block._start(bpy.context)[0])
    deep = []
    for p in net.points:
        for near, normal, *_ in (t.find_nearest(p.tolist()) for t in skin):
            deep.append(float((np.array(near) - p) @ np.array(normal)))
    assert np.quantile(deep, 0.98) < 0.01 and max(deep) < 0.05  # it stays out of the skin
    ok("groom.under", long=0.6, look=False)
    assert len([o for o in live.hair(bpy.context.scene) if under.MARK in o]) == 1


def test_the_inner_layer_needs_an_outer_one(head):
    said = call("groom.under")
    assert not said.ok and "groom." in said.message


def _slab(side, out, wide, low=-1.5, high=1.0):
    """A closed box standing `out` in front of the axis at `side` degrees."""
    from mrelay.character.groom import store

    a = np.radians(side)
    away, across = np.array([np.sin(a), -np.cos(a), 0]), np.array([np.cos(a), np.sin(a), 0])
    p = [
        store.MIDDLE + away * (out + d) + across * w + np.array([0, 0, z])
        for d in (0, 0.05)
        for w, z in ((-wide, low), (wide, low), (wide, high), (-wide, high))
    ]
    faces = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return p, faces, [0] * 6


def test_an_inner_lock_in_front_is_told_and_one_behind_is_not():
    from mrelay.character.groom import strata

    for out, poking in ((1.7, False), (2.1, True)):
        locks = strata.Locks()
        locks.add("外", ["甲"], *_slab(180, 1.9, 0.6))
        locks.add("里", ["里甲"], *_slab(180, out, 0.6), under=True)
        assert bool(strata.layers(locks.done(), [])["poke"]) is poking


def test_a_gap_between_locks_over_skin_is_a_hole_and_a_lining_closes_it():
    from mathutils.bvhtree import BVHTree

    from mrelay.character.groom import strata

    skin = [BVHTree.FromPolygons([tuple(v) for v in _slab(180, 1.0, 3)[0]], _slab(180, 1.0, 3)[1])]

    def holes(lining):
        locks = strata.Locks()
        for n, side in enumerate((152, 208)):
            locks.add("外", [f"束{n}"], *_slab(side, 1.9, 0.62))
        locks.add("外", ["底"], *_slab(180, 1.9, 0.9, -1.5, -0.7))
        if lining:
            locks.add("里", ["里"], *_slab(180, 1.5, 1.2), under=True)
        return strata.layers(locks.done(), skin)["holes"]

    assert holes(False) and not holes(True)


def _strand(line, wide=0.05):
    across = np.array([1.0, 0, 0]) * np.linspace(1, 0.05, len(line))[:, None] * wide
    return np.stack([line - across, line + np.array([0, -0.02, 0]), line + across], 1)


def test_a_loose_strand_is_told_for_a_hook_and_a_blunt_end_and_a_good_one_is_not():
    from mrelay.character.groom import strata

    locks = strata.Locks()
    locks.add("别处", ["远"], *_slab(0, 5, 0.1))
    locks.done()
    t = np.linspace(0, 1, 16)
    good = np.stack([0.1 * t**2, 0 * t - 2, -t], 1)
    assert strata.strand(locks, 9, _strand(good), 0.5, []) == []
    hooked = good.copy()
    hooked[0] += (0, 0, -0.1)
    assert any("倒钩" in w for w in strata.strand(locks, 9, _strand(hooked), 0.5, []))
    half = np.array([0.05, 0, 0])
    blunt = np.stack([good - half, good + np.array([0, -0.02, 0]), good + half], 1)
    assert any("钝" in w for w in strata.strand(locks, 9, blunt, 0.5, []))
    assert any("太粗" in w for w in strata.strand(locks, 9, _strand(good), 0.1, []))


@pytest.mark.parametrize("turned", (False, True))
def test_a_strand_leaves_its_opening_without_a_hook_whichever_way_its_rows_are_wound(turned):
    from mrelay.character.groom import sprout, strata
    from mrelay.character.groom.guide import tree_of

    def ring(c, wide, high):
        up = np.array([0, -high, 0])
        side = np.array([wide, 0, 0])
        return np.array([c - side + up, c + 2 * up, c + side + up, c + side - up, c - 2 * up, c - side - up])

    down = np.linspace(0.05, 1, 14)
    rows = np.array([ring(np.array([0.5 * d, -0.1 - 0.2 * d, -d]), 0.05 * (1.02 - d), 0.01) for d in down])
    if turned:
        rows = rows[:, [2, 1, 0, 5, 4, 3]]
    sheet = tree_of([(-1, 0, -2), (1, 0, -2), (1, 0, 1), (-1, 0, 1)], [(0, 1, 2, 3)])
    mouth = ring(np.zeros(3), 0.05, 0.015)
    made = sprout._rooted(mouth, rows, down, np.array([0, 0, -1.0]), np.array([0, -1.0, 0]), sheet)
    whole = np.concatenate([mouth[None], made])[:, :3]
    locks = strata.Locks()
    locks.add("别处", ["远"], *_slab(0, 5, 0.1))
    wrong = strata.strand(locks.done(), 9, whole, None, [])
    assert not [w for w in wrong if "倒钩" in w or "折" in w or "翻" in w]
    assert np.allclose(np.sort(made[-1], axis=0), np.sort(rows[-1], axis=0))
