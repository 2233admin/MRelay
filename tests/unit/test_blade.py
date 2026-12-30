from collections import Counter
from itertools import pairwise

import numpy as np
import pytest

from mrelay.character import blade

CENTER = [0.0, 0.3, 5.6]
ROOT = [0.0, -0.4, 6.5]


def some(rng, **more):
    low, high = blade.LOW, blade.HIGH
    drawn = {}
    for key, count in blade.KEYS.items():
        a, b = (np.broadcast_to(np.array(x[key], float), count) for x in (low, high))
        q = rng.uniform(a, b)
        drawn[key] = q.tolist() if count > 1 else float(q[0])
    tip = [rng.uniform(-0.9, 0.9), rng.uniform(-1.2, -0.6), rng.uniform(4.6, 5.4)]
    return {"name": "x", "tip": tip} | drawn | {"wide": float(rng.uniform(0.05, 0.6))} | more


def fringe(*tips, **more):
    blades = [{"name": str(k), "tip": [x, -0.9, 5.2], "wide": 0.5} | more for k, x in enumerate(tips)]
    return {"root": ROOT, "blades": blades, "notches": [1.0] * (len(tips) - 1)}


def test_no_numbers_can_write_an_s():
    rng = np.random.default_rng(3)
    for _ in range(40):
        line = blade.middle(ROOT, some(rng), CENTER)
        assert line[0] == pytest.approx(ROOT) and np.linalg.norm(line[-1]) > 0
        for _ in range(5):  # from wherever one looks
            a, b = np.linalg.qr(rng.normal(size=(3, 2)))[0].T
            way = np.diff(np.stack([line @ a, line @ b], 1), axis=0)
            turn = way[:-1, 0] * way[1:, 1] - way[:-1, 1] * way[1:, 0]
            assert turn.max() < 1e-9 or turn.min() > -1e-9


def test_the_lock_lands_on_its_point_and_runs_out_thin():
    told = {"name": "x", "tip": [0.4, -0.9, 5.1]} | blade.USUAL
    leaf = blade.Leaf(ROOT, told, CENTER)
    assert leaf.line[-1] == pytest.approx(told["tip"], abs=1e-6)
    wide = blade.width(told, np.linspace(0, 1, 200))
    way = np.sign(np.round(np.diff(wide), 9))
    assert sum(a != b for a, b in pairwise(way[way != 0])) == 1  # wider once, narrower once
    assert blade.width(told, 0.95) < 0.2 * told["wide"]  # a petal would still have a third


def test_the_sides_of_a_point_cannot_make_an_s_either():
    rng = np.random.default_rng(5)
    for _ in range(30):
        told = [some(rng, name=str(k), tip=[x, -0.9, 5.1]) for k, x in enumerate((-0.3, 0.1))]
        cut = float(rng.uniform(0.5, 1.0))
        lines = blade.build({"root": ROOT, "blades": told, "notches": [cut]}, CENTER, loops=2)[5]
        for k, side in ((0, 1), (1, 0)):  # the two that come from the notch
            middle = lines[k][2]
            flat = np.linalg.svd(middle - middle.mean(0))[2][
                :2
            ].T  # seen square to the plane the lock bends in
            line = lines[k][side] @ flat
            far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            way = np.diff(line[far > cut * 1.1], axis=0)
            turn = way[:-1, 0] * way[1:, 1] - way[:-1, 1] * way[1:, 0]
            assert min(turn.max(initial=0), -turn.min(initial=0)) <= 0.03 * np.abs(turn).max()


def test_below_the_notch_a_side_closes_in_on_the_middle_line_evenly():
    leaf = blade.Leaf(ROOT, {"tip": [0.4, -0.9, 5.1]} | blade.USUAL, CENTER)
    spot = leaf.at(1.0, 0.5) + np.array([0.05, 0.02, 0])
    t = np.linspace(0.5, 1, 6)
    side = blade.tooth(leaf.line, 0.5, spot, t)
    assert side[0] == pytest.approx(spot)
    off = np.linalg.norm(side - leaf._row(leaf.line, t), axis=1)
    assert off == pytest.approx(off[0] * np.linspace(1, 0, 6), abs=blade.POINT)


def test_what_would_look_wrong_is_refused():
    for bad in (
        {"bend": [-5] + [10] * 6},
        {"tilt": [0, 80]},
        {"peak": 0.9},
        {"bend": [10, 10]},
        {"colour": 1},
    ):
        with pytest.raises(ValueError):
            blade.read(fringe(0.2, **bad))


def test_one_closed_mesh_and_more_lines_are_on_the_same_form():
    low, faces, *_ = blade.build(fringe(-0.5, 0.0, 0.5), CENTER, loops=1)
    used = Counter(tuple(sorted(e)) for f in faces for e in pairwise((*f, f[0])))
    assert set(used.values()) == {2}
    fine, more, *_ = blade.build(fringe(-0.5, 0.0, 0.5), CENTER, loops=2)
    assert len(more) > 2 * len(faces)
    far = np.linalg.norm(low[:, None] - fine[None], axis=2).min(1)
    assert far.max() < 0.06  # no farther than half a face: nothing bulges out or sinks in


def test_a_twin_is_the_mirror_image():
    rng = np.random.default_rng(1)
    one = {
        "root": [0.02, -0.4, 6.5],
        "axis": 0.02,
        "blades": [some(rng, name="左a"), some(rng, name="左b")],
        "notches": [0.9],
    }
    two = one | {"mirror": True, "rename": ["左", "右"]}
    a, *_ = blade.build(one, CENTER)
    b, _, _, _, told, _ = blade.build(two, CENTER)
    assert told["groups"] == ["右b", "右a"]
    back = b * [-1, 1, 1] + [0.04, 0, 0]
    assert np.linalg.norm(a[:, None] - back[None], axis=2).min(1).max() < 1e-6


def test_a_twin_may_have_a_point_of_its_own():
    told = {"root": ROOT, "blades": [{"name": "a", "tip": [0.5, -0.9, 5.2], "roll": 20}], "notches": []}
    twin = told | {"mirror": True, "but": {"a": {"tip": [-0.6, -0.9, 5.0]}}}
    assert blade.read(twin)[1][0]["tip"] == [-0.6, -0.9, 5.0]
    assert blade.read(twin)[1][0]["roll"] == -20
    with pytest.raises(ValueError):
        blade.read(told | {"mirror": True, "but": {"b": {}}})


def test_locks_that_lie_over_each_other_do_not_fold_the_skin():
    verts, faces, _, owner, *_ = blade.build(fringe(-0.15, 0.0, 0.1, 0.25, wide=0.8), CENTER, loops=1)
    skin = np.array(faces[: len(owner)])
    p = verts[skin]
    up = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    out = p.mean(1) - CENTER
    sizes = np.linalg.norm(up, axis=1) * np.linalg.norm(out, axis=1)
    facing = (up * out).sum(1) / np.maximum(sizes, 1e-12)
    wide = np.linalg.norm(up, axis=1) > 1e-4
    assert (np.sign(facing[wide]) == np.sign(np.median(facing))).mean() > 0.97


def test_a_point_may_swing_to_one_side_like_a_sabre():
    line = np.linspace([0, 0, 2.0], [0, 0, 0], 49)
    t, spot = np.linspace(0.5, 1, 60), np.array([0.4, 0, 1.0])
    for hollow in (-0.4, 0.4):
        side = blade.tooth(line, 0.5, spot, t, hollow)
        turn = np.diff(np.diff(side[:, 0]))[:-3]
        assert (turn * np.sign(hollow) >= -1e-9).all() and np.abs(turn).max() > 1e-5
        assert side[0] == pytest.approx(spot, abs=1e-6)
    straight = blade.tooth(line, 0.5, spot, t)
    assert np.abs(np.diff(np.diff(straight[:, 0]))[:-3]).max() < 1e-9


def test_a_sabre_gives_in_where_its_middle_bends_the_other_way():
    z = np.linspace(2, 0, 49)
    for bow in (-0.2, 0.2):
        line = np.stack([bow * np.sin(np.pi * z / 2), 0 * z, z], 1)
        for hollow in (-0.4, 0.4):
            side = blade.tooth(
                line, 0.5, blade._step(line, 0.5) + np.array([0.3, 0, 0]), np.linspace(0.5, 1, 40), hollow
            )
            way = np.diff(side[:-2, [0, 2]], axis=0)
            turn = way[:-1, 0] * way[1:, 1] - way[:-1, 1] * way[1:, 0]
            assert min(turn.max(initial=0), -turn.min(initial=0)) <= 0.05 * np.abs(turn).max()


def test_a_seam_is_no_pleat_where_the_locks_rise_from_the_root(monkeypatch):
    told = {"bend": [60, 30, 10, 5, 5, 5, 5], "wide": 0.5}
    sheet = fringe(-0.5, 0.0, 0.5, **told)
    now = max(blade.pleats(sheet, CENTER).values())
    monkeypatch.setattr(
        blade, "plain", lambda seam, one, two: blade.SEAM @ seam
    )  # as it was: across the corner
    before = max(blade.pleats(sheet, CENTER).values())
    assert now < 0.015 < before
