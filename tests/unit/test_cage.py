from collections import Counter
from itertools import pairwise

import numpy as np
import pytest

from mrelay.character import cage


def place(point, off):
    return np.array([point[0], -off, point[1]])


def spec(a, b, **more):
    """Two locks joined for three rows; `a` and `b` are where they end."""
    top = [{"seams": [[-1, z], [0, z], [1, z]], "off": 0.2, "round": 0.1} for z in (4, 3, 2)]
    return {"top": top, "locks": [{"name": "a", **a}, {"name": "b", **b}], "step": 0.4} | more


def end(x, z=-1, off=0.2, **more):
    return {"to": [x, z], "off": off, **more}


def edges(faces):
    return Counter(tuple(sorted(e)) for f in faces for e in pairwise((*f, f[0])))


def test_joined_above_and_free_below_in_one_closed_mesh():
    verts, faces, creases, owner, measured, lines = cage.build(**spec(end(-1), end(1)), place=place)
    assert set(edges(faces).values()) == {2}
    assert set(Counter(e for f in faces for e in pairwise((*f, f[0]))).values()) == {1}
    assert all(len(f) == 4 for f in faces)
    skin = [f for f in faces if max(f) < len(verts) // 2]
    assert len(skin) == len(owner) == measured["faces"]
    held = [{i for f, o in zip(skin, owner, strict=True) if o == k for i in f} for k in (0, 1)]
    shared = verts[sorted(held[0] & held[1])]
    assert shared[:, 2].min() == pytest.approx(2)  # they hold on to each other down to the cut, not below
    assert len(lines) == 2 and creases
    assert measured["wiring"]["jump"] < 1.5


def test_a_lock_leaves_the_sheet_smoothly_and_lands_on_its_point():
    *_, lines = cage.build(**spec(end(-1.5, off=0.5), end(1)), place=place)
    middle = (lines[0][0] + lines[0][1]) / 2
    assert np.linalg.norm(middle[-1] - place((-1.5, -1), 0.5)) < 1e-6
    ways = np.diff(np.vstack([place((-0.5, 2), 0.2), middle]), axis=0)
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    turns = np.degrees(np.arccos(np.clip((ways[1:] * ways[:-1]).sum(1), -1, 1)))
    assert np.degrees(np.arccos(-ways[0][2])) < 10  # straight on down from the sheet
    assert turns.max() < 12  # no corner anywhere
    side = np.cross(ways[:-1], ways[1:])
    assert (side @ side[0] >= -1e-9).all()  # one bend, never an S


def test_the_balanced_arc_mirrors_its_start_and_curl_turns_its_end_right():
    out, down = np.array([0, -1.0, 0]), np.array([0, 0, -1.0])
    plain = cage.arc(np.zeros(3), down, np.array([1.0, 0, -1]), out)
    assert cage._unit(plain[3] - plain[2]) == pytest.approx([1, 0, 0], abs=1e-9)
    straight = cage.arc(np.zeros(3), down, np.array([0, 0, -1.0]), out, curl=30)
    assert (straight[3] - straight[2])[0] > 0
    assert (cage.arc(np.zeros(3), down, down, out, tuck=0.3)[3:] - straight[2:3])[0, 1] >= 0


def test_one_cubic_goes_through_a_shaky_seam():
    t = np.linspace(0, 1, 9)
    true = np.stack([t**2, 1 - t, 0 * t], 1)
    shaken = true + np.stack([0.02 * (-1) ** np.arange(9), 0 * t, 0 * t], 1) * ((t > 0) & (t < 1))[:, None]
    line = cage._cubic(cage.fit(shaken), np.linspace(0, 1, 50))
    assert (
        np.linalg.norm(line - np.stack([(1 - line[:, 1]) ** 2, line[:, 1], line[:, 2]], 1), axis=1).max()
        < 0.02
    )


def test_tips_that_stay_side_by_side_are_named():
    together = lambda a, b: cage.build(**spec(a, b), place=place)[4]["together"]  # noqa: E731
    assert together(end(-0.5), end(0.5)) == [["a", "b"]]
    assert together(end(-0.5), end(-0.1)) == []  # another way
    assert together(end(-0.5), end(0.5, z=0)) == []  # shorter
    assert together(end(-0.5), end(0.5, off=0.8)) == []  # out of the sheet


def test_a_lock_forks_into_one_point_for_every_face():
    tips = [end(-1.4), end(-0.4, off=0.5)]
    _, faces, *_, measured, _ = cage.build(**spec(end(-0.8, fork=0.5, tips=tips), end(1)), place=place)
    assert measured["tips"] == 3 and measured["together"] == []
    assert set(edges(faces).values()) == {2}


def test_form_is_the_joined_sheet_alone():
    verts, faces, *_, measured, _ = cage.build(**spec(end(-1), end(1)), place=place, form=True)
    assert verts[:, 2].min() == pytest.approx(2, abs=0.01) and measured["tips"] == 0
    assert set(edges(faces).values()) == {2}


def test_mistakes_are_named():
    bad = spec(end(-1), end(1))
    bad["top"][0]["seams"].pop()
    with pytest.raises(ValueError, match="seams"):
        cage.build(**bad, place=place)
    with pytest.raises(ValueError, match="tips"):
        cage.build(**spec(end(-1, tips=[end(0)]), end(1)), place=place)
    with pytest.raises(ValueError, match="1 到 4"):
        cage.build(**spec(end(-1, faces=9), end(1)), place=place)


def test_more_loops_keep_every_point_of_the_low_cage():
    low = cage.build(**spec(end(-1.5, off=0.5), end(1)), place=place)
    fine = cage.build(**spec(end(-1.5, off=0.5), end(1)), place=place, loops=3)
    assert len(fine[1]) > 6 * len(low[1])
    skin = low[0][: len(low[0]) // 2]
    gap = np.linalg.norm(skin[:, None] - fine[0][None], axis=2).min(1)
    assert gap.max() < 1e-9


def test_a_wanted_fold_sets_how_deep_a_seam_lies_and_nothing_else():
    plain = cage.build(**spec(end(-1), end(1)), place=place)
    for want in (30, 10, -20):
        made = cage.build(**spec(end(-1), end(1), folds=[want]), place=place, loops=2)
        assert made[4]["folds"]["a|b"]["angle"] == pytest.approx(want, abs=0.5)
        low = cage.build(**spec(end(-1), end(1), folds=[want]), place=place)
        shared = plain[0][:, 2] >= 2
        assert np.abs(low[0] - plain[0])[shared][:, [0, 2]].max() < 1e-3  # the drawing still fits
    deep = cage.build(**spec(end(-1), end(1), folds=[80]), place=place)[4]["folds"]["a|b"]
    assert deep["off"] == 0.02 and deep["angle"] < deep["wanted"]  # it stops at the head and says so
    with pytest.raises(ValueError, match="folds"):
        cage.build(**spec(end(-1), end(1), folds=[1, 2]), place=place)


def test_hard_and_soft_edges_follow_from_the_angles():
    flat = cage.build(**spec(end(-1), end(1), folds=[5]), place=place, loops=2)
    folded = cage.build(**spec(end(-1), end(1), folds=[60]), place=place, loops=2)
    assert not flat[4]["edges"]["seams"]["a|b"]["hard"] and folded[4]["edges"]["seams"]["a|b"]["hard"]
    assert folded[4]["edges"]["hard"] > flat[4]["edges"]["hard"]
    rim = [e for e, n in edges(flat[1]).items() if e[0] < len(flat[0]) // 2 <= e[1] and e in flat[2]]
    assert rim and all(v == 1 for v in flat[2].values())


def test_the_back_of_a_narrow_lock_never_runs_through_itself():
    verts, faces, creases, *_ = cage.build(
        **spec(end(-1, faces=1), end(1, faces=4)), place=place, loops=2, thickness=0.3
    )
    soft = [a for e, a in cage._angles(verts, faces).items() if e not in creases]
    assert max(soft) < 90


def test_nothing_shows_where_the_locks_leave_the_sheet():
    front, faces = cage.build(**spec(end(-1.2, off=0.4), end(1.2)), place=place, loops=2)[:2]
    after = {(f[0], f[3]): (f[1], f[2]) for f in faces if max(f) < len(front) // 2}
    edge = next(e for e in after if e[0] == 1)  # inside lock a, from the roots down
    line = [edge[0]]
    while edge in after:
        edge = after[edge]
        line.append(edge[0])
    assert cage._bend(front[line]) < 10


def test_toon_normals_are_even_along_a_lock_and_keep_the_hard_edges():
    verts, faces, creases, *_, measured, _ = cage.build(
        **spec(end(-1.5, off=0.6), end(1), folds=[60]), place=place, loops=2
    )
    skin = measured["faces"]
    normals, told = cage.shade(verts, faces, set(creases), skin)
    assert np.linalg.norm(normals, axis=1) == pytest.approx(1)
    assert told["after"] < 1 and told["after"] < told["before"]
    at = {}
    for i, f in enumerate(faces[:skin]):
        for c, v in enumerate(f):
            at.setdefault(v, []).append(normals[4 * i + c])
    turn = {v: min(a @ b for a in n for b in n) for v, n in at.items()}
    hard = {v for e in creases for v in e}
    assert all(t > 1 - 1e-9 for v, t in turn.items() if v not in hard)  # one normal at every soft point
    assert min(turn.values()) < np.cos(np.radians(30))  # and two where the locks fold


def test_a_lock_splits_by_rule_the_longest_on_its_point():
    tips = cage.finish([{"to": [0, -2], "off": 0.2, "split": 3}], [[-1, 2], [1, 2]], {"hook": 12})[0]
    assert tips["faces"] == 3 and tips["tips"][1]["to"] == [0, -2]
    xs, zs = zip(*(t["to"] for t in tips["tips"]), strict=True)
    assert xs[0] < xs[1] < xs[2] and min(zs[0], zs[2]) > zs[1] and zs[0] != zs[2]
    assert len({t["off"] for t in tips["tips"]}) > 1 and all(t["hook"] == 12 for t in tips["tips"])
    own = cage.finish([{"to": [0, -2], "hook": 3}, {"to": [0, -2]}], [[-1, 2], [0, 2], [1, 2]], {"hook": 12})
    assert [k["hook"] for k in own] == [3, 12]  # what a lock says itself wins
    with pytest.raises(ValueError, match="hok"):
        cage.finish([{"to": [0, 0]}], [[-1, 2], [1, 2]], {"hok": 1})


def test_a_split_lock_builds_closed_with_spread_points():
    _, faces, *_, measured, _ = cage.build(
        **spec(end(-1), end(1.2, split=3), tip={"hook": 14}), place=place, loops=2
    )
    assert set(edges(faces).values()) == {2} and measured["tips"] == 4 and not measured["together"]


def test_a_hook_turns_the_end_on_the_way_it_bends_and_still_lands():
    out, down, to = np.array([0, -1.0, 0]), np.array([0, 0, -1.0]), np.array([1.0, 0, -3])
    for side in (1, -1):
        goal = to * [side, 1, 1]
        plain, hooked = (cage.arc(np.zeros(3), down, goal, out, hook=h) for h in (0, 20))
        assert hooked[3] == pytest.approx(goal)
        lines = [("a", cage._cubic(c, np.linspace(0, 1, 25))) for c in (plain, hooked)]
        one, two = (cage.tip_ends([line])["a"] for line in lines)
        assert two["hook"] > one["hook"] + 10 and not two["wavy"]


def test_the_depth_has_no_step_at_the_cut():
    for loops in (2, 4):  # a real step would get worse with more loops
        *_, measured, _ = cage.build(**spec(end(-1.2), end(1.2)), place=place, loops=loops)
        assert measured["edges"]["steep"] == []


def ball(axis):
    """`place` for a head that is a ball of radius 2, from the front (axis 0) or her left (1)."""

    def at(point, off):
        across, up = point
        deep = np.sqrt(max(4 - across**2 - up**2, 0)) + off
        return np.array([across, -deep, up]) if axis == 0 else np.array([deep, across, up])

    return at


def around(**more):
    """A fringe of two locks and one lock at her left that hangs lower, from the point on top."""
    rows = lambda *r: [{"seams": s, "off": 0.1, "round": 0.1} for s in r]  # noqa: E731
    front = {
        "top": rows(*([[x * s, z] for x in (-1, 0, 1)] for s, z in ((0.5, 1.6), (0.9, 1.2), (1, 0.8)))),
        "locks": [{"name": "a", **end(-0.8, 0)}, {"name": "b", **end(0.8, 0)}],
        "place": ball(0),
    }  # fmt: skip
    side = {
        "top": rows(*([[y, z], [y + 0.9, z]] for y, z in ((-1.1, 1.2), (-1.1, 0.8), (-0.8, 0.2)))),
        "locks": [{"name": "c", **end(-0.3, -0.7)}],
        "place": ball(1),
    }  # fmt: skip
    return {
        "parts": [front, side],
        "whorl": np.array([0, -0.6, 2.0]),
        "center": [0, 0, 0],
        "step": 0.3,
    } | more


def test_pieces_of_two_views_are_one_mesh_from_one_point():
    verts, faces, creases, owner, measured, _ = cage.build(**around(), loops=2)
    assert (
        measured["groups"] == ["a", "b", "c"] and measured["roots"] == 0 and set(measured["gaps"]) == {"b|c"}
    )
    new, out, kept, held = cage.weld(verts, faces, creases, measured["pole"])
    assert set(edges(out).values()) == {2} and all(len(set(f)) == len(f) for f in out)
    assert len(kept) == len(out) and max(max(e) for e in held) < len(new)
    skin = sum(max(f) < len(new) // 2 for f in out)
    assert skin == measured["faces"]
    roots = {i for f in out[:skin] if len(f) == 3 for i in f if np.allclose(new[i], [0, -0.6, 2])}
    assert len(roots) == 1 and sum(len(f) == 3 for f in out[:skin]) == 2 * (2 + 2 + 2)
    # b and c hold the same points down to where b is cut; c goes on below.
    of = [{i for f, o in zip(faces, owner, strict=False) if o == k for i in f} for k in range(3)]
    shared = verts[sorted(of[1] & of[2])]
    assert len(shared) > 5 and shared[:, 2].min() == pytest.approx(0.8, abs=0.05)


def test_one_middle_line_runs_from_the_root_to_the_point_and_leads():
    line = [[-0.6, 3.6, 0.3], [-0.6, 3, 0.35], [-0.6, 2.2, 0.4]]
    out = {}
    for name, a in (("halfway", end(-1)), ("read", end(-1, line=line))):
        verts, *_, measured, lines = cage.build(**spec(a, end(1), step=0.2), place=place, loops=2)
        *_, middle = lines[0]
        turn = np.diff(middle, axis=0)
        turn /= np.linalg.norm(turn, axis=1)[:, None]
        assert (turn[1:] * turn[:-1]).sum(1).min() > 0.99  # no corner at the cut
        assert middle[-1] == pytest.approx(place((-1, -1), 0.2)) and measured["middles"]["a"]["miss"] < 0.05
        out[name] = verts[np.abs(verts[:, 2] - 2.4).argsort()[:40]][:, 1].min()
    assert out["read"] < out["halfway"] - 0.05  # the crest went out with the line, the sides stayed
    with pytest.raises(ValueError, match="同名"):
        cage.build(**spec(end(-1), end(1, name="a")), place=place)
