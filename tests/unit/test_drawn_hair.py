"""Hair whose numbers are known, seen from the front and the side: the drawing has to bring them back."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from mrelay.character import blade, drawing, reading, solve, strokes

SHEET = {"unit": 0.02, "ground": 300, "views": {"front": 100, "right": 300}}
CENTER = [0.0, 0.3, 4.0]
TURN = 12.0


def views():
    return {n: solve.View(n, SHEET, TURN if n == "right" else 0) for n in ("front", "right")}


def ball(size=1.0):
    return solve.Skull(lambda ways: np.full(len(ways), size), CENTER)


def lock(**more):
    return {
        "tip": [0.35, -0.85, 3.5],
        "bend": [30, 20, 15, 12, 10, 8, 8],
        "roll": 20.0,
        "tilt": [0.0, 0.0],
        "wide": 0.3,
        "peak": 0.5,
        "taper": 0.62,
    } | more


def seen(leaf, only=("front", "right")):
    out = {}
    for name, view in views().items():
        if name in only:
            left, right = view.to(leaf.edge(-1)), view.to(leaf.edge(1))
            none = np.zeros((0, 2))
            out[name] = {
                "tip": view.to(leaf.line[-1]), "bare": True, "line": view.to(leaf.line)[::5],
                "left": left[4:-2:4], "right": right[4:-2:4], "left_under": none, "right_under": none,
            }  # fmt: skip
    return out


def root():
    return drawing.rooted(np.array([0.0, -0.3, 4.8]), ball())


def test_two_views_bring_a_lock_back():
    leaf = blade.Leaf(root(), lock(), CENTER)
    sheet = solve.Sheet("s", ["a"], root(), 0.0)
    problem = solve.Problem([sheet], {"a": seen(leaf)}, {}, {}, views(), ball(0.7))
    found = problem.blades(problem.solve())["a"]
    again = blade.Leaf(root(), found, CENTER)
    assert np.linalg.norm(again.line[-1] - leaf.line[-1]) < 0.03
    for sign in (-1, 0, 1):
        for view in views().values():
            miss = np.abs(solve._beside(view.to(leaf.edge(sign)), view.to(again.edge(sign))[4:-2]))
            assert miss.mean() < 1.5  # pixels


def test_twins_share_their_numbers_and_only_what_differs_gets_its_own():
    left, right = lock(), lock(tip=[0.35, -0.85, 3.3])
    leaf, other = blade.Leaf(root(), left, CENTER), blade.Leaf(root(), blade.mirrored(right), CENTER)
    sheet = solve.Sheet("s", ["b", "a"], root(), 0.0)
    told = {"a": seen(leaf), "b": seen(other, ("front",))}
    problem = solve.Problem([sheet], told, {}, {"a": "b", "b": "a"}, views(), ball(0.7))
    x = problem.solve()
    assert len(problem.free) == 1
    more = problem.differ(x)
    assert problem.apart == ["a"] and more is not None
    placed = problem.place(problem.solve(more))[1]
    ends = {n: views()["front"].to(placed[n]["left"][-1]) for n in ("a", "b")}
    assert np.linalg.norm(ends["a"] - told["a"]["front"]["tip"]) < 3
    assert np.linalg.norm(ends["b"] - told["b"]["front"]["tip"]) < 3


def test_a_lock_no_side_view_shows_lies_on_what_is_there():
    leaf = blade.Leaf(root(), lock(), CENTER)
    problem = solve.Problem(
        [solve.Sheet("s", ["a"], root(), 0.02)], {"a": seen(leaf, ("front",))}, {}, {}, views(), ball(1.0)
    )
    skin = problem.place(problem.solve())[1]["a"]["skin"]
    far = problem.skull.clear(skin[2, 2:])
    assert far.max() < 0.15 and far.min() > -0.05


def test_all_hair_grows_from_one_place_under_the_skin():
    spot = drawing.rooted(np.array([0.1, -0.5, 5.5]), ball())
    assert spot[0] == 0.1 and ball().clear(spot[None])[0] == pytest.approx(-drawing.SUNK, abs=2e-3)


def test_a_point_that_shows_higher_is_hidden_unless_the_front_shows_it_bare():
    def told(front, right, bare):
        shown = lambda y, b: {"tip": np.array([100.0, y]), "bare": b}  # noqa: E731
        return {"a": {"front": shown(front, bare), "right": shown(right, True)}}

    hidden = told(150, 170, False)
    drawing._agree(hidden, views())
    assert (
        "tip" not in hidden["a"]["front"] and "lost" in hidden["a"]["front"] and "tip" in hidden["a"]["right"]
    )
    bare = told(150, 170, True)
    drawing._agree(bare, views())
    assert "tip" in bare["a"]["front"] and "tip" not in bare["a"]["right"]


def test_the_head_gives_way_where_hair_is_drawn_and_keeps_its_face():
    skull = ball()
    ways = np.array([[1.0, 0, 0.1], [1.0, 0.1, 0]])
    points = CENTER + 0.95 * ways / np.linalg.norm(ways, axis=1)[:, None]
    face = np.array([[0.0, 0.3 - 1, 4.0]])
    before = skull.clear(points).copy()
    skull.give(points, 0.0, face)
    assert (skull.clear(points) > before + 0.03).all()
    assert abs(skull.clear(face)[0]) < 0.01


def picture():
    """Two locks of blue hair side by side with a line between them, on bare skin."""
    rgb = np.ones((120, 120, 3))
    rgb[10:110, 10:110] = [1.0, 0.85, 0.78]
    rgb[15:80, 30:60] = rgb[15:95, 60:90] = [0.25, 0.4, 0.9]
    rgb[15:80, 59:61] = 0.05
    for x in (30, 89):
        rgb[15:80, x] = 0.05
    return rgb


def test_every_pixel_goes_to_the_stroke_on_its_side_of_the_line():
    told = {"a": [[45, 18], [45, 78]], "b": [[75, 18], [75, 93]]}
    two = drawing.pick(picture(), {"skin": [20, 100], "hair": [45, 40]})
    cut = strokes.part(picture(), two, told, [0, 0, 120, 120])
    where = lambda y, x: cut["names"][cut["label"][y * strokes.FINE, x * strokes.FINE]]  # noqa: E731
    assert where(40, 50) == where(70, 35) == "a"
    assert where(40, 70) == where(90, 80) == "b"
    left, right, tip = strokes.rim(cut, 0, told["a"], [0, 0, 120, 120])
    assert tip == pytest.approx([45, 78])
    sides = sorted([np.median(left[:, 0]), np.median(right[:, 0])])
    assert sides[0] == pytest.approx(30, abs=2) and sides[1] == pytest.approx(59, abs=2)
    assert strokes.bare(cut, told["a"], [0, 0, 120, 120])
    assert not strokes.bare(cut, [[45, 18], [45, 50]], [0, 0, 120, 120])  # it goes on below


def test_the_outline_of_a_sheet_ends_where_the_sheet_ends():
    told = {"a": [[45, 18], [45, 78]], "b": [[75, 18], [75, 93]]}
    two = drawing.pick(picture(), {"skin": [20, 100], "hair": [45, 40]})
    cut = strokes.part(picture(), two, told, [0, 0, 120, 120])
    points, ways = strokes.outline(cut, [0], [0, 0, 120, 120], -1, above=[1])
    assert points[:, 0] == pytest.approx(30, abs=2.5)  # not the side of the lock that hangs on below it
    assert points[:, 1].max() < 80 and (ways[:, 0] < -0.9).all()


def test_a_strokes_file_says_what_is_missing():
    good = {
        "views": {"front": [0, 0, 9, 9]}, "colours": {}, "whorl": {"front": [1, 1]},
        "strokes": {"front": {"a": [[1, 1], [2, 5]]}}, "sheets": {"H": {"locks": ["a"]}},
    }  # fmt: skip
    assert drawing.check(good) is good
    for bad in (
        {"whorl": {}},
        {"sheets": {"H": {"locks": ["b"]}}},
        {"strokes": {"front": {"a": [[1, 1]]}}},
        {"strokes": {}},
    ):
        with pytest.raises(ValueError):
            drawing.check(good | bad)


def test_pairs_find_each_other_by_name_or_by_where_they_hang():
    told = {
        "左A": [[120, 0], [130, 50]],
        "右A": [[80, 0], [70, 50]],
        "c": [[110, 0], [112, 30]],
        "d": [[90, 0], [88, 30]],
        "e": [[101, 0], [104, 40]],
    }
    twins = strokes.pairs(told, 100)
    assert twins["左A"] == "右A" and twins["c"] == "d" and "e" not in twins


def test_a_side_that_turns_back_is_told_from_one_that_only_turns():
    t = np.linspace(0, 1, 49)
    arc = np.stack([0.5 * np.sin(t), np.full(49, -1.0), 4 - t], 1)
    wave = np.stack([0.05 * np.sin(2 * np.pi * t), np.full(49, -1.0), 4 - t], 1)
    assert solve.swerve(arc, CENTER, 0) < 0.5 < 10 < solve.swerve(wave, CENTER, 0)


def test_no_side_of_a_solved_lock_turns_back():
    sheet = {
        "root": root().tolist(),
        "blades": [{"name": str(k)} | lock(tip=[x, -0.9, 3.5], wide=0.6) for k, x in enumerate((-0.3, 0.3))],
        "notches": [0.8],
    }
    found = drawing.backs([sheet], CENTER)
    assert set(found) == {"0", "1"} and max(found.values()) < reading.BACK / 2


def test_the_scalp_never_comes_through_the_hair_but_bare_skin_stays():
    skull, face = ball(1.1), np.array([[0.0, 0.3 - 1.1, 3.9]])
    sheet = {
        "root": [0.0, -0.3, 4.8],
        "blades": [{"name": "a"} | lock(tip=[0.9, 0.1, 4.0], bend=[14] * 7, roll=0.0)],
        "notches": [],
    }
    inner = blade.build(sheet, CENTER, loops=2)[0]
    assert skull.clear(inner).min() < -0.05  # the hair as it is built lies in the head
    share = drawing.tuck(skull, [sheet], face)
    assert share.max() > 0 and skull.clear(inner).min() > -0.03
    assert abs(skull.clear(face)[0]) < 0.01


def test_what_lies_over_the_hair_tells_how_far_it_reaches():
    skull = ball()
    skull.cover()
    assert skull.shade is None
    grid = np.array([[x, -0.9, z] for x in np.linspace(-0.3, 0.3, 40) for z in np.linspace(3.7, 4.3, 40)])
    skull.lower(CENTER + (grid - CENTER) / np.linalg.norm(grid - CENTER, axis=1)[:, None] * 1.1)
    skull.cover()
    assert skull.under(np.array([[0.0, -0.7, 4.0]]))[0] < -0.1
    assert skull.under(np.array([[0.8, -0.3, 4.0]]))[0] > 0.2


def test_a_sheet_is_nowhere_folded_in():
    def lock(left, right, z):
        side = lambda x, deep: np.stack([np.full(17, x), np.full(17, -1.0 + deep), np.linspace(1, 0, 17)], 1)  # noqa: E731
        return {"left": side(left, z[0]), "right": side(right, z[1]), "length": 1.0}

    problem = object.__new__(solve.Problem)
    problem.skull = SimpleNamespace(center=[0.0, 0.0, 1.0])
    sheet, cuts = SimpleNamespace(names=["a", "b", "c"]), {("a", "b"): 0.8, ("b", "c"): 0.8}
    flat = {"a": lock(-0.4, 0.1, (0, 0)), "b": lock(0.1, 0.2, (0, 0)), "c": lock(0.2, 0.5, (0, 0))}
    assert problem._folds(sheet, flat, cuts).max() < 1e-6
    deep = {"a": lock(-0.4, 0.1, (0, 0.1)), "b": lock(0.1, 0.2, (0.1, 0.05)), "c": lock(0.2, 0.5, (0.05, 0))}
    folds = problem._folds(sheet, deep, cuts)
    assert folds[0].max() == pytest.approx(0.1, abs=0.02) and folds[1].max() > 0.03


def test_two_locks_part_where_the_line_between_them_turns_black():
    rgb = picture()
    rgb[15:80, 59:61] = [0.2, 0.32, 0.75]  # only a strand
    rgb[60:80, 59:61] = 0.05
    rgb[70:73, 59:61] = [0.2, 0.32, 0.75]  # thin for a moment
    told = {"a": [[45, 18], [45, 78]], "b": [[75, 18], [75, 93]]}
    cut = strokes.part(rgb, drawing.pick(rgb, {"skin": [20, 100], "hair": [45, 40]}), told, [0, 0, 120, 120])
    spot = strokes.notch(cut, 0, 1, told["a"], [0, 0, 120, 120])
    assert spot == pytest.approx([60, 61], abs=3)


def shells(size=1.0, rows=24, columns=48):
    """The ball as triangles, corners by threes."""
    a, b = np.meshgrid(np.linspace(0, np.pi, rows + 1), np.linspace(0, 2 * np.pi, columns + 1), indexing="ij")
    p = np.array(CENTER) + size * np.stack([np.sin(a) * np.sin(b), -np.sin(a) * np.cos(b), np.cos(a)], -1)
    one = np.stack([p[:-1, :-1], p[1:, :-1], p[1:, 1:]], 2)
    two = np.stack([p[:-1, :-1], p[1:, 1:], p[:-1, 1:]], 2)
    return np.concatenate([one, two]).reshape(-1, 3)


def test_what_is_drawn_lies_on_the_side_one_looks_at():
    front, side = views()["front"], solve.View("right", SHEET, 0)
    for view, axis, sign in ((front, 1, -1), (side, 0, 1)):  # the nose points to -y, her left is +x
        spot = solve.touch(view, view.to(np.array(CENTER) + 0.2), ball(), 0.0)
        assert (spot - CENTER)[axis] * sign > 0.8
        assert abs(ball().clear(spot[None])[0]) < 0.02


def test_paper_is_told_from_the_figure_and_counts_from_its_edge():
    own = np.ones((60, 60, 3))
    own[20:40, 20:40] = [0.9, 0.5, 0.2]
    own[28:32, 28:32] = 1.0  # a white spot inside is no paper
    far = strokes.beyond(own)
    assert far[25, 25] == far[30, 30] == 0
    assert far[30, 45] == pytest.approx(6, abs=0.1) and far[30, 10] == pytest.approx(10, abs=0.1)


def test_a_point_is_as_deep_as_the_view_from_its_own_side_says():
    sheet = SHEET | {"views": {"front": 100, "right": 300, "left": 500}}
    three = {n: solve.View(n, sheet) for n in sheet["views"]}

    def told(x, right, left):
        spots = {"front": [x, -0.9, 4.0], "right": [x, right, 4.0], "left": [x, left, 4.0]}
        return {"a": {v: {"tip": three[v].to(np.array(p)), "bare": True} for v, p in spots.items()}}

    for x, kept, lost in ((0.4, "right", "left"), (-0.4, "left", "right")):
        locks = told(x, -0.9, -0.5)
        drawing._agree(locks, three)
        assert kept in locks["a"] and lost not in locks["a"]
    locks = told(
        0.0, -0.9, -0.5
    )  # in the middle: the one farther out, for hair lies on the face, never in it
    drawing._agree(locks, three)
    assert "right" in locks["a"] and "left" not in locks["a"]


def test_a_point_that_hangs_in_front_of_the_face_shows_daylight():
    sheet = {"root": root().tolist(), "blades": [{"name": "a"} | lock(tip=[0.0, -0.75, 3.8])], "notches": []}
    out = {"root": root().tolist(), "blades": [{"name": "a"} | lock(tip=[0.0, -1.1, 3.8])], "notches": []}
    told = {"locks": {"a": {"front": {"tip": np.array([100, 110]), "lies": True}}}}
    skin = shells()
    near, far = (drawing.hanging([s], told, views(), CENTER, skin)["a"] for s in (sheet, out))
    assert near < 0.06 < 0.3 < far
    assert not drawing.hanging([out], {"locks": {"a": {"front": {"bare": True}}}}, views(), CENTER, skin)
    side = [n for n in views() if n != "front"]
    for paper, left in ((0.0, far), (5.0, 0.0)):  # what the drawing leaves white there is meant
        told["paper"] = {n: (np.full((900, 900), paper), [0, 0, 900, 900]) for n in side}
        assert drawing.hanging([out], told, views(), CENTER, skin)["a"] == pytest.approx(left)


def test_the_way_to_a_triangle_is_nothing_on_it_and_the_shortest_beside_it():
    corners = np.array([[0, 0], [10, 0], [0, 10.0]])
    for spot, there in (([2, 2.0], [2, 2]), ([5, -3.0], [5, 0]), ([-3, -4.0], [0, 0])):
        assert drawing.nearest(np.array(spot), corners) == pytest.approx(there)


def test_a_strand_over_the_hair_starts_on_the_hair_as_it_is_built():
    sheet = {
        "root": root().tolist(),
        "blades": [{"name": str(k)} | lock(tip=[x, -0.9, 3.5], wide=0.6) for k, x in enumerate((-0.4, 0.4))],
        "notches": [0.9],
    }
    front = views()["front"]
    above = np.array([0.0, -2.0, 4.4])
    spot = drawing._on(above, [sheet], front, CENTER)
    assert front.to(spot) == pytest.approx(front.to(above), abs=0.05)  # still where it is drawn
    skin = drawing._dense(sheet, CENTER)
    assert np.linalg.norm(skin - spot, axis=1).min() < 0.03
    beside = np.linalg.norm((skin - spot)[:, [0, 2]], axis=1) < 0.03
    assert spot[1] < skin[beside, 1].min() + 0.03  # its outside, not its inside
    away = np.array([3.0, -1.0, 4.4])
    assert drawing._on(away, [sheet], front, CENTER) is away  # no hair there


def test_what_the_lines_do_not_show_is_reported_as_wrong():
    assert not reading.faults({"a|b": 4.1}, {"c": 4.5}, {"d": 4.0}, 280)
    said = reading.faults({"a|b": 9.0, "b|c": 1.0}, {"c": 18.0}, {"d": 25.0}, 280)
    assert [s.split()[0] for s in said] == ["a|b", "c", "d"]


STROKES = {"a": [[45, 18], [45, 78]], "b": [[75, 18], [75, 93]]}
COLOURS = {"skin": [20, 100], "hair": [45, 40]}


def sheet(hair, skin=(1.0, 0.85, 0.78)):
    """The same two locks in another colour."""
    rgb, plain = picture(), picture()
    rgb[(plain == [0.25, 0.4, 0.9]).all(2)] = hair
    rgb[(plain == [1.0, 0.85, 0.78]).all(2)] = skin
    return rgb


@pytest.mark.parametrize(
    "hair",
    [
        (0.25, 0.4, 0.9), (0.25, 0.15, 0.10), (0.40, 0.25, 0.17),
        (0.17, 0.17, 0.2), (0.8, 0.82, 0.86), (0.1, 0.12, 0.3),
    ],
)  # fmt: skip
def test_hair_of_any_colour_is_taken_apart(hair):
    rgb, box = sheet(hair), [0, 0, 120, 120]
    cut = strokes.part(rgb, drawing.pick(rgb, COLOURS), STROKES, box)
    size = [(cut["label"] == k).sum() / strokes.FINE**2 for k in (0, 1)]
    assert size == pytest.approx([28 * 65, 28 * 65 + 30 * 15], rel=0.1)
    file = {"views": {"front": box}, "strokes": {"front": STROKES}}
    assert drawing.empty(file, {"front": cut}) == []


def test_a_stroke_beside_the_hair_is_named_and_not_passed_off_as_a_lock():
    rgb, box = picture(), [0, 0, 120, 120]
    told = STROKES | {"c": [[15, 100], [100, 105]], "-d": [[2, 2], [2, 9]]}
    cut = strokes.part(rgb, drawing.pick(rgb, COLOURS), told, box)
    file = {"views": {"front": box}, "strokes": {"front": told}, "sheets": {"s": {"locks": ["a", "c"]}}}
    lost = drawing.empty(file, {"front": cut})
    assert lost == [["front", "c"]]
    assert drawing.unseen(file, lost) == ["c"]


@pytest.mark.parametrize(
    "hair, said",
    [((0.05, 0.05, 0.06), "墨线"), ((0.97, 0.97, 0.98), "白纸"), ((1.0, 0.83, 0.75), "太近")],
)
def test_colours_that_cannot_be_told_apart_are_refused(hair, said):
    with pytest.raises(ValueError, match=said):
        drawing.pick(sheet(hair), COLOURS)


def test_a_colour_is_read_at_the_border_but_not_outside_or_on_paper():
    rgb = np.ones((40, 60, 3)) * [0.25, 0.4, 0.9]
    rgb[:, :30] = [1.0, 0.85, 0.78]
    skin, hair = drawing.pick(rgb, {"skin": [0, 0], "hair": [59, 39]})
    assert skin == pytest.approx([1.0, 0.85, 0.78]) and hair == pytest.approx([0.25, 0.4, 0.9])
    for spot in ([-1, 3], [60, 3], [3, 40]):
        with pytest.raises(ValueError, match="不在图里"):
            drawing.pick(rgb, {"skin": spot, "hair": [59, 39]})
    with pytest.raises(ValueError, match="白纸"):
        drawing.pick(picture(), {"skin": [2, 2], "hair": [45, 40]})
    with pytest.raises(ValueError, match="colours"):
        drawing.pick(rgb, {"skin": [0, 0]})


@pytest.mark.parametrize("tall, wide", [(1, 1), (30, 40), (900, 1100)])
def test_a_name_finds_its_place_in_a_lock_that_fills_its_picture(tall, wide):
    x, y = drawing._middle(np.ones((tall, wide), bool))
    assert x == pytest.approx(wide / 2, abs=0.1 * wide + 0.5)
    assert y == pytest.approx(tall / 2, abs=0.1 * tall + 0.5)


def test_a_name_lies_on_its_lock_however_thin_that_is():
    mask = np.zeros((900, 900), bool)
    r = np.arange(3, 890)
    mask[r, 895 - r] = True
    x, y = drawing._middle(mask)
    assert mask[y, x]


def test_a_lock_in_two_strokes_everywhere_is_refused_by_name():
    one, two = [[45, 18], [45, 78]], [[[45, 18], [45, 40]], [[45, 50], [45, 78]]]
    told = {
        "strokes": {"front": {"a": two, "b": two}, "right": {"a": one}},
        "sheets": {"s": {"locks": ["a"]}},
    }
    drawing.once(told)  # one view shows it whole
    told["sheets"]["s"]["locks"].append("b")
    with pytest.raises(ValueError, match="b 在每个视图里都分成几笔"):
        drawing.once(told)


def test_a_sheet_that_a_view_does_not_show_has_no_outline_there():
    cut = strokes.part(picture(), drawing.pick(picture(), COLOURS), STROKES, [0, 0, 120, 120])
    assert strokes.outline(cut, [7], [0, 0, 120, 120], -1) is None


def test_how_far_out_on_the_paper_is_measured_straight():
    own = np.ones((900, 300, 3))
    own[400:, 100:140] = (0.2, 0.3, 0.9)
    own[500:520, 110:120] = 1.0  # a hole is not outside
    far = strokes.beyond(own)
    assert far[600, 160] == pytest.approx(21, abs=1.5) and far[380, 160] == pytest.approx(
        np.hypot(21, 20), abs=1.5
    )
    assert far[510, 115] == 0 and far[600, 120] == 0 and far.max() == strokes.FAR


def test_taking_a_large_sheet_apart_takes_seconds():
    rgb = np.repeat(np.repeat(picture(), 10, 0), 10, 1)
    told = {n: (np.array(s) * 10).tolist() for n, s in STROKES.items()}
    two = drawing.pick(rgb, {n: [10 * q for q in p] for n, p in COLOURS.items()})
    start = time.perf_counter()
    cut = strokes.part(rgb, two, told, [0, 0, 1200, 1200])
    assert (cut["label"] == 0).sum() > 28 * 65 * 100 * strokes.FINE**2 * 0.9
    assert time.perf_counter() - start < 12
