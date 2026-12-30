import json
import math
import re
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from tailor import lay, logic, pattern

MAID = Path(__file__).parents[2] / "research" / "garment" / "maid" / "maid.json"
GUIDES = {
    "body": [[0, 0, 0], [0, 0, 1]],
    "neck": [[0, 0.014, 0], [0, 0, 1]],
    "arm L": [[0.18, 0, 1.36], [0.93, 0, -0.37]],
    "arm R": [[-0.18, 0, 1.36], [-0.93, 0, -0.37]],
}


def two(**more):
    strip = {"shape": {"kind": "strip", "long": 0.4, "high": 0.1}}
    return {"pieces": {"A": strip, "B *": strip}, "seams": [["A.top[0:0.5]", "B *.bottom"]], **more}


def ring(p, name):
    return np.vstack([c[:-1] for _, c in p.outline[name]])


def grid(r, n=40):
    """A point and its two neighbours 1 mm away, inside the outline's middle."""
    low, high = r.min(0), r.max(0)
    at = np.random.default_rng(1).uniform(low * 0.6 + high * 0.4, low * 0.4 + high * 0.6, (n, 2))
    return at, np.add(at, (0.001, 0)), np.add(at, (0, 0.001))


def test_a_star_makes_a_mirrored_pair_and_turns_the_share_round():
    p = pattern.Pattern(two())
    assert list(p.outline) == ["A", "B L", "B R"]
    np.testing.assert_allclose(ring(p, "B R")[:, 0].min(), -0.2)
    assert p.ref("B L.top[0:0.25]")[2:] == (0, 0.25)
    assert p.ref("B R.top[0:0.25]")[2:] == (0.75, 1)
    assert len(p.seams) == 2


@pytest.mark.parametrize(
    "wrong",
    [
        {"seams": [["A.nothing", "B L.top"]]},
        {"seams": [["A.top[0.5:0.2]", "B L.top"]]},
        {"stages": [["A"]]},
        {"stages": [["A", "B *", "A"]]},
        {"colour": 1},
        {"mesh": 0.0001},
        {"pieces": {"A": {"shape": {"edges": {"a": [[0, 0], [1, 0]], "b": [[1, 0], [0, 1]]}}}}, "seams": []},
        {
            "pieces": {
                "A": {
                    "shape": {"edges": {"a": [[0, 0], [0, 1]], "b": [[0, 1], [1, 0]], "c": [[1, 0], [0, 0]]}}
                }
            },
            "seams": [],
        },
        {"pieces": {"A": {"cloth": "silk", "shape": {"kind": "strip", "long": 1, "high": 1}}}, "seams": []},
    ],
)
def test_a_wrong_pattern_is_refused(wrong):
    with pytest.raises(ValueError):
        pattern.Pattern(two(**wrong))


def test_a_tailor_is_told_of_far_too_much_gather():
    assert pattern.Pattern(two()).warnings() == []
    said = pattern.Pattern(two(seams=[["A.top[0:0.1]", "B *.bottom"]])).warnings()
    assert len(said) == 2 and "4 倍" in said[0]


@pytest.mark.parametrize(
    ("shape", "place"),
    [
        ({"kind": "strip", "long": 0.4, "high": 0.1}, {"kind": "panel"}),
        ({"kind": "strip", "long": 0.4, "high": 0.1}, {"kind": "flat"}),
        ({"kind": "strip", "long": 0.4, "high": 0.1}, {"kind": "tube", "axis": "arm L", "at": 0.2}),
        ({"kind": "strip", "long": 0.9, "high": 0.1}, {"kind": "loop"}),
        ({"kind": "sector", "inner": 0.3, "high": 0.2, "sweep": 150}, {"kind": "cone", "wrap": 150}),
        (
            {"kind": "sector", "inner": 0.3, "high": 0.2, "sweep": 100},
            {"kind": "cone", "wrap": 340, "axis": "neck"},
        ),
    ],
)
def test_laying_a_piece_does_not_stretch_it(shape, place):
    p = pattern.Pattern({"pieces": {"A": {"shape": shape}}})
    r = ring(p, "A")
    a, b, c = grid(r)
    laid = [lay.lay(place, q, r, GUIDES)[0] for q in (a, b, c)]
    for q in laid[1:]:
        np.testing.assert_allclose(np.linalg.norm(q - laid[0], axis=1), 0.001, rtol=0.03)


def test_a_frill_waves_along_its_edge_at_its_own_length():
    p = pattern.Pattern({"pieces": {"A": {"shape": {"kind": "strip", "long": 1.4, "high": 0.05}}}})
    t = np.linspace(0, math.pi, 200)
    path = np.c_[0.3 * np.cos(t), 0.3 * np.sin(t), 0 * t]
    for v in (0.0, 0.05):
        uv = np.c_[np.linspace(-0.7, 0.7, 2000), np.full(2000, v)]
        q, _ = lay.lay({"kind": "follow", "waves": 20}, uv, ring(p, "A"), GUIDES, path=path, away=path)
        assert abs(pattern.length(q) - 1.4) < 0.02
        assert abs(np.hypot(q[:, 0], q[:, 1]) - 0.306 - v).max() < 0.002


def test_the_right_sleeve_is_the_left_one_in_a_mirror():
    p = pattern.Pattern(
        {
            "pieces": {
                "S *": {
                    "shape": {"kind": "strip", "long": 0.3, "high": 0.1, "top": 0.4},
                    "place": {"kind": "tube", "axis": "arm *", "at": 0.3},
                }
            }
        }
    )
    uv = np.array([[0.02, 0.01], [-0.1, 0.05]])
    left = lay.lay(p.info["S L"]["place"], uv, ring(p, "S L"), GUIDES)[0]
    right = lay.lay(p.info["S R"]["place"], uv, ring(p, "S R"), GUIDES)[0]
    np.testing.assert_allclose(np.abs(left), np.abs(right), atol=1e-9)
    assert (right[:, 0] < 0).all()


def test_the_maid_dress_reads_and_prints():
    p = pattern.Pattern(json.loads(MAID.read_text(encoding="utf-8")))
    assert p.warnings() == []
    svg = pattern.sheet(p)
    assert svg.count("<polygon") == len(p.outline) - len(p.flipped)


def test_a_solve_is_done_only_when_the_worker_says_so(tmp_path):
    assert logic.state(None, {}) == "running"
    assert logic.state(0, {"step": "solve"}) == "failed"
    assert logic.state(0, {"done": True}) == "done"
    assert logic.state(None, {"error": "x"}) == "failed"
    assert logic.state(0, {"step": "solve"}, silent=5) == "running"  # an earlier Blender started it
    assert logic.state(0, {"step": "solve"}, silent=900) == "failed"
    assert logic.state(0, {"done": True}, silent=1) == "done"
    assert logic.quiet(tmp_path / "none") == math.inf
    with pytest.raises(ValueError):
        logic.folder(tmp_path, "../x")


def test_left_and_right_get_the_same_cells():
    run = range(6)  # five cells, shared at the middle
    left, right = pattern.share(run, 0, 0.5), pattern.share(run, 0.5, 1, mirrored=True)
    assert left == [0, 1, 2] and right == [3, 4, 5]
    assert pattern.share(run, 0.5, 1) == [2, 3, 4, 5]


def test_edges_that_share_a_partner_have_one_colour():
    strip = {"shape": {"kind": "strip", "long": 0.4, "high": 0.1}}
    seams = [["A.top[0:0.5]", "B.bottom"], ["A.top[0.5:1]", "C.bottom"], ["B.top", "C.top"]]
    svg = pattern.sheet(pattern.Pattern({"pieces": {n: strip for n in "ABC"}, "seams": seams}))
    used = re.findall(r'stroke="(#[0-9a-f]{6})"', svg)
    assert sorted(used.count(c) for c in set(used)) == [2, 3]


def test_a_frill_writes_its_own_piece_seams_and_stage():
    skirt = {"shape": {"kind": "strip", "long": 0.6, "high": 0.2}}
    short = {"shape": {"kind": "strip", "long": 0.3, "high": 0.2}}
    frill = {"on": ["A.top", "B.top"], "ratio": 2.0, "high": 0.05}
    p = pattern.Pattern(
        {"pieces": {"A": skirt, "B": short}, "frills": {"F": frill}, "stages": [["A"], ["B"]]}
    )
    assert p.stages == [["A"], ["B"], ["F"]]
    for mine, host in p.seam_lengths():
        assert mine == pytest.approx(2 * host, rel=1e-4)
    assert [a[2:] for a, _ in p.seams] == [
        pytest.approx((0, 2 / 3), abs=1e-5),
        pytest.approx((2 / 3, 1), abs=1e-5),
    ]


def test_a_closed_frill_on_a_pair_is_a_pair_joined_at_its_ends():
    cuff = {"shape": {"kind": "strip", "long": 0.2, "high": 0.03}}
    frill = {"on": ["Cuff *.bottom"], "ratio": 1.5, "high": 0.03, "closed": True}
    p = pattern.Pattern({"pieces": {"Cuff *": cuff}, "frills": {"Frill *": frill}})
    assert {"Frill L", "Frill R"} <= set(p.outline)
    assert sum(a[:2] == ("Frill R", "end 1") and b[:2] == ("Frill R", "end 2") for a, b in p.seams) == 1


def test_a_frill_may_run_along_a_part_of_an_edge():
    strip = {"shape": {"kind": "strip", "long": 0.6, "high": 0.2}}
    p = pattern.Pattern({"pieces": {"A": strip}, "frills": {"F": {"on": ["A.top[0:0.5]"], "ratio": 2}}})
    assert np.ptp(p.edge("F", "bottom")[:, 0]) == pytest.approx(0.6)
    assert ("A", "top", 0.0, 0.5) in [end for seam in p.seams for end in seam]


@pytest.mark.parametrize(
    "extra",
    [
        {"frills": {"F": {"on": ["A.nothing"]}}},
        {"frills": {"F": {"on": ["A.top[0.5:0.2]"]}}},
        {"frills": {"F": {"on": ["A.top"], "ratio": 9}}},
        {"frills": {"F": {"on": ["A.top"], "size": 1}}},
        {"tacks": [["A", [0, 0], "Z"]]},
    ],
)
def test_a_wrong_frill_or_tack_is_refused(extra):
    with pytest.raises(ValueError):
        pattern.Pattern({"pieces": {"A": {"shape": {"kind": "strip", "long": 0.6, "high": 0.2}}}, **extra})


def test_cloth_rests_only_when_it_has_almost_no_way_left():
    from mrelay.tailor import rest

    steps = np.arange(30)
    assert rest.state(list(50 * 0.6**steps), 6)["settled"]
    assert not rest.state([0.8] * 30, 6)["settled"]  # slow, but it does not slow down
    assert not rest.state(list(0.3 * 1.1 ** steps[:12]), 6)["settled"]
    assert not rest.state([0.0] * 3, 6)["settled"]
    assert rest.state([0.0] * 9, 6)["settled"]
    moved = rest.steps([np.zeros((9, 3)), np.full((9, 3), 0.001)])
    assert moved == [pytest.approx(3**0.5)]


def test_every_trimming_lies_on_the_cloth_at_its_size():
    from mrelay.tailor import shapes

    for name, make in shapes.MADE.items():
        points, faces, slots = make(0.02)
        assert len(faces) == len(slots) and max(max(f) for f in faces) < len(points), name
        assert points[:, 2].min() > -0.004, name
        assert 0.015 < np.ptp(points[:, 0]) < 0.024, name


def test_two_edges_of_one_length_get_the_same_points_and_seams_end_on_one():
    def strip(long, mesh):
        return {"shape": {"kind": "strip", "long": long, "high": 0.1}, "mesh": mesh}

    plan = pattern.Pattern({
        "pieces": {"Long": strip(0.30, 0.013), "A": strip(0.047, 0.02), "B": strip(0.253, 0.01)},
        "seams": [["A.top", "Long.bottom[0:0.156667]"], ["B.top", "Long.bottom[0.156667:1]"]],
    })  # fmt: skip
    at = plan.places()
    for one, two in plan.seams:
        cut = [pattern.share(range(len(at[p][e])), a, b, False, at[p][e]) for p, e, a, b in (one, two)]
        assert len(cut[0]) == len(cut[1])
    assert min(abs(v - 0.156667) for v in at["Long"]["bottom"]) < 1e-6
    assert all(b > a for a, b in pairwise(at["Long"]["bottom"]))


def test_a_fold_goes_with_its_seam_and_a_lining_makes_a_cloth_of_its_own():
    strip = {"shape": {"kind": "strip", "long": 0.3, "high": 0.05}}
    plan = pattern.Pattern(
        {
            "pieces": {"Stand": strip, "Leaf": {**strip, "fused": True}},
            "seams": [["Leaf.top", "Stand.top", {"fold": 170}]],
        }
    )
    assert plan.folds == {0: 170.0}
    soft, firm = (plan.cloths[plan.info[n]["cloth"]] for n in ("Stand", "Leaf"))
    assert firm["bend"] >= 30 > soft["bend"]


def test_a_layer_brings_its_ruffle_and_leaves_out_what_is_not_on_yet():
    def strip(long):
        return {"shape": {"kind": "strip", "long": long, "high": 0.1}, "place": {}}

    data = {
        "pieces": {"Top": strip(0.6), "Skirt": strip(0.6), "Apron": strip(0.3)},
        "seams": [["Apron.top", "Skirt.top[0:0.5]"], ["Skirt.top", "Top.bottom", {"fold": 20}]],
        "frills": {"Hem": {"on": ["Skirt.bottom"], "ratio": 1.8, "high": 0.05}},
        "bows": {"Bow": {"wide": 0.2, "z": 1.0, "on": "Top"}},
        "layers": [["Skirt"], ["Apron", "Bow"]],
    }
    p = pattern.Pattern(data)
    assert p.layer["Top"] == 0
    assert p.layer["Skirt"] == p.layer["Hem"] == 1
    assert p.layer["Bow knot"] == p.layer["Bow tail L"] == p.layer["Apron"] == 2
    first, second = p.upto(0), p.upto(1)
    assert set(first.outline) == {"Top"}
    assert first.seams == []
    assert set(second.outline) == {"Top", "Skirt", "Hem"}
    assert len(second.seams) == 2
    assert list(second.folds.values()) == [20]
    assert not second.tacks
    assert p.upto(2).stages == p.stages
