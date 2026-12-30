import json
import math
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
    with pytest.raises(ValueError):
        logic.folder(tmp_path, "../x")
