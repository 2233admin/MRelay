# SPDX-License-Identifier: GPL-3.0-only
import re
from itertools import pairwise

import numpy as np
import pytest

from mrelay.tailor import blocks, paper
from mrelay.tailor.curve import length
from mrelay.tailor.pattern import Pattern

SIZE = {
    "bust": 0.84, "waist": 0.66, "hip": 0.91, "back length": 0.38,
    "arm length": 0.52, "wrist": 0.15, "waist height": 1.0,
}  # fmt: skip
PRINCESS = {
    "do": "cut", "piece": "Front *", "from": "bust", "to": "front",
    "into": ["Front side *", "Front middle *"], "edge": "princess",
}  # fmt: skip
FOLD = {"do": "unfold", "piece": "Front middle *", "into": "Front middle"}


def plan(*steps, **more):
    return Pattern({"size": SIZE, "draft": list(steps), **more})


def area(edges):
    x, y = np.vstack([c[:-1] for _, c in edges]).T
    return (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() / 2


def around(p, edge):
    return sum(
        length(c) for piece, edges in p.outline.items() for e, c in edges if e.rstrip(" 0123456789") == edge
    )


def test_the_bodice_follows_the_bunka_formulas():
    """The published numbers for a bust of 84 and 12 cm of ease."""
    made = blocks.bodice(SIZE)
    front, back = made["front"], made["back"]
    side = [next(c for e, c in half if e == "side")[-1] for half in (front, back)]
    assert side[0][0] + side[1][0] == pytest.approx(0.84 / 2 + 0.06)  # B/2 + 6 across the bust line
    assert 0.38 - side[1][1] == pytest.approx(0.84 / 12 + 0.137)  # the depth of the armhole
    neck = next(c for e, c in front if e == "neck")
    assert neck[0][0] == pytest.approx(0.84 / 24 + 0.034)
    assert neck[0][1] - neck[-1][1] == pytest.approx(0.84 / 24 + 0.039)
    a, b = (next(c for e, c in front if e == n) for n in ("bust <", "bust >"))
    p, q = a[0] - a[-1], b[-1] - b[0]
    assert np.degrees(np.arccos(p @ q / np.linalg.norm(p) / np.linalg.norm(q))) == pytest.approx(84 / 4 - 2.5)
    waist = sum(length(c) for half in (front, back) for e, c in half if e == "waist")
    assert waist == pytest.approx(0.66 / 2 + 0.03, abs=0.002)  # W/2 + 3


FULL = {**SIZE, "bust": 0.93, "waist": 0.60, "under bust": 0.66, "bust points": 0.2, "upper arm": 0.27}


def test_a_full_bust_gets_its_cloth_in_front_and_leaves_the_frame_alone():
    """Full bust adjustment: the bust is wider by the cup, back and shoulders stay those of the frame."""
    frame = blocks.bodice({**SIZE, "bust": 0.785, "waist": 0.60, "bust points": 0.2})
    full = blocks.bodice({k: v for k, v in FULL.items() if k != "upper arm"})
    long = {n: {e: length(c) for e, c in made["back"]} for n, made in (("a", frame), ("b", full))}
    assert long["b"]["neck"] == pytest.approx(long["a"]["neck"])
    side = [sum(dict(m[half])["side"][-1][0] for half in ("front", "back")) for m in (frame, full)]
    assert side[1] - side[0] == pytest.approx((0.93 - 0.785) / 2)

    def opened(made):
        a, b = (next(c for e, c in made["front"] if e == n) for n in ("bust <", "bust >"))
        p, q = a[0] - a[-1], b[-1] - b[0]
        return np.degrees(np.arccos(p @ q / np.linalg.norm(p) / np.linalg.norm(q)))

    assert opened(full) > opened(frame) + 10


def test_an_arm_goes_through_the_armhole_and_the_sleeve():
    p = Pattern({"size": FULL, "draft": [{"do": "bodice"}, {"do": "sleeve"}]})
    assert around(p, "armhole") / 2 >= 0.27 + blocks.ARMHOLE - 1e-6
    ring = np.vstack([c for _, c in p.outline["Sleeve L"]])
    assert np.ptp(ring[:, 0]) >= 0.27 + 0.049
    with pytest.raises(ValueError, match="袖肥"):
        blocks.sleeve(FULL, 0.15, 0.15)


def test_a_frill_finds_the_drafted_armhole_on_both_sides():
    frill = {"on": ["Front *.armhole[0.5:1]", "Back *.armhole[0.5:1]"], "ratio": 2, "high": 0.05}
    fold = {"do": "unfold", "piece": "Back *", "into": "Back"}
    steps = [{"do": "bodice", "darts": {"center back": 0}}, PRINCESS, FOLD, fold]
    p = plan(*steps, frills={"Cap *": frill})
    for side in "LR":
        both = [*p.seams, *(seam[::-1] for seam in p.seams)]
        on = [b for a, b in both if a[:2] == ("Cap " + side, "bottom")]
        high = [p.edge(n, e) for n, e, *_ in on]
        assert {n for n, *_ in on} <= {"Front middle", f"Front side {side}", "Back"}
        assert all(np.sign(c[:, 0].mean()) == (1 if side == "L" else -1) for c in high)
    left, right = (length(p.edge("Cap " + s, "bottom")) for s in "LR")
    assert left == pytest.approx(right)


def test_a_drafted_dress_sews_itself_and_every_seam_fits():
    p = plan({"do": "bodice"}, {"do": "sleeve"}, {"do": "skirt"})
    for (a, b), (x, y) in zip(p.seams, p.seam_lengths(), strict=True):
        assert abs(x - y) < (0.06 * y if "cap" in a[1] else 0.0025), (a, b)
    assert {a[1] for a, _ in p.seams} >= {"side", "cap front", "cap back", "under front", "bust <", "center"}


@pytest.mark.parametrize("ease", [0.02, 0.05])
def test_the_cap_is_longer_than_its_armhole_by_the_ease(ease):
    made = dict(blocks.sleeve(SIZE, 0.21, 0.22, ease))
    assert length(made["cap front"]) == pytest.approx(0.21 * (1 + ease), abs=1e-4)
    assert length(made["cap back"]) == pytest.approx(0.22 * (1 + ease), abs=1e-4)


def test_turning_a_dart_keeps_the_cloth_and_the_other_edges():
    before, after = (
        plan({"do": "bodice"}, *steps)
        for steps in ([], [{"do": "turn", "piece": "Front *", "dart": "bust", "to": "shoulder"}])
    )
    # rounding the closed armhole takes a sliver, nothing else changes
    assert area(after.outline["Front L"]) == pytest.approx(area(before.outline["Front L"]), rel=0.007)
    for edge in ("side", "neck", "center"):
        assert length(after.edge("Front L", edge)) == pytest.approx(length(before.edge("Front L", edge)))
    names = [e for e, _ in after.outline["Front L"]]
    assert names.count("armhole") == 1
    assert {"shoulder 1", "bust <", "bust >", "shoulder 2"} <= set(names)


def test_a_skirt_dart_turned_into_the_hem_becomes_flare():
    one = {"do": "turn", "piece": "Skirt front *", "dart": "front 1", "to": "hem", "at": 0.4, "fill": True}
    straight, flared = plan({"do": "skirt"}), plan({"do": "skirt"}, one)
    assert "front 1 <" not in dict(flared.outline["Skirt front L"])
    assert around(flared, "hem") > around(straight, "hem") + 0.05
    assert around(flared, "waist") == pytest.approx(around(straight, "waist"), abs=0.004)


def test_a_princess_line_takes_both_darts_and_the_armhole_is_still_one_edge():
    p = plan({"do": "bodice"}, PRINCESS, FOLD, {"do": "sleeve"})
    assert {"Front side L", "Front side R", "Front middle"} <= set(p.outline)
    assert not any("bust" in e or e.startswith("front ") for n in p.outline for e, _ in p.outline[n])
    sewn = [(a, b) for a, b in p.seams if a[:2] == ("Sleeve L", "cap front")]
    assert {b[0] for _, b in sewn} == {"Front side L", "Front middle"}
    # the parts of the cap follow one another without a gap, each as long as its piece of armhole
    shares = sorted(a[2:] for a, _ in sewn)
    assert shares[0][0] == 0 and shares[-1][1] == 1 and all(x[1] == y[0] for x, y in pairwise(shares))
    # and the crown, the upper half of the cap, goes to the middle piece, which reaches the shoulder
    crown = next(b[0] for a, b in sewn if a[2] == 0)
    assert crown == "Front middle"


def test_a_part_can_be_thrown_away_with_its_seams():
    top = {"do": "cut", "piece": "Front *", "from": "side@0.95", "to": "center@0.4", "into": ["Low *", None]}
    p = plan({"do": "bodice"}, top)
    assert "Low L" in p.outline
    assert max(c[:, 1].max() for _, c in p.outline["Low L"]) < 0.36
    assert not any("shoulder" in (a[1], b[1]) for a, b in p.seams)


@pytest.mark.parametrize(("top", "bottom"), [(0, 0.3), (0.2, 0.2), (0.25, 0)])
def test_spreading_adds_what_was_asked_for(top, bottom):
    step = {
        "do": "spread",
        "piece": "Sleeve *",
        "from": "cuff",
        "to": "cap front",
        "top": bottom,
        "bottom": top,
    }
    band = {"do": "band", "name": "Strip", "on": ["Sleeve L.cuff"], "high": 0.3}
    p = plan({"do": "bodice"}, {"do": "sleeve"}, band)
    before = {e: length(c) for e, c in p.outline["Strip"]}
    step = {**step, "piece": "Strip", "from": "bottom", "to": "top"}
    after = {e: length(c) for e, c in plan({"do": "bodice"}, {"do": "sleeve"}, band, step).outline["Strip"]}
    assert after["bottom"] == pytest.approx(before["bottom"] + bottom, abs=0.006)
    assert after["top"] == pytest.approx(before["top"] + top, abs=0.006)
    assert after["end 1"] == pytest.approx(before["end 1"], abs=1e-3)


def test_pleats_are_sewn_shut_and_the_waist_stays_as_long():
    band = {"do": "band", "name": "Skirt", "on": ["Front L.waist"], "high": 0.4}
    pleats = {"do": "pleats", "piece": "Skirt", "edge": "bottom", "to": "top", "count": 4, "deep": 0.06}
    p = plan({"do": "bodice"}, band, pleats)
    edges = dict(p.outline["Skirt"])
    shown = sum(length(c) for e, c in edges.items() if re.fullmatch(r"bottom \d", e))
    assert shown == pytest.approx(around(plan({"do": "bodice"}, band), "bottom"), abs=1e-3)
    assert length(edges["top"]) == pytest.approx(shown + 4 * 0.06, abs=1e-3)
    assert sum(a[1].endswith("<") and a[0] == "Skirt" for a, _ in p.seams) == 4


@pytest.mark.parametrize(
    ("steps", "said"),
    [
        ([{"do": "hem"}], "没有 hem"),
        ([{"do": "turn", "piece": "Front *", "dart": "bust"}], "没有板片"),
        ([{"do": "bodice"}, {"do": "turn", "piece": "Front *", "dart": "nose", "to": "neck"}], "没有省 nose"),
        ([{"do": "bodice"}, {"do": "unfold", "piece": "Back *", "into": "Back"}], "对折"),
        ([{"do": "bodice", "ease": -0.2}], "松量"),
    ],
)
def test_a_wrong_step_is_named(steps, said):
    with pytest.raises(ValueError, match=said):
        plan(*steps)


def test_a_paper_piece_has_its_allowance_all_round():
    p = plan({"do": "bodice"}, PRINCESS, FOLD, {"do": "sleeve"})
    for one in paper.sheets(p):
        ring = np.vstack([one.sew, one.sew[:1]])
        a, e = ring[:-1], np.diff(ring, axis=0)
        near = []
        for q in one.cut:
            t = np.clip(((q - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-18), 0, 1)
            near.append(np.linalg.norm(q - a - t[:, None] * e, axis=1).min())
        assert min(near) > 0.0085, one.title
        assert np.median(near) == pytest.approx(0.01, abs=1e-3)
        assert one.notches
    titles = {one.title: one.times for one in paper.sheets(p)}
    assert titles["Front side"] == 2 and titles["Front middle"] == 1


def test_only_a_hem_is_turned_back():
    one = next(s for s in paper.sheets(plan({"do": "skirt"})) if s.title == "Skirt front")
    assert one.sew[:, 1].min() - one.cut[:, 1].min() == pytest.approx(0.03, abs=1e-3)
    assert one.cut[:, 1].max() - one.sew[:, 1].max() < 0.015


def test_the_files_are_at_true_size():
    pieces = paper.sheets(plan({"do": "skirt"}))
    placed, tall = paper.laid(pieces, 1.45)
    page, count = paper.pdf(placed, (1.45, tall))
    assert count == 1 and f"/MediaBox [0 0 {1.45 / 0.0254 * 72:.2f}".encode() in page
    tiled, count = paper.pdf(placed, (1.45, tall), "A4")
    assert tiled.count(b"/Type /Page ") == count > 8
    text = paper.dxf(pieces, "裙")
    text.encode("ascii")
    assert text.count("\nBLOCK\n") == 2 and "Quantity: 2" in text
    xs = [float(v) for v in re.findall(r"\nVERTEX\n8\n14\n10\n(\S+)", text)]
    assert max(xs) == pytest.approx(1000 * max(s.sew[:, 0].max() for s in pieces), abs=0.01)


def test_a_seam_that_neither_fits_nor_gathers_is_reported():
    strip = lambda long: {"shape": {"kind": "strip", "long": long, "high": 0.1}}  # noqa: E731
    p = Pattern({"pieces": {"A": strip(0.30), "B": strip(0.33)}, "seams": [["A.top", "B.bottom"]]})
    assert "10%" in paper.faults(p)[0]
    even = Pattern({"pieces": {"A": strip(0.30), "B": strip(0.30)}, "seams": [["A.top", "B.bottom"]]})
    assert paper.faults(even) == []
