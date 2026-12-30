import json
from pathlib import Path

import numpy as np
import pytest

from mrelay.character import hair

CENTER = (0.0, 0.2, 5.5)
FLOW = [[[x * (1 + 0.1 * k), -0.6 - 0.05 * k, 6.5 - k * 0.4] for k in range(5)] for x in (-0.6, 0.0, 0.6)]


def closed(faces):
    sides = {}
    for face in faces:
        assert len(face) == 4
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            key = tuple(sorted((a, b)))
            sides[key] = sides.get(key, 0) + 1
    return set(sides.values()) == {2}


def test_branches_part_before_their_points():
    tips, splits = hair.rhythm([3, 4, 3], deep=0.5, shallow=0.8, seed=2)
    assert len(tips) == 10 and len(splits) == 9
    between, inside = [splits[2], splits[6]], [s for i, s in enumerate(splits) if i not in (2, 6)]
    assert max(between) < min(inside)
    widths = [t["width"] for t in tips]
    assert np.std(widths) / np.mean(widths) > 0.1  # even locks look like a comb


def test_a_panel_is_whole_above_and_cut_below():
    tips, splits = hair.rhythm([2, 3], deep=0.55, shallow=0.8, seed=1)
    sheet = hair.panel(FLOW, tips, splits)
    verts, faces, _, measured, edges = hair.piece(
        sheet["lines"], sheet["clumps"], center=CENTER, seams=sheet["seams"]
    )
    assert closed(faces) and np.isfinite(verts).all()
    assert measured["clumps"] == 5
    (_, left), (right, _) = edges[0][:2], edges[1][:2]
    assert np.allclose(left[:8], right[:8])  # neighbours share their line from the root
    assert np.linalg.norm(left[-1] - right[-1]) > 0.05


def test_an_end_follows_the_line_drawn_for_it():
    path = [
        [0.3, -0.75, 5.7],
        [0.5, -0.8, 5.2],
        [0.6, -0.8, 4.6],
        [0.35, -0.8, 4.2],
    ]  # out, then back in: a J
    tips = [{"width": 1}, {"width": 1, "path": path, "wide": 0.3}]
    sheet = hair.panel(FLOW, tips, [0.5])
    how = {"center": CENTER, "seams": sheet["seams"]}
    verts, faces, _, _, edges = hair.piece(sheet["lines"], sheet["clumps"], **how)
    assert closed(faces) and np.isfinite(verts).all()
    left, right = edges[1]
    middle = (left + right) / 2
    assert np.allclose(middle[-1], path[-1], atol=0.02)
    assert middle[:, 0].max() > middle[-1, 0] + 0.15  # it swings out before it curls in
    assert np.allclose(edges[0][1][:6], left[:6])  # above the split it is still one piece
    assert np.abs(np.diff(middle, axis=0, n=2)).max() < 0.12  # and no kink where the line takes over


def test_hug_draws_a_line_onto_the_head_and_lets_go_below():
    def ball(p):
        out = np.asarray(p, float) / np.linalg.norm(p)
        return out, out

    line = [[1.5, 0, 0.8], [1.6, 0, 0.3], [1.5, 0, -0.2], [1.5, 0, -1.0], [1.5, 0, -2.0]]
    laid = hair.hug(line, ball, 0.05, 0.1, until=0.4)
    far = np.linalg.norm(laid, axis=1) - 1
    assert far[:2].max() <= 0.1001 and far[:2].min() >= 0.0499
    assert np.allclose(laid[-1], line[-1])


def test_the_uncut_plate_is_lighter_and_closed():
    verts, faces, *_ = hair.plate(FLOW, center=CENTER)
    assert closed(faces) and len(verts) < 150


def test_a_lock_forks_and_keeps_its_root():
    path = [[0.8, 1.0, 5.0], [0.9, 1.3, 4.2], [1.0, 1.4, 3.4], [0.8, 1.3, 2.9]]
    sheet = hair.lock(CENTER, path, 0.3, tips=2)
    assert len(sheet["clumps"]) == 2
    root = np.mean([line[0] for line in sheet["lines"]], axis=0)
    assert np.allclose(root, path[0], atol=0.02)


def test_wrong_number_of_splits_is_named():
    with pytest.raises(ValueError, match="分叉"):
        hair.panel(FLOW, [{}, {}, {}], [0.5])


def test_restyle_keeps_what_is_above_the_pivot():
    path = Path(hair.__file__).parent / "assets" / "hair" / "long_parted.json"
    style = json.loads(path.read_text(encoding="utf-8"))
    short = hair.restyle(style, length=0.6)
    old = style["pieces"]["Hair.Back"]["panels"][0]["guides"][1]
    new = short["Hair.Back"]["panels"][0]["guides"][1]
    assert new[2] == pytest.approx(old[2])
    assert new[-1][2] > old[-1][2] + 0.5
    drawn = [
        t["path"][-1][2] for x in (style["pieces"], short) for t in x["Hair.Back"]["panels"][0]["tips"][:1]
    ]
    assert drawn[1] > drawn[0] + 0.5  # the drawn ends move along


def test_a_lock_pointing_straight_away_from_the_head_has_width():
    sheet = hair.lock((0, 0, 0), [[1, 0, 0], [2, 0, 0], [3, 0, 0]], 0.2)
    left, right = np.array(sheet["lines"])
    assert np.linalg.norm(left - right, axis=1).min() > 0.05
    assert closed(hair.piece(sheet["lines"], sheet["clumps"], center=(0, 0, 0))[1])
