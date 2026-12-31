import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))
from mrelay.character.graded import Grade, graded
from mrelay.tailor import pattern as paper

MAID = json.loads((Path(__file__).parents[2] / "research/garment/maid/maid.json").read_text(encoding="utf-8"))
SLIM = {
    "bust": 0.802, "waist": 0.492, "hip": 0.907, "back length": 0.31, "front length": 0.356,
    "waist height": 1.095, "hip depth": 0.229, "bust points": 0.178, "bust drop": 0.184,
    "under bust": 0.549, "front bust": 0.428, "back width": 0.333, "arm length": 0.373,
    "wrist": 0.114, "upper arm": 0.218, "head": 0.503,
}  # fmt: skip


def test_for_its_own_body_a_pattern_stays_as_it_is():
    same = graded(MAID, MAID["size"])
    assert json.dumps(_rounded(same)) == json.dumps(_rounded(MAID))


def _rounded(v):
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_rounded(x) for x in v]
    return round(float(v), 6) if isinstance(v, int | float) and not isinstance(v, bool) else v


@pytest.mark.parametrize("by", [0.8, 1.15])
def test_a_body_of_another_scale_gets_everything_in_that_scale(by):
    told = graded(MAID, {k: v * by for k, v in MAID["size"].items()})
    for name, piece in MAID["pieces"].items():
        for k in ("at", "z"):
            if k in piece.get("place", {}):
                assert told["pieces"][name]["place"][k] == pytest.approx(piece["place"][k] * by, rel=0.02), (
                    name
                )


def test_seams_between_graded_pieces_still_match():
    for i, ((a, b), (c, d)) in enumerate(zip(*map(_whole_seams, (MAID, graded(MAID, SLIM))), strict=True)):
        if abs(a / b - 1) < 0.01:  # sewn edge to edge, not gathered
            assert c / d == pytest.approx(a / b, abs=0.04), i


def _whole_seams(told):
    """[length, length] of each seam, those that run on along one edge taken together."""
    plan, out = paper.Pattern(told), {}
    for (a, _), pair in zip(plan.seams, plan.seam_lengths(), strict=True):
        out.setdefault((a[0], a[1]), []).append(pair)
    return [tuple(map(sum, zip(*v, strict=True))) for v in out.values()]


def test_levels_keep_their_order_and_the_pattern_given_is_not_touched():
    kept = json.dumps(MAID)
    graded(MAID, SLIM)
    assert json.dumps(MAID) == kept
    grade = Grade(MAID["size"], SLIM)
    levels = [grade.height(z / 20) for z in range(34)]
    assert levels == sorted(levels)


def test_a_pattern_without_its_size_is_refused():
    with pytest.raises(ValueError, match="size"):
        graded({"pieces": {}}, SLIM)
