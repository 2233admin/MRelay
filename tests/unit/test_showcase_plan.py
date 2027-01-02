"""展示模板的分镜：穿着衣服、不漏件、每件最后都变成成品。"""

import importlib.util
import itertools
import pathlib

import pytest

pytest.importorskip("PIL")
spec = importlib.util.spec_from_file_location(
    "show", pathlib.Path(__file__).parents[2] / "tools" / "showcase" / "show.py"
)
show = importlib.util.module_from_spec(spec)
spec.loader.exec_module(show)


def part(name, low=(-50, -50, 100), high=(50, 50, 300)):
    return dict(name=name, low=list(low), high=list(high))


PARTS = [part("body"), part("dress"), part("hair.back", (-60, 20, 0)), part("hair.front"), part("bow")]
CFG = {
    "脸": ["body"],
    "身": ["body"],
    "衣": ["dress"],
    "步": [{"名": "hair", "件": ["hair.back", "hair.front"]}, {"名": "bow", "件": ["bow"]}],
}


def test_body_is_never_shown_without_clothes():
    for shot in show.plan(CFG, PARTS):
        assert shot["Show"][0][0] == shot["Show"][1][0] == show.DONE


def test_everything_ends_as_the_finished_model():
    shots = show.plan(CFG, PARTS)
    assert shots[-1]["Show"] == [[show.DONE, 1]] * len(PARTS)
    grown = [s["Show"] for s in shots if s["text"] == "bow"]
    assert all(s[2] == [show.DONE, 1] for s in grown)
    assert grown[-1][4] == [show.DONE, 1]


def test_missing_clothes_or_unlisted_part_stops():
    with pytest.raises(SystemExit, match="衣服"):
        show.plan(dict(CFG, 衣=["coat"]), PARTS)
    with pytest.raises(SystemExit, match="belt"):
        show.plan(CFG, [*PARTS, part("belt")])


def test_growth_goes_forward_only():
    steps = [show.growth(i / 50) for i in range(51)]
    assert all(a[0] <= b[0] and a[1] <= b[1] for a, b in itertools.pairwise(steps))
    assert steps[0][0] == 0
    assert steps[-1] == (show.DONE, 1)
