import json

import pytest

from conftest import PACKAGE
from mrelay.recipe import logic

BUNDLED = sorted((PACKAGE / "recipe" / "library").glob("*.json"))


@pytest.mark.parametrize("path", BUNDLED, ids=lambda p: p.stem)
def test_bundled_recipes_expand_at_every_sample(path):
    recipe = logic.parse(path.read_text(encoding="utf-8"))
    assert recipe["name"] == path.stem
    for values in logic.sample(recipe, 12, 3, {}):
        logic.check(recipe, values)
        assert '"=' not in json.dumps(logic.expand(recipe, values))


def test_samples_cover_the_range_and_repeat_for_a_seed():
    recipe = {
        "params": {"h": {"min": 0.0, "max": 1.0, "default": 0.5}, "c": {"choices": [1, 2], "default": 1}}
    }
    sets = logic.sample(recipe, 10, 1, {})
    assert sorted(int(s["h"] * 10) for s in sets) == list(range(10))
    assert {s["c"] for s in sets} == {1, 2}
    assert sets == logic.sample(recipe, 10, 1, {})
    assert {s["h"] for s in logic.sample(recipe, 3, 1, {"h": 0.25})} == {0.25}


@pytest.mark.parametrize(
    "text", ["__import__('os')", "h.real", "(lambda: 1)()", "2 ** 999", "[x for x in h]", "missing"]
)
def test_expressions_are_arithmetic_only(text):
    with pytest.raises(ValueError):
        logic.evaluate(text, {"h": 2})


def test_repeat_and_when():
    recipe = {
        "let": {"w": "=n*2"},
        "steps": [{"repeat": "=n", "as": "i", "steps": [{"x": "=i+w", "when": "=i > 0"}]}],
    }
    assert logic.expand(recipe, {"n": 3}) == [{"x": 7}, {"x": 8}]
