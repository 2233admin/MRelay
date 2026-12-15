"""Property checks for the scene-build spec. Pure Python: no bpy."""

import json
import random

import pytest
from agent.build import logic


def _spec(rng: random.Random, count: int) -> str:
    items = []
    for index in range(count):
        items.append(
            {
                "name": f"part_{index}",
                "shape": rng.choice(logic.SHAPES),
                "size": [rng.uniform(0.01, 10) for _ in range(3)],
                "location": [rng.uniform(-100, 100) for _ in range(3)],
                "rotation": [rng.uniform(-3, 3) for _ in range(3)],
                "collection": rng.choice(["", "Walls", "Props"]),
                "color": [rng.random() for _ in range(3)],
            }
        )
    return json.dumps({"items": items})


def test_random_valid_specs_parse_in_order():
    rng = random.Random(5)
    for _ in range(100):
        count = rng.randint(1, 40)
        items = logic.parse_items(_spec(rng, count))
        assert [i.name for i in items] == [f"part_{k}" for k in range(count)]


def test_the_item_limit_is_inclusive():
    rng = random.Random(6)
    assert len(logic.parse_items(_spec(rng, logic.MAX_ITEMS))) == logic.MAX_ITEMS
    with pytest.raises(ValueError):
        logic.parse_items(_spec(rng, logic.MAX_ITEMS + 1))


@pytest.mark.parametrize(
    "item",
    [
        {"name": "a", "size": [0, 1, 1]},
        {"name": "a", "size": [1001, 1, 1]},
        {"name": "a", "location": [20000, 0, 0]},
        {"name": "a", "shape": "teapot"},
        {"name": "a", "color": [2, 0, 0]},
        {"name": "a", "rotation": [1, 1, 1e9]},
        {"name": "a", "script": "x"},
        {"name": ""},
        {"name": "a", "collection": "c" * 64},
    ],
)
def test_out_of_range_or_unknown_fields_are_refused(item):
    with pytest.raises(ValueError):
        logic.parse_items(json.dumps({"items": [item]}))


def test_duplicate_names_are_refused():
    with pytest.raises(ValueError):
        logic.parse_items(json.dumps({"items": [{"name": "a"}, {"name": "a"}]}))


def test_defaults_fill_missing_fields():
    (item,) = logic.parse_items(json.dumps({"items": [{"name": "a"}]}))
    assert item.shape == "box" and item.size == (1.0, 1.0, 1.0) and item.color is None
