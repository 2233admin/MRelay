"""Theme collection plans: the original validator, property-checked. Pure Python."""

import copy
import json
import random

import pytest

from mrelay.agent.themes import logic

EXAMPLE = {
    "style": "Industrial modules, metre scale",
    "assumptions": ["Static scene"],
    "slots": [
        {
            "id": "module",
            "name": "Wall module",
            "kind": "model",
            "route": "parametric",
            "recipe": "box",
            "size": [4, 0.2, 3],
            "sample": True,
        },
        {
            "id": "arm",
            "name": "Arm",
            "kind": "model",
            "route": "parametric",
            "recipe": "mechanical_arm",
            "size": [1, 1, 2],
            "capabilities": ["mechanical"],
            "dependencies": ["module"],
        },
    ],
    "scenes": [
        {
            "id": "ws",
            "name": "Workstation",
            "assembly": True,
            "instances": [
                {"id": "wall-1", "slot_id": "module"},
                {"id": "arm-1", "slot_id": "arm", "location": [0, 2, 0]},
            ],
        }
    ],
}


def test_example_parses_and_round_trips():
    plan = logic.ThemePlan.parse(copy.deepcopy(EXAMPLE))
    assert len(plan.slots) == 2 and len(plan.scenes) == 1
    again = logic.ThemePlan.parse(json.loads(json.dumps(plan.to_dict())))
    assert again.digest == plan.digest


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p["slots"][0].update(kind="sound"),
        lambda p: p["slots"][0].update(route="teleport"),
        lambda p: p["slots"][0].update(id="bad id!"),
        lambda p: p["slots"][0].update(size=[0, 1, 1]),
        lambda p: p["slots"][0].update(capabilities=["flying"]),
        lambda p: p["slots"].append(dict(p["slots"][0])),
        lambda p: p["slots"][1].update(dependencies=["arm"]),
        lambda p: p["slots"][0].update(route="reuse", asset_id=""),
        lambda p: p["scenes"][0]["instances"].append({"id": "x", "slot_id": "ghost"}),
        lambda p: p.update(extra=1),
    ],
)
def test_invalid_plans_are_refused(mutate):
    raw = copy.deepcopy(EXAMPLE)
    mutate(raw)
    with pytest.raises(ValueError):
        logic.ThemePlan.parse(raw)


@pytest.mark.parametrize("seed", range(20))
def test_random_slot_counts_within_limits(seed):
    rng = random.Random(seed)
    count = rng.randint(1, 64)
    raw = copy.deepcopy(EXAMPLE)
    raw["slots"] = [
        {"id": f"s{i}", "name": f"S{i}", "kind": "model", "route": "parametric", "recipe": "box"}
        for i in range(count)
    ]
    raw["scenes"] = []
    assert len(logic.ThemePlan.parse(raw).slots) == count


def test_slot_count_over_limit_is_refused():
    raw = copy.deepcopy(EXAMPLE)
    raw["slots"] = [{"id": f"s{i}", "name": "S", "kind": "model", "route": "parametric"} for i in range(65)]
    raw["scenes"] = []
    with pytest.raises(ValueError):
        logic.ThemePlan.parse(raw)
