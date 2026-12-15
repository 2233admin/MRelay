"""Pointer path choreography and step narration (pure, no bpy)."""

import random

import pytest
from interaction import logic


def _points(rng, count):
    return [(rng.uniform(-500, 500), rng.uniform(-500, 500)) for _ in range(count)]


@pytest.mark.parametrize("seed", range(25))
def test_two_point_path_matches_drag_point(seed):
    rng = random.Random(seed)
    a, b = _points(rng, 2)
    t = rng.uniform(-0.5, 1.5)
    assert logic.choreograph([a, b], t) == pytest.approx(logic.drag_point(a, b, t))


@pytest.mark.parametrize("seed", range(25))
def test_path_starts_and_ends_on_its_ends_and_hits_waypoints(seed):
    rng = random.Random(seed)
    path = _points(rng, rng.randint(2, 8))
    legs = len(path) - 1
    assert logic.choreograph(path, 0.0) == pytest.approx(path[0])
    assert logic.choreograph(path, 1.0) == pytest.approx(path[-1])
    for k, waypoint in enumerate(path):
        assert logic.choreograph(path, k / legs) == pytest.approx(waypoint)


def test_single_point_and_empty_path():
    assert logic.choreograph([(3, 4)], 0.7) == (3.0, 4.0)
    with pytest.raises(ValueError):
        logic.choreograph([], 0.5)


@pytest.mark.parametrize("seed", range(25))
def test_narration_is_bounded_and_names_the_result(seed):
    rng = random.Random(seed)
    label = "语" * rng.randint(0, 300)
    message = "错" * rng.randint(0, 400)
    done = logic.narration(label or "操作", True, message)
    failed = logic.narration(label or "操作", False, message)
    assert len(done) <= logic.NARRATION_LIMIT
    assert done.endswith("：完成")
    assert len(failed) <= logic.NARRATION_LIMIT
    assert failed.endswith("未完成") or "：未完成，" in failed


def test_narration_failure_reason_is_flattened():
    text = logic.narration("移动", False, "物体\n不存在")
    assert text == "移动：未完成，物体 不存在"


def test_only_non_human_actors_narrate_and_never_demo_controls():
    assert logic.should_narrate("observe.objects", "agent")
    assert logic.should_narrate("geometry.add_primitive", "mcp")
    assert not logic.should_narrate("observe.objects", "human")
    assert not logic.should_narrate("interaction.play", "agent")
