"""Property checks for the scene-tidy rules. Pure Python: no bpy."""

import random

from agent.tidy import logic


def _box(rng: random.Random, *, around_origin: bool) -> tuple[tuple, tuple]:
    low, high = [], []
    for _ in range(3):
        a, b = sorted(rng.uniform(-5, 5) for _ in range(2))
        if around_origin:
            a, b = min(a, -0.1), max(b, 0.1)
        elif a <= 0.0 <= b:
            a, b = a + 20.0, b + 20.0
        low.append(a)
        high.append(b)
    return tuple(low), tuple(high)


def test_origin_inside_the_box_is_kept():
    rng = random.Random(1)
    for _ in range(300):
        low, high = _box(rng, around_origin=True)
        assert not logic.origin_outside(low, high)


def test_origin_outside_the_box_is_moved():
    rng = random.Random(2)
    for _ in range(300):
        low, high = _box(rng, around_origin=False)
        assert logic.origin_outside(low, high)


def test_origin_just_inside_the_margin_counts_as_on_the_box():
    # margin is max(5% of the largest side, 1 cm); a box starting 0.5 cm past the origin is still "on" it
    assert not logic.origin_outside((0.005, -1, -1), (1, 1, 1))
    assert logic.origin_outside((0.2, -1, -1), (1, 1, 1))


def test_centre_is_the_middle_of_the_box():
    rng = random.Random(3)
    for _ in range(100):
        points = [tuple(rng.uniform(-3, 3) for _ in range(3)) for _ in range(rng.randint(1, 20))]
        centre = logic.centre_of(points)
        for axis in range(3):
            low = min(p[axis] for p in points)
            high = max(p[axis] for p in points)
            assert abs(centre[axis] - (low + high) / 2) < 1e-12


def test_holder_needs_two_geometry_parts_and_no_group_or_animation():
    assert logic.is_holder("EMPTY", ["MESH", "CURVE"], grouped=False, animated=False, constrained=False)
    assert not logic.is_holder("EMPTY", ["MESH"], grouped=False, animated=False, constrained=False)
    assert not logic.is_holder("EMPTY", ["MESH", "LIGHT"], grouped=False, animated=False, constrained=False)
    assert not logic.is_holder("EMPTY", ["MESH", "MESH"], grouped=True, animated=False, constrained=False)
    assert not logic.is_holder("EMPTY", ["MESH", "MESH"], grouped=False, animated=True, constrained=False)
    assert not logic.is_holder("EMPTY", ["MESH", "MESH"], grouped=False, animated=False, constrained=True)
    assert not logic.is_holder("MESH", ["MESH", "MESH"], grouped=False, animated=False, constrained=False)


def test_recentre_refuses_shared_linked_parented_constrained_animated_or_measuring_meshes():
    base = dict(
        kind="MESH",
        users=1,
        linked=False,
        children=0,
        constrained=False,
        animated=False,
        modifiers=["BEVEL"],
        has_vertices=True,
    )
    assert logic.can_recentre(**base)
    for change in (
        {"users": 2},
        {"linked": True},
        {"children": 1},
        {"constrained": True},
        {"animated": True},
        {"modifiers": ["ARRAY"]},
        {"has_vertices": False},
        {"kind": "CURVE"},
    ):
        assert not logic.can_recentre(**{**base, **change}), change
