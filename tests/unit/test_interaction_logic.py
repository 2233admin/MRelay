import pytest
from interaction import logic


def test_speed_mapping():
    assert logic.speed_factor("2") == (2.0, False)
    assert logic.speed_factor("step") == (1.0, True)
    assert logic.speed_factor("bogus") == (1.0, False)


def test_visible_steps_keeps_latest_per_role_in_order():
    roles = ["建模", "摄影", "建模", "灯光", "复核", "摄影", "导出"]
    assert logic.visible_steps(roles, 5) == [2, 3, 4, 5]
    assert logic.visible_steps(roles, 6) == [2, 3, 4, 5, 6]


def test_visible_steps_property():
    roles = [logic.ROLES[i % len(logic.ROLES)] for i in range(40)]
    for index in range(len(roles)):
        found = logic.visible_steps(roles, index)
        assert found == sorted(found) and len(found) <= len(logic.ROLES)
        assert all(i <= index for i in found)
        assert len({roles[i] for i in found}) == len(found)


def test_drag_point_endpoints_and_midpoint():
    assert logic.drag_point((0, 0), (2, 4), 0) == (0, 0)
    assert logic.drag_point((0, 0), (2, 4), 1) == (2, 4)
    assert logic.drag_point((0, 0), (2, 4), 0.5) == (1, 2)
    assert logic.drag_point((0, 0), (2, 4), 9) == (2, 4)


def test_pointer_tip_is_first_vertex_and_has_three_points():
    points = logic.pointer((2, 2), (20, 20))
    assert len(points) == 3 and points[0] == (2, 2)


def test_advance_phase_is_clamped():
    assert logic.advance_phase(0.0, 0.5, 2.0, 2.0) == pytest.approx(0.5)
    assert logic.advance_phase(0.9, 10, 1.0, 1.0) == 1.0


def test_next_step_stops_at_end_and_in_step_mode():
    assert logic.next_step(0, 3, 1.0, True, False) == 1
    assert logic.next_step(2, 3, 1.0, True, False) is None
    assert logic.next_step(0, 3, 1.0, True, True) is None
    assert logic.next_step(0, 3, 0.5, True, False) is None
    assert logic.next_step(0, 3, 1.0, False, False) is None


def test_new_objects_sorted_by_name_and_skip_known():
    assert logic.new_objects({1}, {1: "Cube", 2: "Light", 3: "Cam"}) == [3, 2]


def test_clean_message_limits_length_and_falls_back():
    assert logic.clean_message("  a   b ", "x") == "a b"
    assert logic.clean_message("   ", "fallback") == "fallback"
    assert len(logic.clean_message("字" * 500, "x")) == logic.MESSAGE_LIMIT


def test_role_default():
    assert logic.role_or_default("bogus") == logic.DEFAULT_ROLE
