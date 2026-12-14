import itertools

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


def _counting(measure):
    calls = []

    def counted(text):
        calls.append(text)
        return measure(text)

    return counted, calls


def test_truncate_keeps_short_text_with_one_measure():
    measure, calls = _counting(len)
    assert logic.truncate("abc", 10, measure) == "abc" and len(calls) == 1


def test_truncate_is_longest_fitting_prefix_with_ellipsis():
    text = "字" * 240
    for width in range(0, 260):
        out = logic.truncate(text, width, len)
        if width >= 240:
            assert out == text
        elif width < 1:
            assert out == ""
        else:
            assert len(out) == width and out.endswith("…")


def test_truncate_measures_log_n_times():
    measure, calls = _counting(len)
    out = logic.truncate("字" * 240, 100, measure)
    assert out == "字" * 99 + "…"
    assert len(calls) <= 10


def test_drop_plan_peaks_follow_restitution_squared_and_decrease():
    impacts, peaks = logic.drop_plan(1.5, 0.6, 0.35, max_bounces=6, settle=1e-6)
    assert len(peaks) == 6 and len(impacts) == 7
    assert peaks[0] == pytest.approx(1.5 * 0.35**2, rel=1e-6)
    for before, after in itertools.pairwise(peaks):
        assert after < before
        assert after == pytest.approx(before * 0.35**2, rel=1e-6)


def test_drop_plan_restitution_zero_has_no_bounce():
    impacts, peaks = logic.drop_plan(2.0, 0.4, 0.0)
    assert impacts == [0.4] and peaks == []
    values = logic.drop_offsets(2.0, 24, 0.4, 0.0)
    assert values[0] == 2.0 and values[-1] == 0.0
    assert len(values) == round(0.4 * 24) + 1


def test_drop_plan_respects_bounce_limit_and_settle():
    impacts, peaks = logic.drop_plan(1.0, 0.5, 0.8, max_bounces=50, settle=0.01)
    assert all(peak >= 0.01 for peak in peaks) and len(peaks) < 50
    assert len(impacts) == len(peaks) + 1


@pytest.mark.parametrize("height", [0.5, 3.0])
@pytest.mark.parametrize("fps", [24, 30])
@pytest.mark.parametrize("fall_time", [0.25, 0.6, 1.3])
@pytest.mark.parametrize("restitution", [0.0, 0.2, 0.35, 0.8])
def test_drop_offsets_properties(height, fps, fall_time, restitution):
    values = logic.drop_offsets(height, fps, fall_time, restitution)
    impacts, _ = logic.drop_plan(height, fall_time, restitution)
    assert len(values) == round(impacts[-1] * fps) + 1
    assert values[0] == height
    assert values[-1] == 0.0
    assert all(value >= 0 for value in values)
    for moment in impacts:
        frame = round(moment * fps)
        assert values[frame] == 0.0
        assert abs(frame / fps - moment) <= 1 / fps


def test_drop_offsets_sampled_peaks_match_plan():
    fps = 4000
    impacts, peaks = logic.drop_plan(1.5, 0.6, 0.35)
    values = logic.drop_offsets(1.5, fps, 0.6, 0.35)
    starts = [0.0, *impacts[:-1]]
    for start, end, peak in zip(starts[1:], impacts[1:], peaks, strict=True):
        window = values[round(start * fps) : round(end * fps) + 1]
        assert max(window) == pytest.approx(peak, rel=1e-3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"height": 0.0},
        {"height": -1.0},
        {"height": float("nan")},
        {"fall_time": 0.0},
        {"fall_time": float("inf")},
        {"restitution": 1.0},
        {"restitution": -0.1},
        {"restitution": float("nan")},
        {"max_bounces": -1},
        {"settle": 0.0},
        {"settle": 1.0},
    ],
)
def test_drop_inputs_rejected(kwargs):
    base = {"height": 1.0, "fps": 24, "fall_time": 0.6, "restitution": 0.35}
    base.update(kwargs)
    with pytest.raises(ValueError):
        logic.drop_offsets(**base)


def test_drop_rejects_bad_fps_and_short_fall():
    with pytest.raises(ValueError):
        logic.drop_offsets(1.0, 0, 0.6, 0.3)
    with pytest.raises(ValueError):
        logic.drop_offsets(1.0, 1, 0.4, 0.3)
