import math

import pytest
from shots import logic


def test_framing_fits_bounding_sphere_for_any_margin():
    for slope in (0.3, 0.6, 1.0):
        for margin in (0, 12, 40, 79):
            distance = logic.clearance(2.0, slope, margin)
            assert math.asin(2.0 / distance) <= math.atan(slope) + 1e-9


def test_move_distance_grows_only_for_truck():
    assert logic.move_distance("dolly", 10.0, 40) == 10.0
    assert logic.move_distance("truck", 10.0, 40) == pytest.approx(14.0)


def test_clip_planes_are_ordered():
    start, end = logic.clip_planes(1.0, 8.0, 40)
    assert 0 < start < end and end >= 100


def test_dolly_moves_towards_subject_unless_reversed():
    kw = dict(distance=10.0, radius=1.0, azimuth=0.0, arc=0.0, travel=40)
    forward = logic.move_tracks("dolly", 1, 25, reverse=False, **kw)[0]
    backward = logic.move_tracks("dolly", 1, 25, reverse=True, **kw)[0]
    assert forward.keys[0][1] == pytest.approx(-14.0) and forward.keys[1][1] == pytest.approx(-10.0)
    assert backward.keys[0][1] == pytest.approx(forward.keys[1][1])
    assert backward.keys[1][1] == pytest.approx(forward.keys[0][1])


def test_orbit_covers_arc_and_static_has_no_tracks():
    track = logic.move_tracks(
        "orbit", 1, 25, distance=1, radius=1, azimuth=0.5, arc=2.0, travel=40, reverse=False
    )[0]
    assert track.keys == ((1, 0.5), (25, 2.5)) and track.axis == 2
    assert (
        logic.move_tracks("static", 1, 25, distance=1, radius=1, azimuth=0, arc=0, travel=40, reverse=False)
        == ()
    )


def test_shot_range_rejects_overflow():
    assert logic.shot_range(1, 25) == (1, 25)
    with pytest.raises(ValueError):
        logic.shot_range(1048570, 10)


def test_cut_rules():
    assert logic.cut_needed({}, 3, "A") is True
    assert logic.cut_needed({3: "A"}, 3, "A") is False
    with pytest.raises(ValueError):
        logic.cut_needed({3: "A"}, 3, "B")


def test_still_percentage_caps_long_side():
    for size in (640, 1920, 4096):
        pct = logic.still_percentage(size, size // 2, 100)
        assert 1 <= pct <= 100
        assert pct == 1 or size * pct / 100 <= logic.STILL_SIDE


@pytest.mark.parametrize("width,height", [(1, 2), (3, 4), (640, 361), (641, 480)])
def test_mp4_rejects_odd_dimensions(width, height):
    with pytest.raises(ValueError):
        logic.even_size(width, height)


@pytest.mark.parametrize("width,height", [(2, 2), (640, 360), (1280, 720), (8, 4096)])
def test_mp4_accepts_even_dimensions(width, height):
    assert logic.even_size(width, height) == (width, height)
