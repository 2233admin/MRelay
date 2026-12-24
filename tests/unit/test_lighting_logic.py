import math
import random
from itertools import pairwise

import pytest
from lighting import logic

DEG = math.pi / 180


def _horizontal(v):
    return math.atan2(v[1], v[0])


def _unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def _cases(count=200):
    rng = random.Random(7)
    for _ in range(count):
        center = tuple(rng.uniform(-5, 5) for _ in range(3))
        radius = rng.uniform(0.2, 4.0)
        azimuth = rng.uniform(-math.pi, math.pi)
        elevation = rng.uniform(-10, 45) * DEG
        dist = rng.uniform(2, 12)
        camera = tuple(
            c + d
            for c, d in zip(
                center,
                (
                    dist * math.cos(elevation) * math.cos(azimuth),
                    dist * math.cos(elevation) * math.sin(azimuth),
                    dist * math.sin(elevation),
                ),
                strict=True,
            )
        )
        params = logic.RigParams(
            key_angle=rng.uniform(15, 80),
            key_elevation=rng.uniform(10, 60),
            key_to_fill_ratio=rng.uniform(1, 6),
            rim_angle=rng.uniform(100, 175),
            distance_factor=rng.uniform(1.5, 5),
        )
        yield center, radius, camera, params


def test_lights_sit_at_distance_factor_and_aim_at_centre():
    for center, radius, camera, params in _cases():
        lights = {light.role: light for light in logic.rig(center, radius, camera, params)}
        assert set(lights) == {"key", "fill", "rim"}
        for light in lights.values():
            offset = tuple(a - b for a, b in zip(light.location, center, strict=True))
            assert math.dist(light.location, center) == pytest.approx(
                params.distance_factor * radius, abs=1e-6
            )
            assert math.hypot(*light.direction) == pytest.approx(1, abs=1e-12)
            aim = _unit(tuple(-c for c in offset))
            assert all(a == pytest.approx(b, abs=1e-9) for a, b in zip(light.direction, aim, strict=True))


def test_key_angle_and_elevation_from_camera_axis():
    for center, radius, camera, params in _cases():
        lights = {light.role: light for light in logic.rig(center, radius, camera, params)}
        cam_dir = tuple(b - a for a, b in zip(center, camera, strict=True))
        key = tuple(a - b for a, b in zip(lights["key"].location, center, strict=True))
        turn = math.degrees(_horizontal(key) - _horizontal(cam_dir))
        turn = (turn + 180) % 360 - 180
        assert turn == pytest.approx(params.key_angle, abs=1e-6)
        assert math.degrees(math.asin(key[2] / math.hypot(*key))) == pytest.approx(
            params.key_elevation, abs=1e-6
        )


def _elevation_cameras(count=300):
    rng = random.Random(11)
    for _ in range(count):
        azimuth = rng.uniform(-math.pi, math.pi)
        elevation = rng.uniform(-10, 89) * DEG
        dist = rng.uniform(2, 12)
        center = tuple(rng.uniform(-5, 5) for _ in range(3))
        offset = (
            dist * math.cos(elevation) * math.cos(azimuth),
            dist * math.cos(elevation) * math.sin(azimuth),
            dist * math.sin(elevation),
        )
        yield (
            center,
            tuple(c + o for c, o in zip(center, offset, strict=True)),
            rng.uniform(95, 175),
            rng.uniform(0, 80),
        )


def _rim_of(center, camera, rim_angle=160.0, rim_elevation=30.0):
    params = logic.RigParams(rim_angle=rim_angle, rim_elevation=rim_elevation)
    rim = {light.role: light for light in logic.rig(center, 1.0, camera, params)}["rim"]
    offset = tuple(a - b for a, b in zip(rim.location, center, strict=True))
    return rim, offset


def test_rim_is_behind_the_subject_for_any_camera_elevation():
    for center, camera, rim_angle, rim_elevation in _elevation_cameras():
        _, offset = _rim_of(center, camera, rim_angle, rim_elevation)
        cam = _unit(tuple(b - a for a, b in zip(center, camera, strict=True)))
        assert sum(o * c for o, c in zip(_unit(offset), cam, strict=True)) < 0


def test_rim_elevation_is_kept_unless_the_behind_cap_binds():
    for center, camera, rim_angle, rim_elevation in _elevation_cameras():
        _, offset = _rim_of(center, camera, rim_angle, rim_elevation)
        cam = _unit(tuple(b - a for a, b in zip(center, camera, strict=True)))
        e_c = math.asin(cam[2])
        rim_e = math.asin(_unit(offset)[2])
        assert rim_e >= -1e-12
        cap = math.atan(-math.cos(math.radians(rim_angle)) / math.tan(e_c)) if e_c > 0 else math.pi / 2
        if cap - math.radians(5) >= math.radians(rim_elevation):
            assert rim_e == pytest.approx(math.radians(rim_elevation), abs=1e-9)
        else:
            assert rim_e <= max(0.0, cap - math.radians(5)) + 1e-9


def test_rim_azimuth_offset_and_distance():
    for center, camera, rim_angle, rim_elevation in _elevation_cameras():
        rim, offset = _rim_of(center, camera, rim_angle, rim_elevation)
        assert math.dist(rim.location, center) == pytest.approx(2.5, abs=1e-9)
        cam = tuple(b - a for a, b in zip(center, camera, strict=True))
        turn = math.degrees(math.atan2(offset[1], offset[0]) - math.atan2(cam[1], cam[0]))
        turn = (turn + 180) % 360 - 180
        assert turn == pytest.approx(rim_angle, abs=1e-9)


def test_level_camera_rim_is_exactly_rim_elevation_above():
    rng = random.Random(5)
    for _ in range(100):
        center = (0.0, 0.0, rng.uniform(-3, 3))
        azimuth = rng.uniform(-math.pi, math.pi)
        camera = (center[0] + 6 * math.cos(azimuth), center[1] + 6 * math.sin(azimuth), center[2])
        rim, offset = _rim_of(center, camera, 160.0, 45.0)
        assert math.asin(_unit(offset)[2]) == pytest.approx(math.radians(45.0), abs=1e-12)
        assert rim.location[2] > center[2]


def test_default_rim_sits_thirty_degrees_up_for_a_level_camera():
    _, offset = _rim_of((0.0, 0.0, 0.0), (0.0, -6.0, 0.0))
    assert math.degrees(math.asin(_unit(offset)[2])) == pytest.approx(30.0, abs=1e-9)


def test_rim_parameters_are_checked():
    camera = (0.0, -6.0, 0.0)
    with pytest.raises(ValueError):
        logic.rig((0.0, 0.0, 0.0), 1.0, camera, logic.RigParams(rim_angle=90.0))
    with pytest.raises(ValueError):
        logic.rig((0.0, 0.0, 0.0), 1.0, camera, logic.RigParams(rim_elevation=85.0))


def test_fill_mirrors_key_across_camera_axis_and_power_ratio():
    for center, radius, camera, params in _cases():
        lights = {light.role: light for light in logic.rig(center, radius, camera, params)}
        cam = _horizontal(tuple(b - a for a, b in zip(center, camera, strict=True)))
        key = _horizontal(tuple(a - b for a, b in zip(lights["key"].location, center, strict=True)))
        fill = _horizontal(tuple(a - b for a, b in zip(lights["fill"].location, center, strict=True)))
        assert math.sin(key - cam) * math.sin(fill - cam) < 0
        assert lights["key"].power / lights["fill"].power == pytest.approx(params.key_to_fill_ratio, rel=1e-9)


def test_auto_power_scales_with_inverse_square_of_distance():
    center, camera = (0.0, 0.0, 0.0), (0.0, -6.0, 1.0)
    near = {light.role: light for light in logic.rig(center, 1.0, camera)}
    far = {light.role: light for light in logic.rig(center, 2.0, camera)}
    assert far["key"].power / near["key"].power == pytest.approx(4.0, rel=1e-9)
    fixed = logic.rig(center, 2.0, camera, logic.RigParams(key_power=500.0))
    assert fixed[0].power == 500.0


def test_camera_on_vertical_axis_is_refused():
    with pytest.raises(ValueError):
        logic.rig((0.0, 0.0, 0.0), 1.0, (0.0, 0.0, 9.0))


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        logic.rig((0.0, 0.0, 0.0), 0.0, (0.0, -5.0, 0.0))
    with pytest.raises(ValueError):
        logic.rig((0.0, 0.0, 0.0), 1.0, (0.0, -5.0, 0.0), logic.RigParams(key_to_fill_ratio=0))


def test_kelvin_blue_is_monotonic_and_daylight_is_white():
    blues = [logic.kelvin_to_rgb(k)[2] for k in range(2000, 10001, 50)]
    assert all(a <= b for a, b in pairwise(blues))
    assert all(abs(c - 1.0) <= 0.05 for c in logic.kelvin_to_rgb(6500))
    warm, cool = logic.kelvin_to_rgb(2700), logic.kelvin_to_rgb(9000)
    assert warm[2] < cool[2] and warm[0] > cool[0]


def test_kelvin_range_is_enforced():
    with pytest.raises(ValueError):
        logic.kelvin_to_rgb(1500)
    with pytest.raises(ValueError):
        logic.kelvin_to_rgb(12000)


def test_hex_round_trip_and_linear():
    rgb = logic.parse_hex("#ff8000")
    assert logic.hex_of(logic.gamma(logic.linear(rgb))) == "#ff8000"
    assert logic.linear((1.0, 1.0, 1.0)) == pytest.approx((1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        logic.parse_hex("ff8000")
