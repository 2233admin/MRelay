import math
import random

import pytest

from mrelay.agent.observe import logic


def box(name, lo, hi):
    return {"name": name, "bbox_min": list(lo), "bbox_max": list(hi)}


def camera_at(location=(0.0, 0.0, 0.0), lens=50.0, sensor=36.0, aspect_res=(1920, 1080), **extra):
    """Camera looking down -Z (identity rotation) at `location`, Blender convention."""
    matrix = [
        [1.0, 0.0, 0.0, location[0]],
        [0.0, 1.0, 0.0, location[1]],
        [0.0, 0.0, 1.0, location[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
    return {
        "matrix_world": matrix,
        "type": "PERSP",
        "lens": lens,
        "sensor_width": sensor,
        "sensor_height": 24.0,
        "sensor_fit": "AUTO",
        "shift_x": 0.0,
        "shift_y": 0.0,
        "ortho_scale": 6.0,
        **extra,
    }


def rotated_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def test_grounded_exact_edges():
    tol = 0.001
    objs = [
        box("on", (0, 0, 0.0), (1, 1, 1)),
        box("just_in", (0, 0, 0.0009), (1, 1, 1)),
        box("sunk", (0, 0, -0.002), (1, 1, 1)),
        box("float", (0, 0, 0.002), (1, 1, 1)),
    ]
    out = logic.grounded(objs, tol)
    assert out["ok"] is False
    assert [f["name"] for f in out["failures"]] == ["sunk", "float"]


def test_grounded_property_random_offsets():
    rng = random.Random(7)
    for _ in range(300):
        tol = rng.uniform(0.0, 0.05)
        z = rng.uniform(-0.2, 0.2)
        out = logic.grounded([box("o", (0, 0, z), (1, 1, 2))], tol)
        assert out["ok"] == (abs(z) <= tol)


def test_camera_projection_analytic_edges():
    cam = camera_at(lens=50.0, sensor=36.0)
    # half width on the sensor is 18 mm; at depth 10 the edge sits at x = 18 * 10 / 50 = 3.6
    inside = logic.project(cam, 16 / 9, (3.5, 0.0, -10.0))
    outside = logic.project(cam, 16 / 9, (3.7, 0.0, -10.0))
    assert inside[0] == pytest.approx(3.5 / 3.6)
    assert outside[0] > 1.0
    assert inside[2] == pytest.approx(10.0)


def test_camera_projection_vertical_uses_sensor_height_axis():
    cam = camera_at(lens=50.0, sensor=36.0, sensor_fit="VERTICAL")
    # height half-extent 12 mm: edge at depth 10 is y = 12 * 10 / 50 = 2.4
    hit = logic.project(cam, 16 / 9, (0.0, 2.3, -10.0))
    assert hit[1] == pytest.approx(2.3 / 2.4)


def test_behind_camera_is_none():
    cam = camera_at()
    assert logic.project(cam, 1.0, (0.0, 0.0, 5.0)) is None
    assert logic.project(cam, 1.0, (0.0, 0.0, 0.0)) is None


def test_ortho_projection_scale():
    cam = camera_at(type="ORTHO", ortho_scale=10.0)
    x, y, depth = logic.project(cam, 1.0, (2.5, -2.5, -40.0))
    assert (x, y) == pytest.approx((0.5, -0.5))
    assert depth == pytest.approx(40.0)


def test_shift_moves_the_frame_not_the_object():
    cam = camera_at(shift_x=0.1)
    # with shift 0.1 the frame centre moves right by 10 % of the width; that point now sits at 0
    raw = logic.project(camera_at(), 16 / 9, (0.2 * 3.6, 0.0, -10.0))[0]
    shifted = logic.project(cam, 16 / 9, (0.2 * 3.6, 0.0, -10.0))[0]
    assert raw == pytest.approx(0.2)
    assert shifted == pytest.approx(0.0)


def test_in_frame_margin_and_corners():
    cam = camera_at()
    centre = box("c", (-0.5, -0.5, -10.5), (0.5, 0.5, -9.5))
    edge = box("e", (3.0, -0.2, -10.2), (3.4, 0.2, -9.8))
    spill = box("s", (3.0, -0.2, -10.2), (3.8, 0.2, -9.8))
    assert logic.in_frame([centre], cam, 16 / 9, 0.0)["ok"] is True
    assert logic.in_frame([edge], cam, 16 / 9, 0.0)["ok"] is True
    assert logic.in_frame([edge], cam, 16 / 9, 0.1)["ok"] is False
    out = logic.in_frame([spill], cam, 16 / 9, 0.0)
    assert out["failures"] == [{"name": "s", "reason": "outside"}]


def test_in_frame_property_points_round_trip():
    rng = random.Random(11)
    for _ in range(200):
        angle = rng.uniform(-math.pi, math.pi)
        loc = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-5, 5))
        cam = camera_at(lens=rng.uniform(20, 85))
        cam["matrix_world"] = [[*rotated_z(angle)[r], loc[r]] for r in range(3)] + [[0.0, 0.0, 0.0, 1.0]]
        nx, ny = rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)
        depth = rng.uniform(1.0, 30.0)
        half_w, half_h = logic._half_extent(36.0, 16 / 9, "AUTO")
        local = (nx * half_w * depth / cam["lens"], ny * half_h * depth / cam["lens"], -depth)
        rot = rotated_z(angle)
        world = tuple(sum(rot[r][k] * local[k] for k in range(3)) + loc[r] for r in range(3))
        got = logic.project(cam, 16 / 9, world)
        assert got[0] == pytest.approx(nx, abs=1e-9)
        assert got[1] == pytest.approx(ny, abs=1e-9)


def test_no_overlap_pairs_and_touching_faces():
    a = box("a", (0, 0, 0), (1, 1, 1))
    b = box("b", (0.5, 0.5, 0.5), (1.5, 1.5, 1.5))
    touch = box("t", (1, 0, 0), (2, 1, 1))
    far = box("f", (5, 5, 5), (6, 6, 6))
    out = logic.no_overlap([a, b, touch, far])
    # a and t only touch on the x=1 face; b overlaps both
    assert out == {"ok": False, "pairs": [["a", "b"], ["b", "t"]]}
    assert logic.no_overlap([a, touch])["ok"] is True


def test_no_overlap_property_separated_boxes_never_pair():
    rng = random.Random(3)
    for _ in range(200):
        boxes = []
        for i in range(rng.randint(2, 6)):
            x = i * 3.0 + rng.uniform(0, 0.5)
            boxes.append(box(f"o{i}", (x, 0, 0), (x + 1, 1, 1)))
        assert logic.no_overlap(boxes)["ok"] is True


def test_exposure_clip_fractions():
    values = [0.0] * 3 + [0.5] * 94 + [1.0] * 3
    out = logic.exposure(values, 0.02, 0.98)
    assert out["clipped_low"] == pytest.approx(0.03)
    assert out["clipped_high"] == pytest.approx(0.03)
    assert out["ok"] is False
    assert logic.exposure([0.5] * 10, 0.02, 0.98) == {
        "ok": True,
        "clipped_low": 0.0,
        "clipped_high": 0.0,
        "mean": 0.5,
    }


def test_exposure_rejects_bad_range_and_empty():
    with pytest.raises(ValueError):
        logic.exposure([0.5], 0.9, 0.1)
    with pytest.raises(ValueError):
        logic.exposure([], 0.1, 0.9)


def test_exposure_property_fractions_bounded():
    rng = random.Random(5)
    for _ in range(100):
        values = [rng.random() for _ in range(rng.randint(1, 400))]
        out = logic.exposure(values, 0.1, 0.9)
        assert 0.0 <= out["clipped_low"] <= 1.0
        assert 0.0 <= out["clipped_high"] <= 1.0
        assert out["clipped_low"] + out["clipped_high"] <= 1.0 + 1e-9


def test_luma_uses_rec709_and_rejects_partial_pixels():
    assert logic.luma([1.0, 1.0, 1.0, 1.0]) == pytest.approx([1.0])
    assert logic.luma([1.0, 0.0, 0.0, 1.0]) == pytest.approx([0.2126])
    with pytest.raises(ValueError):
        logic.luma([1.0, 0.0, 0.0])


def test_naming_regex_and_bad_pattern():
    out = logic.naming(["Wall_01", "wall-02", "Chair"], r"[A-Z][a-z]+_\d{2}|Chair")
    assert out == {"ok": False, "bad": ["wall-02"]}
    assert logic.naming(["Chair"], r"Chair")["ok"] is True
    with pytest.raises(ValueError):
        logic.naming(["x"], "([")


def test_diff_reports_added_removed_changed_with_tolerance():
    old = [
        {"name": "a", "location": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1]},
        {"name": "gone", "location": [1, 0, 0]},
    ]
    new = [
        {"name": "a", "location": [0, 0, 1e-9], "rotation": [0, 0, 0.5], "scale": [1, 1, 1]},
        {"name": "fresh", "location": [2, 0, 0]},
    ]
    out = logic.diff(old, new)
    assert out["added"] == ["fresh"]
    assert out["removed"] == ["gone"]
    assert out["changed"] == [{"name": "a", "fields": ["rotation"]}]


def test_checkpoint_id_and_name_list():
    assert logic.checkpoint_id_ok("0123456789abcdef")
    assert not logic.checkpoint_id_ok("../etc/passwd")
    assert logic.names_of(" a, b ,,c ") == ["a", "b", "c"]
    assert logic.names_of("") == []


def test_exposure_budget_is_a_parameter():
    values = [0.0] * 3 + [0.5] * 97
    assert logic.exposure(values, 0.02, 0.98)["ok"] is False
    assert logic.exposure(values, 0.02, 0.98, max_clipped=0.05)["ok"] is True
    with pytest.raises(ValueError):
        logic.exposure(values, 0.02, 0.98, max_clipped=1.5)
