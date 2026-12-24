"""Property checks for local image checks. Pure numpy: no bpy."""

import numpy as np
import pytest
from agent.review import logic


def _random_rgba(rng, height, width):
    return rng.integers(0, 256, size=(height, width, 4), dtype=np.uint8)


@pytest.mark.parametrize("seed", range(5))
def test_identical_crop_matches_at_any_scale(seed):
    rng = np.random.default_rng(seed)
    source = _random_rgba(rng, 40, 60)
    x, y, w, h, scale = 3, 5, 10, 8, 3
    crop = source[y : y + h, x : x + w]
    crop = np.repeat(np.repeat(crop, scale, axis=0), scale, axis=1)
    report = logic.compare_crop(source, crop, x=x, y=y, width=w, height=h, scale=scale, tolerance=0)
    assert report["match"] is True and report["mismatched_pixels"] == 0


def test_one_bad_pixel_is_reported_with_its_source_position():
    rng = np.random.default_rng(7)
    source = _random_rgba(rng, 30, 30)
    crop = source[2:12, 4:14].copy()
    crop[6, 9, 0] = np.uint8((int(crop[6, 9, 0]) + 50) % 256)
    report = logic.compare_crop(source, crop, x=4, y=2, width=10, height=10, scale=1, tolerance=0)
    assert report["match"] is False and report["mismatched_pixels"] == 1
    sample = report["first_mismatches"][0]
    assert sample["crop_xy"] == [9, 6] and sample["source_xy"] == [13, 8]


def test_tolerance_absorbs_small_differences():
    source = np.full((10, 10, 4), 100, dtype=np.uint8)
    crop = source[0:5, 0:5].copy()
    crop[1, 1, 2] = 103
    assert logic.compare_crop(source, crop, x=0, y=0, width=5, height=5, scale=1, tolerance=3)["match"]
    assert not logic.compare_crop(source, crop, x=0, y=0, width=5, height=5, scale=1, tolerance=2)["match"]


def test_rect_outside_source_and_wrong_crop_size_are_problems():
    source = np.zeros((10, 10, 4), dtype=np.uint8)
    crop = np.zeros((4, 4, 4), dtype=np.uint8)
    report = logic.compare_crop(source, crop, x=8, y=0, width=4, height=4, scale=1, tolerance=0)
    assert report["match"] is False and len(report["problems"]) == 1
    report = logic.compare_crop(source, crop[:3], x=0, y=0, width=4, height=4, scale=1, tolerance=0)
    assert report["match"] is False and "expected 4x4" in report["problems"][0]


@pytest.mark.parametrize("seed", range(5))
def test_content_box_contains_every_visible_pixel(seed):
    rng = np.random.default_rng(seed)
    rgba = np.zeros((25, 30, 4), dtype=np.uint8)
    rgba[..., 3] = (rng.random((25, 30)) < 0.2) * 255
    report = logic.content_report(rgba)
    box = report["content_box"]
    if box is None:
        assert not rgba[..., 3].any()
        return
    visible = np.argwhere(rgba[..., 3] > 0)
    assert box["y"] <= visible[:, 0].min() and visible[:, 0].max() < box["y"] + box["height"]
    assert box["x"] <= visible[:, 1].min() and visible[:, 1].max() < box["x"] + box["width"]


def test_edge_contact_is_named():
    rgba = np.zeros((6, 8, 4), dtype=np.uint8)
    rgba[0, 0, 3] = 255
    rgba[5, 7, 3] = 255
    assert logic.content_report(rgba)["touches_edges"] == ["top", "bottom", "left", "right"]


def test_blender_rows_are_flipped_to_top_first():
    width, height = 2, 3
    pixels = np.zeros((height, width, 4), dtype=np.float32)
    pixels[0, :, 0] = 1.0  # bottom row in Blender storage
    out = logic.blender_pixels_to_rgba(pixels.reshape(-1), width, height)
    assert out[-1, 0, 0] == 255 and out[0, 0, 0] == 0
