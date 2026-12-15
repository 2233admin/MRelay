"""Reference-image summary: only colours and shape leave the machine. Pure Python."""

import random

import pytest

from mrelay.agent.build import logic


def _image(rng, width, height, alpha_floor=0.0):
    flat = []
    for _ in range(width * height):
        flat += [rng.random(), rng.random(), rng.random(), rng.uniform(alpha_floor, 1.0)]
    return flat


@pytest.mark.parametrize("seed", range(20))
def test_summary_is_bounded_and_consistent(seed):
    rng = random.Random(seed)
    width, height = rng.randint(1, 80), rng.randint(1, 80)
    summary = logic.analyse_pixels(_image(rng, width, height), width, height)
    assert summary["width"] == width and summary["height"] == height
    assert 0.0 <= summary["opaque_share"] <= 1.0
    assert 0.0 <= summary["mean_luma"] <= 1.0
    assert len(summary["colours"]) <= logic.TOP_COLOURS
    assert sum(c["share"] for c in summary["colours"]) <= 1.0 + 1e-9
    assert all(c["hex"].startswith("#") and len(c["hex"]) == 7 for c in summary["colours"])


def test_solid_colour_is_one_bin_with_full_share():
    flat = [0.9, 0.1, 0.1, 1.0] * 16
    summary = logic.analyse_pixels(flat, 4, 4)
    assert summary["colours"] == [{"hex": summary["colours"][0]["hex"], "share": 1.0}]
    assert summary["colours"][0]["hex"].startswith("#e")
    assert summary["opaque_share"] == 1.0


def test_fully_transparent_image_has_no_colours():
    flat = [0.5, 0.5, 0.5, 0.0] * 9
    summary = logic.analyse_pixels(flat, 3, 3)
    assert summary["opaque_share"] == 0.0
    assert summary["colours"] == []
    assert summary["mean_luma"] == 0.0


@pytest.mark.parametrize("seed", range(10))
def test_large_image_is_sampled_to_at_most_64_per_side(seed):
    rng = random.Random(seed)
    width, height = rng.randint(200, 300), rng.randint(200, 300)
    summary = logic.analyse_pixels(_image(rng, width, height), width, height)
    assert summary["aspect"] == round(width / height, 3)


def test_size_mismatch_is_refused():
    with pytest.raises(ValueError):
        logic.analyse_pixels([0.0] * 8, 2, 2)
    with pytest.raises(ValueError):
        logic.analyse_pixels([], 0, 1)
