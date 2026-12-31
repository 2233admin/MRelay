# SPDX-License-Identifier: GPL-3.0-only
"""Numbers go into the file and come out again as they were."""

import numpy as np
import pytest

from mrelay.vision import exr


@pytest.mark.parametrize("shape", [(1, 1), (16, 9), (33, 50)])
def test_everything_comes_back_bit_for_bit(shape):
    random = np.random.default_rng(1)
    y, x = np.indices(shape)
    given = {
        "Z": (np.sin(x / 7) * 40 + y / 3).astype(np.float32),
        "normal.X": random.random(shape).astype(np.float16),  # noise does not get shorter by packing
        "A": np.ones(shape, np.float16),
    }
    got = exr.decode(exr.encode(given))
    assert set(got) == set(given)
    for name, p in given.items():
        assert got[name].dtype == p.dtype and np.array_equal(got[name], p)


def test_a_shallow_groove_survives_that_eight_bits_lose():
    z = np.linspace(0, 300, 400)[None].repeat(20, 0) + 0.4 * (np.arange(400) % 2)
    back = exr.decode(exr.encode({"Z": z}))["Z"]
    assert np.abs(back - z).max() < 1e-4
    assert np.abs(np.round(z / z.max() * 255) / 255 * z.max() - z).max() > 0.4


def test_what_cannot_be_written_or_read_is_said():
    with pytest.raises(ValueError, match="一样大"):
        exr.encode({"a": np.zeros((2, 2)), "b": np.zeros((3, 2))})
    with pytest.raises(ValueError, match="31"):
        exr.encode({"n" * 32: np.zeros((2, 2))})
    with pytest.raises(ValueError, match="OpenEXR"):
        exr.decode(b"\x89PNG....")
