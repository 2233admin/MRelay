# SPDX-License-Identifier: GPL-3.0-only
"""The line drawing of a part, as points on the figure."""

import numpy as np
import pytest

from mrelay.vision import ink

AT = {"middle": 50.0, "ground": 200.0, "high": 200.0}


@pytest.fixture(scope="module")
def rows():
    y, x = np.mgrid[:400, :400] + 0.5
    there = (abs(x - 200) < 100) & (abs(y - 200) < 150)
    crease = np.exp(-(((x - 180) / 2.5) ** 2)) * (abs(y - 200) < 100)
    colour = np.array([0.3, 0.4, 0.9]) * (1 - 0.6 * crease[..., None])
    return ink.read(np.dstack([colour, there]), [0, 0, 100, 100], AT)


def test_a_part_gives_its_outline_and_the_line_within_it(rows):
    outline = np.vstack([q["points"] for q in rows if q["kind"] == "outline"])
    assert np.ptp(outline[:, 0]) == pytest.approx(0.25, abs=0.01)
    assert np.ptp(outline[:, 1]) == pytest.approx(0.375, abs=0.01)
    inner = [np.array(q["points"]) for q in rows if q["kind"] == "inner"]
    assert len(inner) == 1  # the outline is not read a second time
    assert np.allclose(inner[0][:, 0], (180 / 4 - 50) / 200, atol=0.005)
    assert np.ptp(inner[0][:, 1]) == pytest.approx(0.25, abs=0.03)


def test_the_picture_of_a_view_leaves_out_what_is_covered(rows):
    top = np.ones((100, 100), int)
    top[:50] = 2
    drawn = ink.view({"a": rows}, ["a"], top, {"a": 1, "b": 2}, k=2)
    assert drawn[:90].min() > 0.99 and drawn[110:].min() < 0.2
    whole = ink.picture(rows, [0, 0, 100, 100], 200)
    assert whole[:90].min() < 0.2 and whole.shape == (200, 200, 3)
