# SPDX-License-Identifier: GPL-3.0-only
"""One file for all that is known of a view."""

import json

import numpy as np
import pytest

from mrelay.vision import exr, sheaf


@pytest.fixture(scope="module")
def raw():
    tall, wide = 120, 80
    y, x = np.mgrid[:tall, :wide]

    def layer(there, colour):
        return np.dstack([np.broadcast_to(colour, (tall, wide, 3)), there.astype(float)])

    parts = {
        "hair_front": layer((abs(x - 40) < 20) & (y < 50) & (y >= 10), (0.2, 0.3, 0.8)),
        "iris_L": layer((abs(x - 40) < 8) & (abs(y - 60) < 12), (0.1, 0.1, 0.9)),
        "eyewhite_L": layer((abs(x - 40) < 14) & (abs(y - 60) < 5), (0.95, 0.95, 0.95)),
        "head": layer((abs(x - 40) < 30) & (y >= 20) & (y < 110), (0.9, 0.7, 0.6)),
    }
    sheet = np.ones((tall, wide, 3))
    for q in reversed(parts.values()):
        sheet = q[..., :3] * q[..., 3:] + sheet * (1 - q[..., 3:])
    lock = np.where(np.arange(10) < 5, 1, 2)[None].repeat(10, 0).astype(np.float32)
    at = {"ground": 110.0, "top": 10.0, "middle": 40.0, "high": 100.0}
    ids = {n: i + 3 for i, n in enumerate(parts)}
    hair = {"hair_front": (lock, lock / 4, [20, 10, 60, 50])}
    return sheaf.bound(sheet, y > 9, parts, list(parts), ids, at, "front", hair)


def test_a_place_tells_all_that_lies_on_it_from_front_to_back(raw):
    asked = sheaf.Sheaf(raw)
    got = asked.at(50, 30)
    assert got["place"] == pytest.approx({"x": 0.105, "z": 0.795}, abs=1e-3)
    assert got["top"] == "hair_front" and [q["part"] for q in got["through"]] == ["hair_front", "head"]
    assert got["through"][0]["lock"] == 2 and got["through"][0]["near"] == 0.5
    under = got["through"][1]["colour"]  # hidden, and known all the same
    assert [int(under[i : i + 2], 16) for i in (1, 3, 5)] == pytest.approx([229.5, 178.5, 153], abs=1.6)
    assert asked.at(30, 30)["through"][0]["lock"] == 1 and asked.at(2, 2)["through"] == []
    with pytest.raises(ValueError, match="图外面"):
        asked.at(500, 3)


def test_an_iris_is_whole_and_shows_only_between_the_lids(raw):
    asked = sheaf.Sheaf(raw)
    under_the_lid = asked.at(40, 70)
    assert under_the_lid["top"] == "head" and under_the_lid["through"][0]["part"] == "iris_L"
    assert asked.at(40, 60)["top"] == "iris_L"


def test_an_outline_is_in_heights_of_the_figure_and_says_what_shows(raw):
    rows = sheaf.Sheaf(raw).outline("head", 5)
    assert rows[0][0] == pytest.approx(0.895, abs=1e-3) and rows[-1][0] == pytest.approx(0.005, abs=1e-3)
    assert all(
        q[1] == pytest.approx(-0.285, abs=0.006) and q[2] == pytest.approx(0.295, abs=0.006) for q in rows
    )
    assert rows[0][3] < 0.5 and rows[-1][3] == 1
    with pytest.raises(ValueError, match="hair_front"):
        sheaf.Sheaf(raw).outline("tail")


def test_the_file_alone_is_enough_and_the_six_pictures_lie_alike(raw):
    assert json.loads(exr.notes(raw))["order"][0] == "hair_front"
    picture = sheaf.Sheaf(raw).seen_at_once()
    assert picture.shape == (240, 240, 3) and picture.min() >= 0 and picture.max() <= 1
    assert np.allclose(picture[30, 40], (0.2, 0.3, 0.8), atol=0.01)
    assert np.allclose(picture[120 + 30, 80 + 40], (0.9, 0.7, 0.6), atol=0.01)  # the head without its hair
    large = sheaf.Sheaf(raw).hair_at_once(120)
    assert large.shape[1] == 360 and np.allclose(large[60, 60], (0.2, 0.3, 0.8), atol=0.02)
    assert not np.allclose(large[60, 120 + 40], large[60, 120 + 80])  # two locks, two colours
    with pytest.raises(ValueError, match="素材包"):
        sheaf.Sheaf(exr.encode({"Z": np.zeros((4, 4))}))


def test_locks_come_as_edges_and_a_plan_is_checked_before_it_is_built(raw):
    asked = sheaf.Sheaf(raw)
    locks = asked.locks("hair_front")
    assert set(locks) == {1, 2} and locks[1]["edges"][0][0] > locks[1]["edges"][-1][0]  # from above down
    assert locks[1]["edges"][3][1:] == pytest.approx([-0.185, -0.005], abs=0.011)
    covered, beyond, picture = asked.drafted("hair_front", {n: q["edges"] for n, q in locks.items()})
    assert covered > 0.9 and beyond < 0.02 and picture.shape[2] == 3
    thin = {"tube": [[1.0, -0.03, 0.03], [0.6, -0.03, 0.03]]}
    assert asked.drafted("hair_front", thin)[0] < 0.2
    outside = {"wide": [[1.0, -0.4, 0.4], [0.6, -0.4, 0.4]]}
    assert asked.drafted("hair_front", outside)[1] > 0.4
