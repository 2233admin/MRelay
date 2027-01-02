# SPDX-License-Identifier: GPL-3.0-only
"""只前后挪：侧面合上原画，正面一点不动；挂件贴到布上，不穿进去。"""

import numpy as np
import pytest

from mrelay.asset import fore


def strand():
    z = np.linspace(0.4, 0.9, 200)
    return np.c_[0.1 + 0 * z, -0.1 - 0.05 * np.sin(8 * z), z]


def test_a_strand_goes_onto_the_drawn_side_line():
    p = strand()
    z = np.linspace(1.0, 0.0, 400)
    edges = np.c_[z, -0.15 + 0 * z, 0.3 + 0 * z]  # from the side at 90 degrees: front is left
    move = fore.hang(p, edges, 90, -1, 0.45, 0.7, soft=0.01)
    now = p[:, 1] + move
    here = (p[:, 2] > 0.47) & (p[:, 2] < 0.68)
    assert np.abs(now[here] + 0.15).max() < 0.004
    assert np.abs(move[p[:, 2] > 0.75]).max() == 0  # where it grows it stays


def test_it_stops_where_there_is_no_room():
    p = strand()
    z = np.linspace(1.0, 0.0, 400)
    edges = np.c_[z, 0.0 * z, 0.3 + 0 * z]
    move = fore.hang(p, edges, 90, -1, 0.45, 0.7, room=np.full((200, 2), 0.01))
    assert move.max() <= 0.01 + 1e-9


def test_nothing_is_told_from_the_front():
    with pytest.raises(ValueError, match="看不出前后"):
        fore.hang(strand(), np.array([[1.0, -1, 1], [0, -1, 1]]), 0, -1, 0.5, 0.7)


def test_an_ornament_lies_on_the_slope_and_keeps_its_layers():
    rng = np.random.default_rng(3)
    x, z = rng.uniform(-0.03, 0.03, (2, 80))
    cloth = -0.2 - 0.5 * (0.4 - z)  # leans to the front further down
    bow = np.c_[x, -0.3 - 0.01 * rng.random(80), z]
    flower = bow - [0, 0.02, 0]
    move = fore.lay({"结": bow, "花": flower}, {"结": cloth, "花": cloth})
    near, far = cloth - (bow[:, 1] + move["结"]), cloth - (flower[:, 1] + move["花"])
    assert near.min() == pytest.approx(fore.NEAR) and near.max() < 0.02
    assert np.abs(far - near - 0.02).max() < 0.002


def test_what_is_too_thick_is_pressed_flatter():
    rng = np.random.default_rng(4)
    x, z = rng.uniform(-0.03, 0.03, (2, 200))
    bow = np.c_[x, -0.3 - 0.1 * rng.random(200), z]
    off = -0.2 - (bow[:, 1] + fore.lay({"结": bow}, {"结": np.full(200, -0.2)}, deep=0.03)["结"])
    assert off.min() == pytest.approx(fore.NEAR) and off.max() < 0.03 + 2 * fore.NEAR
