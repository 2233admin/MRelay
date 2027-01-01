# SPDX-License-Identifier: GPL-3.0-only
"""Which object is the face: not the eyeball, though it is nothing but rings round the eye."""

import numpy as np

from mrelay.asset import wires_ops


def rings(centre, sizes, n=16, squash=1.0):
    turn = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.concatenate([np.c_[r * np.cos(turn), 0 * turn, r * squash * np.sin(turn)] for r in sizes]) + centre
    q = [
        (a * n + k, a * n + (k + 1) % n, (a + 1) * n + (k + 1) % n, (a + 1) * n + k)
        for a in range(len(sizes) - 1)
        for k in range(n)
    ]
    return p, q


def test_an_eyeball_of_rings_is_not_taken_for_the_face():
    at = {
        "chin": 1.40,
        "eye": [0.035, -0.08, 1.48],
        "mouth": [0.0, -0.09, 1.43],
        "nose": [0.0, -0.1, 1.45],
        "ear": [0.08, 0.0, 1.47],
    }
    ball = rings((0.035, -0.08, 1.48), np.linspace(0.002, 0.014, 12))
    face = rings((0.0, -0.07, 1.48), np.linspace(0.02, 0.1, 5))
    assert wires_ops.skin({"ball": ball, "face": face}, at)[0] == "face"
