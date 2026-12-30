# SPDX-License-Identifier: GPL-3.0-only
"""Edges a few millimetres apart are closed without a step; a wide gap stays."""

import numpy as np
import pytest

from mrelay.tailor import seal


def cloth(gap, n=11, h=0.01):
    x, y = np.meshgrid(np.arange(n) * h, np.arange(n) * h, indexing="ij")
    uv = np.c_[x.ravel(), y.ravel()]
    edge = [k * n for k in range(n)]  # along y = 0
    up = np.c_[uv, np.zeros(len(uv))]
    down = up * (1, -1, 1) - (0, gap, 0)
    return {"A": up, "B": down}, {"A": uv, "B": uv}, edge


def test_a_small_gap_closes_in_the_middle_and_fades_into_the_cloth():
    points, uv, edge = cloth(0.008)
    move = seal.closed(points, uv, [("A", edge, "B", edge)])
    a, b = (points[n] + move[n] for n in "AB")
    np.testing.assert_allclose(a[edge], b[edge], atol=1e-6)
    np.testing.assert_allclose(a[edge][:, 1], -0.004, atol=1e-6)
    far = uv["A"][:, 1] > seal.REACH
    assert np.abs(move["A"][far]).max() == 0
    steps = np.linalg.norm(np.diff((a - points["A"]).reshape(11, 11, 3), axis=1), axis=2)
    assert steps.max() < 0.0018  # no cell takes it all


def test_a_wide_gap_is_left_open():
    points, uv, edge = cloth(0.03)
    move = seal.closed(points, uv, [("A", edge, "B", edge)])
    assert max(np.abs(m).max() for m in move.values()) == pytest.approx(0)
