# SPDX-License-Identifier: GPL-3.0-only
"""Whether cloth lies flat: a pressed sheet, a fold a tailor meant, and a crumpled one."""

import numpy as np

from mrelay.tailor import smooth


def sheet(n=24, h=0.01):
    x, y = np.meshgrid(np.arange(n) * h, np.arange(n) * h, indexing="ij")
    uv = np.c_[x.ravel(), y.ravel()]
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
    return uv, np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def test_a_sheet_round_a_body_is_smooth_and_a_crumpled_one_is_not():
    uv, tri = sheet()
    r = 0.1
    bent = np.c_[r * np.sin(uv[:, 0] / r), r * np.cos(uv[:, 0] / r), uv[:, 1]]
    good = smooth.measure(bent, uv, tri)
    assert good["creased"] == good["crushed"] == 0 and smooth.verdict(good, False, 0.2) is None
    rough = np.random.default_rng(1).normal(0, 0.004, len(uv))
    bad = smooth.measure(np.c_[uv, rough], uv, tri)
    assert "碎折" in smooth.verdict(bad, False, 0.2)
    assert smooth.verdict(bad, True, 0.05) is None  # a frill is folds and nothing else


def test_cloth_too_long_for_its_place_is_told_so():
    uv, tri = sheet()
    got = smooth.measure(np.c_[uv * (0.88, 1), np.zeros(len(uv))], uv, tri)
    assert got["crushed"] > 0.9 and 0.08 < got["too_long"] < 0.16
    assert "改短" in smooth.verdict(got, False, 0.2)
