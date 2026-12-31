# SPDX-License-Identifier: GPL-3.0-only
"""Depth and normals of a surface that is known: what comes out has to be closer to it than either."""

import numpy as np

from mrelay.vision import relief
from mrelay.vision.strokes import blur


def surface():
    """A round body with grooves, and a sheet lying 25 pixels before its right half."""
    y, x = np.indices((160, 200)).astype(float)
    there = ((x - 100) / 90) ** 2 + ((y - 80) / 70) ** 2 < 1
    z = 60 * np.sqrt(np.clip(1.15 - ((x - 100) / 90) ** 2 - ((y - 80) / 70) ** 2, 0, None))
    z += 1.5 * np.sin(x / 3) + np.where(x > 110, 25.0, 0)
    flat = z - np.where(x > 110, 25.0, 0)
    n = relief.unit(np.dstack([-np.gradient(flat, axis=1), np.gradient(flat, axis=0), np.ones_like(z)]))
    return z, n, there


def test_both_together_beat_the_depth_alone():
    z, n, there = surface()
    depth = blur(z, 4.0) / 50  # a model sees it blurred and in a scale of its own
    much, agree = relief.scale(depth, n, there)
    assert 0.6 < much / 50 < 1.6 and agree > 0.5
    out = relief.fuse(50 * depth, n, there)

    def grooves(v):
        v = v - blur(v, 8.0)
        far = (
            there
            & (np.abs(np.indices(z.shape)[1] - 110) > 20)
            & (relief._inner(there * 1.0, there, 8) > 0.99)
        )
        return v[far & (blur((~there).astype(float), 8) < 0.01)]

    true = grooves(z)
    assert np.std(grooves(out) - true) < 0.35 * np.std(grooves(50 * depth) - true)
    assert out[80, 125] - out[80, 95] > 12  # the step is still there though no normal knows of it
    assert (out[~there] == 0).all()


def test_big_form_loses_the_grooves_and_keeps_to_its_side_of_a_wall():
    _, n, there = surface()
    wall = np.zeros_like(there)
    wall[:, 110:112] = True
    got = relief.smooth(n, there, wall)
    row = slice(60, 100)
    assert np.std(np.diff(got[row, 70:100, 0], axis=1)) < 0.2 * np.std(np.diff(n[row, 70:100, 0], axis=1))
    two = np.zeros((*there.shape, 3))
    two[:, :111, 0], two[:, 111:, 1] = 1, 1
    got = relief.smooth(two, there, wall)
    assert got[80, 108, 0] > 0.99 and got[80, 114, 1] > 0.99


def test_a_curve_goes_through_its_points_and_starts_and_ends_on_them():
    t = np.linspace(0, 3, 90)
    p = np.stack([40 * t, 60 * np.sin(t), 10 * t], 1)
    controls, middle, most = relief.fit(p)
    assert most < 1.2 and middle <= most and len(controls) <= 8
    q = relief.curve(controls, 30)
    assert np.allclose(q[0], p[0], atol=1.2) and np.allclose(q[-1], p[-1], atol=1.2)


def test_folds_and_borders_are_structure_and_doubles_go():
    def line(x, **told):
        q = np.stack([np.full(40, float(x)), np.arange(40) * 2.0], 1)
        return {"line": q, "ink": 0.5, "long": 78.0, "fold": 1.0, "step": 0.2, "rim": 0.0} | told

    lines = [
        line(20, fold=40.0),
        line(21, fold=30.0),
        line(60, step=20.0),
        line(90, rim=1.0),
        line(40, ink=0.1),
    ]
    keep, thin = relief.sort(lines, (90, 120))
    assert sorted(one["line"][0, 0] for one in keep) == [20, 60, 90]
    assert [one["line"][0, 0] for one in thin] == [40]


def test_a_band_is_as_wide_as_it_is_and_says_how_it_narrows():
    there = np.ones((120, 120), bool)
    y = np.arange(10, 110.0)
    left, right = np.stack([np.full(100, 40.0), y], 1), np.stack([40 + 30 - y * 0.2, y], 1)
    x = np.indices(there.shape)[1]
    got = relief.bands(
        [left, right],
        np.where(np.abs(x - 50) < 10, np.sqrt(np.clip(100.0 - (x - 50) ** 2, 0, None)), 0),
        there,
    )
    assert 15 < got[0]["wide"] < 22 and got[0]["last"] < got[0]["first"] - 5 and got[0]["rise"] > 0.1
