# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pytest

from mrelay.asset import puff

MANY, ROWS = 36, 9


def tube():
    """A straight open tube hanging down, its points shuffled so nothing leans on their order."""
    t = np.linspace(0, 2 * np.pi, MANY, endpoint=False)
    p = np.array(
        [[0.03 * np.cos(a), 0.03 * np.sin(a), -0.1 * k / (ROWS - 1)] for k in range(ROWS) for a in t]
    )
    f = [
        [k * MANY + i, k * MANY + (i + 1) % MANY, (k + 1) * MANY + (i + 1) % MANY, (k + 1) * MANY + i]
        for k in range(ROWS - 1)
        for i in range(MANY)
    ]
    new = np.random.default_rng(0).permutation(len(p))
    q = np.empty_like(p)
    q[new] = p
    return q, [[int(new[v]) for v in face] for face in f]


# swells to 0.05 at z = -0.07, droops to -0.085 and is drawn in to 0.02 at -0.075
LEFT = [[-0.03, 0, 0], [-0.045, 0, -0.04], [-0.05, 0, -0.07], [-0.04, 0, -0.085], [-0.02, 0, -0.075]]
RIGHT = [[-x, y, z] for x, y, z in LEFT]


def laid(**more):
    p, f = tube()
    rows = puff.rings(f, p)
    return p, rows, puff.lay(p, rows, LEFT, RIGHT, (0, 1, 0), bands=(False, True), **more)


def test_rings_are_found_whatever_the_order_and_follow_one_line():
    p, f = tube()
    rows = puff.rings(f, p)
    assert rows.shape == (ROWS, MANY)
    assert np.allclose(np.ptp(p[rows][:, :, 2], axis=1), 0)
    assert np.allclose(p[rows][:, :, :2], p[rows[0]][:, :2])
    assert p[rows[0]][0, 2] > p[rows[-1]][0, 2]


def test_a_tube_with_a_hole_is_refused():
    p, f = tube()
    with pytest.raises(ValueError, match="open tube"):
        puff.rings(f[: MANY * 3] + f[MANY * 3 + 1 :], p)


def test_the_cloth_reaches_both_drawn_edges_and_is_drawn_in_at_the_band():
    _, rows, q = laid(deep=0.16, calm=0.03)
    wide = np.ptp(q[rows][:, :, 0], axis=1) / 2
    want = puff.along(RIGHT, np.linspace(0, 1, ROWS))[:, 0]
    assert np.abs(wide - want).max() < 0.0045  # the crest of a pleat does not stand on the very edge
    assert wide[-1] < 0.5 * wide.max()
    assert q[:, 2].min() < q[rows[-1]][:, 2].mean() - 0.005  # it droops over its band


def test_pleats_are_deep_at_the_band_and_gone_where_it_swells():
    _, rows, q = laid(deep=0.3)
    spread = []
    for ring in q[rows]:
        r = np.linalg.norm((ring - ring.mean(0))[:, :2], axis=1)
        spread.append(np.ptp(r) / r.mean())
    assert spread[-2] > 0.15 and spread[0] < 0.05


def test_the_cloth_does_not_turn_round_the_arm():
    p, rows, q = laid()
    for ring in rows:
        was, now = (np.arctan2(*(x[ring] - x[ring].mean(0))[:, [1, 0]].T) for x in (p, q))
        assert np.abs(np.angle(np.exp(1j * (was - now)))).max() < 0.15


def test_an_edge_is_walked_evenly_and_keeps_its_ends():
    line = puff.along([[0, 0, 0], [1, 0, 0], [1, 1, 0]], np.linspace(0, 1, 11))
    step = np.linalg.norm(np.diff(line, axis=0), axis=1)
    assert (
        np.allclose(line[[0, -1]], [[0, 0, 0], [1, 1, 0]], atol=0.02) and step.max() < 1.2 * step.min() + 0.06
    )


def test_no_fold_sinks_into_the_arm_the_band_is_tied_round():
    _, rows, q = laid(deep=0.6, arm=0.9)
    rings = q[rows]
    thin = np.linalg.norm((rings - rings.mean(1, keepdims=True))[..., :2], axis=2).min()
    assert thin > 0.9 * 0.02 * 0.95
