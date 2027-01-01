# SPDX-License-Identifier: GPL-3.0-only
import numpy as np

from mrelay.asset import outline, wires
from mrelay.asset.bend import bend


def cage():
    """An egg with eyelid rings and short flared tubes for the ears."""
    angle = np.arange(16) * np.pi / 8
    a = np.linspace(0, np.pi, 17)[1:-1, None]
    x = np.sin(a) * np.cos(angle)
    y = np.sin(a) * np.sin(angle)
    z = np.broadcast_to(1.25 * (1 - np.cos(a)), x.shape)
    shell = np.stack([x, y, z], -1)
    radius = np.array([0.16, 0.21, 0.26])[:, None]
    x = 0.4 + radius * np.cos(angle)
    z = 1 + radius * np.sin(angle) / 2
    y = -np.sqrt(1 - x**2 - (1 - z / 1.25) ** 2)
    lids = np.stack([x, y, z], -1)
    r = np.array([0.7, 0.6, 0.2, 0.15])[:, None]
    x = np.broadcast_to(np.array([0.6, 0.8, 1.02, 1.16])[:, None], (len(r), len(angle)))
    ear = np.stack([x, r * np.cos(angle), 1 + r * np.sin(angle)], -1)
    mirror = [-1, 1, 1]
    points, faces = [], []
    for grid in (shell, lids, lids * mirror, ear, ear * mirror):
        rows = np.arange(grid[..., 0].size).reshape(grid.shape[:2]) + len(points)
        nxt = np.roll(rows, -1, 1)
        faces.extend(np.stack([rows[:-1], nxt[:-1], nxt[1:], rows[1:]], -1).reshape(-1, 4))
        points.extend(grid.reshape(-1, 3))
    marks = dict(eye=[0.4, -0.9, 1], nose=[0, -0.9, 0.7], mouth=[0, -0.7, 0.4], ear=[1, 0, 1])
    return np.array(points), np.array(faces), marks


def drawing():
    z = outline.UP
    r = np.sqrt(np.maximum(0, 1 - (1 - z / 1.4) ** 2))
    r[r == 0] = np.nan
    front = np.array([z, -1.2 * r, 1.2 * r])
    side = np.array([z, -r, r])
    return {"front": front, "side": side, "eye": [0.46, 1.03, 0.38, 0.21]}


def test_dome_and_lids_change_without_rewiring():
    p, q, at = cage()
    goal = drawing()
    p.flags.writeable = q.flags.writeable = False
    out = bend(p, q, at, 0, 1, goal)
    assert out.shape == p.shape and np.isfinite(out).all()
    assert not wires.flaws(out, q)
    assert abs(out[:, 2].max() - outline.crown(goal["front"])) < 0.03
    # Follow a meridian above the ears. Its tangent should turn steadily towards horizontal.
    x, _, z = out[(p[:, 2] > 1.7) & np.isclose(p[:, 1], 0) & (p[:, 0] > 0)].T
    assert abs(x.max() - 1.2) < 0.05
    assert (np.diff(x) < 0).all() and (np.diff(z) > 0).all()
    assert (np.diff(np.diff(z) / np.diff(x)) > 0).all()
    rings = wires.openings(p, q, at | {"chin": 0})
    for side, sign in (("eye_L", 1), ("eye_R", -1)):
        rim, support, outer = [out[ids][:, [0, 2]] for _, ids in rings[side]]
        centre = (rim.min(0) + rim.max(0)) / 2
        assert np.allclose([sign * centre[0], centre[1], *np.ptp(rim, axis=0)], goal["eye"])
        assert (np.ptp(support, axis=0) > np.ptp(rim, axis=0)).all()
        assert (np.ptp(outer, axis=0) > np.ptp(support, axis=0)).all()


def test_units_vertex_order_and_origin_of_profile_do_not_matter():
    p, q, at = cage()
    goal = drawing()
    expected = bend(p, q, at, 0, 1, goal)
    chin, far = 1.5, 0.1
    offset = np.array([0, 0, chin])
    marks = {k: offset + far * np.array(v) for k, v in at.items()}
    goal["side"][1:] += 2
    out = bend(p[::-1] * far + offset, len(p) - 1 - q, marks, chin, far, goal)
    assert np.allclose(out[::-1], expected * far + offset)


def test_a_shallower_head_carries_the_ear_as_one_piece():
    p, q, at = cage()
    goal = drawing()
    goal["side"][1:] *= 0.9
    out = bend(p, q, at, 0, 1, goal)
    ear = p[:, 0] > 1

    def distances(points):
        return np.linalg.norm(points[:, None] - points, axis=2)

    assert out[ear, 0].mean() > p[ear, 0].mean()
    assert np.allclose(distances(out[ear]), distances(p[ear]))
    assert out[ear, 1].min() >= p[ear, 1].min() - 1e-12
