"""Cloth that follows a moving body: the sums on both sides of the solver."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src" / "mrelay" / "tailor"))
import motion

sys.path.pop(0)

RNG = np.random.default_rng(3)


def about(axis, angle):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def test_a_triangle_measures_the_same_whichever_way_round_it_lies():
    flat = np.array([[0, 0], [0.02, 0], [0.005, 0.01]])
    for uv in (flat, flat * (-1, 1), flat @ about((0, 0, 1), 1.1)[:2, :2]):
        inverse, area = motion.rest(uv, np.array([[0, 1, 2]]))
        sides = np.stack([uv[1] - uv[0], uv[2] - uv[0]], 1)
        np.testing.assert_allclose(np.linalg.svd(sides @ inverse[0], compute_uv=False), 1, atol=1e-9)
        np.testing.assert_allclose(area, 1e-4)


def test_welded_points_become_one_and_loose_ones_are_tied():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * 0.1
    faces = [[0, 1, 2], [0, 2, 3]]
    at = np.c_[square, np.zeros(4)]
    points = {"A": at, "B": at + np.array([0.1, 0, 0]), "C": at + np.array([0, 0.103, 0])}
    seams = [("A", [1, 2], "B", [0, 3]), ("A", [3, 2], "C", [0, 1])]
    cloth = motion.Cloth(points, dict.fromkeys("ABC", square), dict.fromkeys("ABC", faces), seams)
    assert len(cloth.points) == 10 and len(cloth.tri) == 6 and len(cloth.ties) == 2
    first = list(cloth.first.values())
    for got, name in zip(motion.split(cloth.points, cloth.to, first), "ABC", strict=True):
        np.testing.assert_allclose(got, points[name], atol=1e-9)


def test_a_tack_holds_the_upper_piece_to_the_one_under_it():
    grid = np.array([[x, y] for y in range(5) for x in range(5)]) * 0.01
    points = {"Under": np.c_[grid, np.zeros(25)], "Bow": np.c_[grid, np.full(25, 0.004)]}
    face = [[k, k + 1, k + 5] for k in range(3)]
    for spot in ((0.02, 0.02), None):
        tack = ("Bow", spot, "Under")
        cloth = motion.Cloth(points, dict.fromkeys(points, grid), dict.fromkeys(points, face), [], [tack])
        assert len(cloth.tacks) >= 9 and not len(cloth.ties)
        assert {bool(a < 25) != bool(b < 25) for a, b in cloth.tacks} == {True}


def test_hinges_join_each_pair_of_neighbours_once():
    got = motion.hinges(np.array([[0, 1, 2], [2, 1, 3], [1, 0, 4]]))
    assert sorted(tuple(sorted(h[2:4])) for h in got) == [(0, 1), (1, 2)]
    assert {tuple(sorted(h[:2])) for h in got} == {(0, 3), (2, 4)}


def test_the_trunk_does_not_sway_when_a_leg_steps():
    body = RNG.normal(size=(300, 3)) * (0.15, 0.1, 0.4)
    leg = body[:, 2] < -0.3
    turns = [about((0, 0, 1), a) for a in np.linspace(0, 2, 12)]
    frames = np.array([body @ t.T + (0.1 * k, 0, 0) for k, t in enumerate(turns)])
    for k in range(12):
        frames[k][leg] += turns[k] @ (0, -0.03 * k, 0.02 * k)
    turned, places = motion.trunk(frames)
    np.testing.assert_allclose(turned, turns, atol=0.01)
    seen = motion.seen(frames, turned, places)
    assert np.abs(seen[:, ~leg] - body[~leg]).max() < 0.004
    np.testing.assert_allclose(motion.back(seen, turned, places), frames, atol=1e-9)


def test_a_passenger_feels_the_spin():
    """Turning steadily about the upright, what stands still in the room must seem to fly round."""
    frames, fps, per = 25, 24, 20
    rate = 3.0
    turns = np.array([about((0, 0, 1), rate * k / fps) for k in range(frames)])
    t = np.arange((frames - 1) * per + 1) / per
    pull, spin, grow, wind = motion.felt(turns, np.zeros((frames, 3)), t, 1 / fps / per)
    middle = slice(len(t) // 3, 2 * len(t) // 3)
    np.testing.assert_allclose(spin[middle], [[0, 0, rate]] * len(spin[middle]), atol=0.02)
    np.testing.assert_allclose(pull[middle], [[0, 0, -9.81]] * len(pull[middle]), atol=1e-6)
    assert np.abs(grow[middle]).max() < 0.5 and np.abs(wind).max() < 1e-9


def test_nothing_is_felt_but_weight_when_nothing_moves():
    pull, spin, grow, wind = motion.felt(
        np.array([np.eye(3)] * 4), np.ones((4, 3)), np.arange(0, 3, 0.1), 0.004
    )
    np.testing.assert_allclose(pull, [[0, 0, -9.81]] * 30, atol=1e-9)
    assert max(np.abs(x).max() for x in (spin, grow, wind)) < 1e-9
