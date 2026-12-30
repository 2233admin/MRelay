import math

import numpy as np
import pytest

from mrelay.scene import match

SIZE = (1600, 900)


def _view(pitch=0.4, spin=0.7, roll=0.02, focal=1900.0, place=(9.0, -12.0, 7.0)):
    turn = match._turn((0, 0, spin)) @ match._turn((-pitch, 0, 0)) @ match._turn((math.pi / 2, 0, 0))
    return match.View(turn @ match._turn((0, 0, roll)), np.array(place), focal, SIZE)


def _edge(view, a, b):
    return tuple(view.project([a, b]).ravel())


def _box(view, noise=0.0):
    """Edges of a box 4 by 3 by 2 with a corner in the origin."""
    dice = np.random.default_rng(1)
    lines = {
        "x": [_edge(view, (0, y, z), (4, y, z)) for y, z in ((0, 0), (0, 2), (3, 2))],
        "y": [_edge(view, (x, 0, z), (x, 3, z)) for x, z in ((4, 0), (4, 2), (0, 2))],
        "z": [_edge(view, (x, y, 0), (x, y, 2)) for x, y in ((0, 0), (4, 0), (4, 3))],
    }
    return {k: [tuple(np.array(e) + dice.normal(0, noise, 4)) for e in v] for k, v in lines.items()}


@pytest.mark.parametrize("axes", ["xyz", "xy", "xz"])
def test_finds_the_camera_of_a_box(axes):
    true = _view()
    lines = {k: v for k, v in _box(true).items() if k in axes}
    found, left = match.solve(SIZE, lines, _edge(true, (0, 0, 0), (0, 0, 2)), "z", 2.0)
    assert abs(left).max() < 1e-3
    assert found.focal == pytest.approx(true.focal, rel=1e-3)
    assert found.place == pytest.approx(true.place, abs=0.02)
    assert found.turn == pytest.approx(true.turn, abs=1e-3)


@pytest.mark.parametrize("spin", [0.7, 2.3, 3.9, 5.5])
def test_the_way_edges_are_drawn_tells_front_from_back(spin):
    turn = match._turn((0, 0, spin))
    true = _view(spin=spin, place=turn @ (0.5, -14.0, 7.0))
    found, _ = match.solve(SIZE, _box(true), _edge(true, (0, 0, 0), (0, 0, 2)), "z", 2.0)
    assert found.place == pytest.approx(true.place, abs=0.02)


def test_an_unsteady_hand_costs_little():
    true = _view()
    found, _ = match.solve(SIZE, _box(true, 0.6), _edge(true, (0, 0, 0), (4, 0, 0)), "x", 4.0)
    corners = [(x, y, z) for x in (0, 4) for y in (0, 3) for z in (0, 2)]
    assert np.abs(found.project(corners) - true.project(corners)).max() < 6.0


def test_a_measure_may_run_against_the_axis():
    true = _view()
    shifted = _edge(true, (0, 0, 0), (0, 0, 2))
    measure = (*shifted[2:], *shifted[:2])
    found, _ = match.solve(SIZE, _box(true), measure, "-z", 2.0, origin=(0, 0, 2))
    assert found.place == pytest.approx(true.place, abs=0.02)


def test_pixels_fall_back_on_the_ground():
    view = _view()
    points = np.array(((1.0, 2.0, 0.5), (-3.0, 5.0, 0.5)))
    assert view.on_plane(view.project(points), offset=0.5) == pytest.approx(points)
    assert np.isnan(view.on_plane([(800, -4000)])).all()  # above the horizon


def test_says_what_is_missing():
    true = _view()
    with pytest.raises(ValueError, match="两个方向"):
        match.solve(SIZE, {"x": _box(true)["x"]}, (0, 0, 1, 1), "z", 2.0)
    with pytest.raises(ValueError, match="大于 0"):
        match.solve(SIZE, _box(true), (0, 0, 1, 1), "z", 0.0)


def test_a_measured_edge_that_is_off_shows_in_the_misses():
    true = _view()
    x1, y1, x2, y2 = _edge(true, (0, 0, 0), (0, 0, 2))
    _, left = match.solve(SIZE, _box(true), (x1, y1, x2 + 20, y2), "z", 2.0)
    assert abs(left[:-1]).max() < 1e-3 and 5 < left[-1] < 25


def test_an_edge_without_a_length_points_nowhere():
    dot = [(800, 450, 800, 450)] * 2
    with pytest.raises(ValueError, match="重合"):
        match.solve(SIZE, {"x": dot, "y": dot}, (800, 600, 800, 400), "z", 2.0)
    with pytest.raises(ValueError, match="重合"):
        match.solve(SIZE, _box(_view()), (5, 5, 5, 5), "z", 2.0)
