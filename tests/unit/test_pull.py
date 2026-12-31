"""A line read off a picture by eye is drawn onto the painted one beside it."""

import numpy as np

from mrelay.vision import strokes


def painted(curve, wide=1.6, size=(160, 120)):
    y, x = np.mgrid[: size[0], : size[1]]
    far = np.full(size, np.inf)
    for q in curve[::2]:
        far = np.minimum(far, np.hypot(x - q[0], y - q[1]))
    ink = np.clip(wide - far, 0, 1)[..., None]
    return np.array([0.35, 0.45, 0.8]) * (1 - ink) + np.array([0.1, 0.1, 0.3]) * ink


def curve(many=400):
    t = np.linspace(0, 1, many)
    return np.c_[50 + 25 * np.sin(2.2 * t), 15 + 130 * t]


def off(line, true):
    return np.linalg.norm(line[:, None] - true[None], axis=2).min(1)


def test_a_rough_line_lands_on_the_drawn_one():
    true = curve()
    rough = true[::50] + np.random.default_rng(1).uniform(-3, 3, (8, 2))
    line, sure = strokes.Pull(painted(true))(rough, 7)
    assert off(strokes.even(rough, 1.5), true).mean() > 0.8
    assert off(line, true)[4:-4].max() < 0.7 and np.median(sure) > 0.5


def test_a_line_across_it_does_not_lead_it_astray():
    true = curve()
    cross = np.c_[np.linspace(20, 100, 300), np.linspace(60, 95, 300)]
    rgb = np.minimum(painted(true), painted(cross))
    line, _ = strokes.Pull(rgb)(true[::50] + np.array([2.5, 0]), 6)
    assert off(line, true)[4:-4].max() < 1.2


def test_where_nothing_is_drawn_the_line_stays():
    flat = np.full((160, 120, 3), 0.5)
    rough = curve()[::40]
    line, sure = strokes.Pull(flat)(rough, 8)
    assert off(line, strokes.even(rough, 0.5)).max() < 0.6 and sure.max() < 0.05


def test_a_border_of_two_colours_is_a_line_as_well():
    rgb = np.ones((160, 120, 3)) * [0.95, 0.85, 0.8]
    rgb[:, :60] = [0.3, 0.4, 0.8]
    line, sure = strokes.Pull(rgb)(np.array([[56.0, 10], [63, 80], [57, 150]]), 8)
    assert np.abs(line[4:-4, 0] - 59.5).max() < 0.8 and sure.min() > 0.4
