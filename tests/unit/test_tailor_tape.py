import math

import numpy as np
import pytest
from tailor import lay, tape


def pipe(middles, radius, sides=48):
    """A closed-off-nothing pipe through the given middles, ring by ring, level rings."""
    a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = np.c_[np.cos(a), np.sin(a), 0 * a] * radius
    points = np.vstack([ring + m for m in middles])
    i, j = np.meshgrid(np.arange(len(middles) - 1), np.arange(sides), indexing="ij")
    p, q = (i * sides + j).ravel(), (i * sides + (j + 1) % sides).ravel()
    return points, np.vstack([np.c_[p, q, q + sides], np.c_[p, q + sides, p + sides]])


def test_a_tape_goes_round_a_pipe_and_takes_the_nearest_of_two():
    one, faces = pipe([(0, 0, z) for z in np.linspace(0, 1, 9)], 0.1)
    two, more = pipe([(0.5, 0, z) for z in np.linspace(0, 1, 9)], 0.2)
    points, faces = np.vstack([one, two]), np.vstack([faces, more + len(one)])
    assert tape.girth(points, faces, (0, 0, 0.51), (0, 0, 1)) == pytest.approx(0.2 * math.pi, rel=0.01)
    assert tape.girth(points, faces, (0.5, 0, 0.51), (0, 0, 1)) == pytest.approx(0.4 * math.pi, rel=0.01)
    assert tape.girth(points, faces, (0, 0, 5), (0, 0, 1)) is None


def test_a_sleeve_goes_round_a_bent_limb():
    z = np.linspace(0, 1.7, 60)
    limb = np.c_[0.05 * np.sin(z * 3), 0 * z, z]
    points, faces = pipe(limb, 0.04)
    bent = tape.bends(points, faces, {"leg L": [[0, 0, 0], [0, 0, 1]], "body": [[0, 0, 0], [0, 0, 1]]})
    assert len(bent["body"]) == 2
    uv = np.stack(np.meshgrid(np.linspace(-0.15, 0.15, 21), np.linspace(0, 0.3, 11)), -1).reshape(-1, 2)
    ring = np.array([[-0.15, 0], [0.15, 0], [0.15, 0.3], [-0.15, 0.3]])
    laid, _ = lay.lay({"kind": "tube", "axis": "leg L", "at": 0.3, "wrap": 350}, uv, ring, bent)
    middle = np.c_[np.interp(laid[:, 2], z, limb[:, 0]), 0 * laid[:, 2]]
    away = np.linalg.norm(laid[:, :2] - middle, axis=1)
    assert away.min() > 0.044 and away.max() < 0.054
