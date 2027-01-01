# SPDX-License-Identifier: GPL-3.0-only
"""Which wires close round an eye, and which only look busy."""

import numpy as np

from mrelay.asset import wires


def disc(around, out, at=(0.0, 0.0)):
    """Rings of quads round a hole."""
    a = np.arange(around) / around * 2 * np.pi
    points = [
        [at[0] + r * np.cos(t), 0.0, at[1] + r * np.sin(t)] for r in np.arange(1, out + 1) / out for t in a
    ]
    faces = [
        [
            r * around + i,
            r * around + (i + 1) % around,
            (r + 1) * around + (i + 1) % around,
            (r + 1) * around + i,
        ]
        for r in range(out - 1)
        for i in range(around)
    ]
    return np.array(points), faces


def grid(n):
    points = [[x / n * 2 - 1, 0.0, z / n * 2 - 1] for z in range(n + 1) for x in range(n + 1)]
    faces = [[q := z * (n + 1) + x, q + 1, q + n + 2, q + n + 1] for z in range(n) for x in range(n)]
    return np.array(points), faces


def test_rings_are_counted_and_slices_are_not():
    reach = np.array([1.1, 1.1])
    points, faces = disc(12, 5)
    found = wires.rings(points, wires.lines(faces), np.zeros(2), reach)
    assert np.allclose(found, [0.2, 0.4, 0.6, 0.8, 1.0])
    assert wires.rings(points, wires.lines(faces), np.array([3.0, 0]), reach) == []
    points, faces = grid(40)  # many more faces, all of them quads, and no ring but its own border
    assert wires.quads(faces) == 1
    assert len(wires.rings(points, wires.lines(faces), np.zeros(2), np.array([0.9, 0.9]))) == 0


def test_every_edge_belongs_to_one_line():
    _, faces = disc(8, 4)
    runs = wires.lines(faces)
    edges = sum(len(c) if closed else len(c) - 1 for c, closed in runs)
    assert edges == 8 * 4 + 8 * 3
    assert sum(closed for _, closed in runs) == 4


def test_a_face_without_rings_is_named():
    sound = {"faces": 900, "quads": 1.0, "eye_L": 4, "eye_R": 4, "mouth": 3}
    assert wires.wrong(sound) == [] and not wires.heavy(sound, 3000)
    bad = wires.wrong(sound | {"eye_L": 0, "quads": 0.5})
    assert len(bad) == 2 and "左眼" in bad[1]


def test_small_flaws_are_found_where_they_are():
    flat = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], float)
    assert wires.flaws(flat, [[0, 1, 2, 3], [1, 4, 5, 2]]) == {}
    flat[4:, 0] = 0.2  # the second face lies back over the first
    assert wires.flaws(flat, [[0, 1, 2, 3], [1, 4, 5, 2]]) == {"面对折了": [[1.0, 0.5, 0.0]]}
    fan = np.array([[0, 0, 0], *[[np.cos(a), np.sin(a), 0] for a in np.arange(6) * np.pi / 3]])
    assert wires.flaws(fan, [[0, i + 1, (i + 1) % 6 + 1] for i in range(6)]) == {
        "一个点接了六条以上的边": [[0, 0, 0]]
    }


def test_a_hollow_is_told_from_a_brow():
    up = np.linspace(-0.3, 0.6, 10)
    slope = 0.1 - up * 0.1
    dent = np.exp(-((up - 0.25) ** 2) / 0.02) * 0.1
    assert abs(wires.sunk(up, slope)) < 1e-9
    assert wires.sunk(up, slope + dent) > wires.SUNK
    assert wires.sunk(up, slope - dent) < 0


def test_rings_inside_the_mouth_do_not_count():
    turn = np.arange(8) * np.pi / 4
    ring = np.stack([np.cos(turn), np.zeros(8), np.sin(turn)], 1)
    points = np.concatenate([ring, ring * 0.5 + [0, 2, 0]])
    runs = [(list(range(8)), True), (list(range(8, 16)), True)]
    around = np.zeros(2), np.array([2, 2])
    assert len(wires.rings(points, runs, *around)) == 2 and wires.rings(points, runs, *around, 1.0) == [1.0]
