from collections import Counter

import numpy as np
import pytest

from mrelay.character import plate

TOP, LOW = [[0, 0.2], [1, 0.2]], [[0, 0], [1, 0]]
FLICK = {"side": "top", "left": [[0.4, 0.2]], "right": [[0.5, 0.2]], "tip": [0.6, 0.4]}
WING = {"side": "low", "left": [[0.8, 0]], "right": [[0.98, 0]], "tip": [0.8, -0.3], "cuts": 4}


@pytest.mark.parametrize("spurs", [[], [FLICK], [FLICK, WING]])
def test_one_closed_piece_of_quads(spurs):
    points, quads, thick, height, pins = plate.net(TOP, LOW, spurs)
    sheet = np.stack([points[:, 0], np.zeros(len(points)), points[:, 1]], 1)
    normals = np.tile([0.0, -1, 0], (len(points), 1))
    verts, faces, _ = plate.thicken(sheet, quads, normals, thick * 0.05)
    directed = Counter((f[k], f[(k + 1) % 4]) for f in faces for k in range(4))
    assert set(directed.values()) == {1} and all((b, a) in directed for a, b in directed)
    parent = list(range(len(verts)))
    for a, b in directed:
        while parent[a] != a:
            a = parent[a]
        while parent[b] != b:
            b = parent[b]
        parent[a] = b
    assert sum(parent[i] == i for i in range(len(verts))) == 1
    assert height.min() >= 0 and height.max() <= 1 and max(pins) < len(points)


def test_a_sheet_spans_a_hollow_and_stays_in_front():
    points, quads, *_, pins = plate.net(TOP, LOW)
    surface = 0.3 * np.exp(-(((points[:, 0] - 0.5) / 0.1) ** 2))  # a pit away from the viewer at -Y
    y = plate.drape(quads, surface, 0.0, pins)
    assert (y <= surface + 1e-9).all()
    assert y[np.abs(points[:, 0] - 0.5) < 0.05].max() < 0.1
