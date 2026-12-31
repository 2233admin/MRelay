"""The numbers of `geometry.wiring` part good wiring from bad."""

import numpy as np
import pytest

from mrelay.geometry import wiring


def ball(rings, columns):
    """A ball of rings with a fan at both ends."""
    t, a = np.linspace(0, np.pi, rings + 2)[1:-1], np.arange(columns) * 2 * np.pi / columns
    body = [[np.sin(s) * np.cos(b), np.sin(s) * np.sin(b), np.cos(s)] for s in t for b in a]
    faces = []
    for r in range(rings - 1):
        for c in range(columns):
            d = (c + 1) % columns
            faces.append([r * columns + c, (r + 1) * columns + c, (r + 1) * columns + d, r * columns + d])
    top, low = len(body), len(body) + 1
    for c in range(columns):
        d = (c + 1) % columns
        faces += [[top, c, d], [low, (rings - 1) * columns + d, (rings - 1) * columns + c]]
    return wires([*body, [0, 0, 1], [0, 0, -1]], faces)


def wires(points, faces):
    total = np.array([len(f) for f in faces])
    return wiring.Wires(points, np.concatenate(faces), np.r_[0, np.cumsum(total)[:-1]], total)


def test_a_dense_ball_wastes_its_faces_and_a_low_one_does_not():
    dense, low = wiring.measure(ball(200, 288)), wiring.measure(ball(7, 12))
    assert dense["flat"] > 0.9 and low["flat"] == 0
    assert dense["fan"] == 288 and low["fan"] == 12
    said = wiring.faults(dense, most=20_000)
    assert len(said) == 3 and "20000" in said[0]
    assert wiring.faults(low) == []


def test_a_ball_is_closed_and_turned_one_way():
    told = wiring.measure(ball(7, 12))
    assert (told["torn"], told["open"], told["flipped"], told["pieces"]) == (0, 0, 0, 1)


def test_a_turned_face_and_a_third_face_are_told():
    square = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0], [1, 0, 1], [1, 1, 1]]
    assert wiring.measure(wires(square, [[0, 1, 2, 3], [1, 2, 5, 4]]))["flipped"] == 1
    third = wiring.measure(wires(square, [[0, 1, 2, 3], [1, 4, 5, 2], [1, 6, 7, 2]]))
    assert third["torn"] == 1 and "删掉" in wiring.faults(third)[0]


def test_rings_are_counted_only_where_they_are():
    rings = ball(9, 12).rings()
    assert len([q for q in rings if q[2] == 12]) >= 7
    top = [0, 0, 0.9]
    assert wiring.around(rings, top, 1.2) == 2  # the narrow rings about the end, not the wide ones
    assert wiring.around(rings, [1, 0, 0], 1.2) == 0  # nothing goes round a point on the side
    assert wiring.around(rings, [0.5, 0, 0.85], 1.2) == 0  # inside a ring, but not in its middle
    assert (
        wiring.around(rings, top, 1.9) == 0
    )  # the ball itself is no wider than that: an eyeball, not a face
    told = wiring.measure(ball(9, 12)) | {"rings": {"左眼": 0, "嘴": 5}}
    assert [f for f in wiring.faults(told) if "左眼" in f] and not [
        f for f in wiring.faults(told) if "嘴" in f
    ]


@pytest.mark.parametrize("buried,bad", [(0.12, False), (0.4, True)])
def test_pieces_stuck_through_each_other_are_a_fault(buried, bad):
    told = wiring.measure(ball(7, 12)) | {"buried": buried, "crossings": 9}
    assert bool(wiring.faults(told)) is bad
