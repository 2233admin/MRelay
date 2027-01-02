import numpy as np
import pytest

from mrelay.asset import layers


def sheet(w=17, h=33):
    """A hanging sheet with small ripples on it: the ripples are what must not be lost."""
    x, z = np.meshgrid(np.linspace(-0.1, 0.1, w), np.linspace(0, -0.4, h))
    points = np.column_stack([x.ravel(), 0.002 * np.sin(x * 200).ravel(), z.ravel()])
    at = np.arange(w * h).reshape(h, w)
    return points, [
        (int(at[j, i]), int(at[j, i + 1]), int(at[j + 1, i + 1]), int(at[j + 1, i]))
        for j in range(h - 1)
        for i in range(w - 1)
    ]


POINTS, FACES = sheet()
KNOWN = layers.handles(POINTS, FACES)


def low(layer, side=1):
    at = layers.middles(POINTS, KNOWN[layer])
    return str(int(np.argmax(-at[:, 2] + side * at[:, 0])))


def test_each_layer_has_more_handles_than_the_one_above():
    count = [len(groups) for groups in KNOWN]
    assert count == sorted(count)
    assert count[0] < count[1]


def test_a_moved_handle_goes_all_the_way_and_the_others_stay():
    name = low(0)
    after = layers.play(POINTS, FACES, [{"layer": 0, "move": {name: [0.03, 0, 0]}}], KNOWN)[-1]
    moved = layers.middles(after, KNOWN[0]) - layers.middles(POINTS, KNOWN[0])
    assert moved[int(name)] == pytest.approx([0.03, 0, 0], abs=1e-6)
    assert np.abs(np.delete(moved, int(name), 0)).max() < 1e-6


def test_the_ripples_are_still_there_after_the_big_shape_moved():
    move = {str(n): [0, 0.05, 0] for n in range(len(KNOWN[0]))}
    after = layers.play(POINTS, FACES, [{"layer": 0, "move": move}], KNOWN)[-1]
    assert after - POINTS == pytest.approx(np.tile([0, 0.05, 0], (len(POINTS), 1)), abs=1e-9)


def test_a_middle_edit_can_be_changed_and_the_later_one_is_done_again():
    first = {"layer": 0, "move": {low(0): [0.05, 0, 0]}}
    last = {"layer": 1, "move": {low(1, -1): [0, 0.02, 0]}}
    wrong = layers.play(POINTS, FACES, [first, last], KNOWN)[-1]
    less = layers.play(POINTS, FACES, [dict(first, move={low(0): [0.01, 0, 0]}), last], KNOWN)[-1]
    without = layers.play(POINTS, FACES, [dict(first, off=True), last], KNOWN)[-1]
    assert np.abs(wrong - POINTS)[:, 0].max() > 4 * np.abs(less - POINTS)[:, 0].max()
    assert np.abs(without - POINTS)[:, 0].max() < 1e-6
    for got in (wrong, less, without):
        assert np.abs(got - POINTS)[:, 1].max() == pytest.approx(0.02, rel=0.1)


def test_harm_sees_a_fold_and_passes_a_gentle_edit():
    gentle = layers.play(POINTS, FACES, [{"layer": 0, "move": {low(0): [0.01, 0, 0]}}], KNOWN)[-1]
    assert layers.harm(POINTS, gentle, FACES)["folded"] == 0
    wild = layers.play(POINTS, FACES, [{"layer": 1, "move": {low(1): [-0.25, 0, 0.3]}}], KNOWN)[-1]
    assert layers.harm(POINTS, wild, FACES)["folded"] > 0


def test_a_wrong_handle_says_which_edit():
    with pytest.raises(ValueError, match="第 1 条的抓手 9999"):
        layers.play(POINTS, FACES, [{"layer": 0, "move": {"9999": [0, 0, 0]}}], KNOWN)


def test_from_the_left_side_right_is_back_and_nearer_is_her_left():
    name = low(0)
    after = layers.play(POINTS, FACES, [{"layer": 0, "turn": 90, "move": {name: [0.01, 0.02, 0.03]}}], KNOWN)[
        -1
    ]
    went = layers.middles(after, KNOWN[0])[int(name)] - layers.middles(POINTS, KNOWN[0])[int(name)]
    assert went == pytest.approx([0.03, 0.01, 0.02], abs=1e-6)
