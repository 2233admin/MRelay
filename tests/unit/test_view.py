# SPDX-License-Identifier: GPL-3.0-only
"""One camera and one shape over another, on solids made of numbers."""

import numpy as np
import pytest

from mrelay.vision import view


def boxes(*told):
    """Triangles of boxes [x0, y0, z0, x1, y1, z1]."""
    out = []
    for b in told:
        c = np.array(
            [[b[i * 3], b[j * 3 + 1], b[k * 3 + 2]] for k in (0, 1) for j in (0, 1) for i in (0, 1)], float
        )
        for q in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
            out += [c[[q[0], q[1], q[2]]], c[[q[0], q[2], q[3]]]]
    return np.array(out)


# A chair: its back stands behind (+Y), one arm on its left side (+X). Seen from anywhere it looks different.
CHAIR = boxes(
    [-1, -1, 1, 1, 1, 1.2], [-1, 0.8, 1.2, 1, 1, 3], [0.8, -1, 1.2, 1, 0.8, 1.9],
    [-1, -1, 0, -0.8, -0.8, 1], [0.8, -1, 0, 1, -0.8, 1], [-1, 0.8, 0, -0.8, 1, 1], [0.8, 0.8, 0, 1, 1, 1],
)  # fmt: skip


def spun(profile, many=48):
    """Triangles of a turned body from [[radius, height], ...]."""
    p = np.array(profile, float)
    t = np.linspace(0, 2 * np.pi, many, endpoint=False)
    ring = np.stack(
        [p[:, None, 0] * np.cos(t), p[:, None, 0] * np.sin(t), np.repeat(p[:, None, 1], many, 1)], -1
    )
    a, b, c, d = ring[:-1], np.roll(ring, -1, 1)[:-1], np.roll(ring, -1, 1)[1:], ring[1:]
    return np.concatenate(
        [np.stack([a, b, c], 2).reshape(-1, 3, 3), np.stack([a, c, d], 2).reshape(-1, 3, 3)]
    )


VASE = spun([[0, 0], [0.7, 0], [1.1, 0.8], [0.9, 1.6], [0.35, 2.2], [0.5, 2.7], [0, 2.7]])


def test_the_sides_are_where_blender_has_them():
    v = view.View(0, 0, 10, 50, 60)
    assert v.project([1, 0, 0])[:2] == pytest.approx([60, 60])
    assert v.project([0, 0, 1])[:2] == pytest.approx([50, 50])
    assert v.project([0, -1, 0])[2] < v.project([0, 1, 0])[2]  # the front is near
    side = view.View(90, 0, 10, 50, 60)  # from +X the front looks to the left
    assert side.project([0, -1, 0])[:2] == pytest.approx([40, 60])
    assert side.project([1, 0, 0])[2] < side.project([-1, 0, 0])[2]
    down = view.View(0, 90, 10, 50, 60)
    assert down.project([0, -1, 0])[:2] == pytest.approx([50, 70])
    assert down.project([0, 0, 1])[2] < down.project([0, 0, 0])[2]
    assert view.turn_of("back") == 180 and view.turn_of("-30") == 330
    with pytest.raises(ValueError):
        view.turn_of("oben")


@pytest.mark.parametrize("solid", [CHAIR, VASE], ids=["chair", "vase"])
def test_the_frame_holds_all_and_an_area_is_an_area(solid):
    v, (tall, wide) = view.framed(solid, 0, 0, 500)
    number, _ = view.shown(v, solid, tall, wide)
    on = number >= 0
    assert max(tall, wide) == pytest.approx(500, abs=2)
    assert not (on[0].any() or on[-1].any() or on[:, 0].any() or on[:, -1].any())
    y, x = np.nonzero(on)
    span = solid.reshape(-1, 3).max(0) - solid.reshape(-1, 3).min(0)
    assert np.ptp(x) + 1 == pytest.approx(span[0] * v.scale, abs=1.5)
    assert np.ptp(y) + 1 == pytest.approx(span[2] * v.scale, abs=1.5)


@pytest.mark.parametrize("solid", [CHAIR, VASE], ids=["chair", "vase"])
@pytest.mark.parametrize("turn", [0, 90, 215])
def test_a_model_is_laid_over_its_own_picture(solid, turn):
    true = view.View(turn, 0, 83.0, 262.4, 401.7)
    want = view.shown(true, solid, 460, 520)[0] >= 0
    found, share = view.placed(want, solid, turn)
    have = view.shown(found, solid, 460, 520)[0] >= 0
    assert share > 0.97 and view.overlap(want, have) > 0.975
    assert found.scale == pytest.approx(83, rel=0.01)
    off = view.apart(want, have)
    assert off["mean"] < 0.8 and off["most"] < 4


def test_the_angle_of_a_picture_is_found_and_a_round_body_has_none():
    for turn in (35, 90, 304):
        want = view.shown(view.View(turn, 0, 70.0, 200, 260), CHAIR, 320, 400)[0] >= 0
        best = view.turned(want, CHAIR)
        near = [abs((t - turn + 180) % 360 - 180) for t, _ in best]
        # a flat shape alone cannot tell a side from the one straight behind it where both are mirrored
        assert min(near) <= 1.5 and best[0][1] > 0.95
    around = view.turned(view.shown(view.View(60, 0, 70.0, 200, 260), CHAIR, 320, 400)[0] >= 0, CHAIR, 90, 45)
    assert around[0][0] == pytest.approx(60, abs=1.5)
    want = view.shown(view.View(0, 0, 70.0, 200, 260), VASE, 320, 400)[0] >= 0
    shares = [s for _, s in view.turned(want, VASE, 0, 45)]
    assert max(shares) - min(shares) < 0.02


@pytest.mark.parametrize("solid", [CHAIR, VASE], ids=["chair", "vase"])
def test_the_quick_outline_is_the_same_as_the_full_picture(solid):
    for turn, tilt in ((0, 0), (33, 12), (200, -40)):
        v, (tall, wide) = view.framed(solid, turn, tilt, 300)
        assert np.array_equal(view.outline(v, solid, tall, wide), view.shown(v, solid, tall, wide)[0] >= 0)
        cut = view.View(turn, tilt, v.scale, v.x - 90, v.y + 40)  # partly outside of the picture
        assert np.array_equal(
            view.outline(cut, solid, tall, wide), view.shown(cut, solid, tall, wide)[0] >= 0
        )


def test_what_sticks_out_and_what_is_missing_are_told_apart():
    want = np.zeros((200, 300), bool)
    want[50:150, 100:200] = True
    have = want.copy()
    have[90:110, 200:230] = True
    have[50:80, 100:120] = False
    off = view.apart(want, have)
    assert off["most"] == pytest.approx(30, abs=1) and off["at"][0] == pytest.approx(229.5)
    signs = {np.sign(s[2]): s for s in reversed(off["spots"])}
    assert signs[1][0] > 200 and signs[-1][0] < 125 and signs[-1][1] < 85
    same = view.apart(want, want)
    assert same["most"] == 0 and same["spots"] == [] and view.overlap(want, want) == 1
    with pytest.raises(ValueError):
        view.apart(want, want & False)
