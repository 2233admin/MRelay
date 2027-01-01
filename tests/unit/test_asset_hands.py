# SPDX-License-Identifier: GPL-3.0-only
"""Fingers are counted on bodies built of cubes, so how many there are and how long is known."""

import numpy as np
import pytest

from mrelay.asset.hands import fingers


def skin(full):
    """(points, triangles) of the outside of a block of cubes."""
    full = np.pad(full, 1)
    points, faces = [], []
    for axis in range(3):
        for way in (1, -1):
            bare = full & ~np.roll(full, -way, axis)
            at = np.argwhere(bare)
            u, v = np.eye(3, dtype=int)[[(axis + 1) % 3, (axis + 2) % 3]]
            base = at + (np.eye(3, dtype=int)[axis] if way > 0 else 0)
            quad = np.stack([base, base + u, base + u + v, base + v], 1)
            points.append(quad.reshape(-1, 3))
            faces.append(np.arange(len(quad) * 4).reshape(-1, 4))
    n = np.cumsum([0] + [len(p) for p in points])
    faces = np.concatenate([f + k for f, k in zip(faces, n, strict=False)])
    return np.concatenate(points).astype(float), np.concatenate([faces[:, :3], faces[:, [0, 2, 3]]])


def body(left, right, far=0.0):
    """A trunk with an arm to each side; every hand has fingers of the given lengths, 2 cubes thick, 2 apart;
    the whole is 200 cubes tall."""
    full = np.zeros((200, 30, 200), bool)
    full[80:120, 8:22, :] = True
    for side, lengths in ((1, left), (-1, right)):
        arm = np.zeros((100, 30, 200), bool)
        wide = slice(4, 6 + 4 * max(len(lengths) - 1, 2))
        arm[:60, wide, 140:150] = True
        arm[60:66, wide, 144:146] = True
        for i, n in enumerate(lengths):
            arm[66 : 66 + n, 4 + 4 * i : 6 + 4 * i, 144:146] = True
        full[100:] |= arm if side > 0 else False
        full[:100] |= arm[::-1] if side < 0 else False
    p, t = skin(full)
    return p / 200 + (far, 0, 0), t


@pytest.mark.parametrize("far", [0.0, 3.0])
def test_every_hand_is_counted_on_its_own_wherever_the_body_stands(far):
    p, t = body((8, 10, 11, 10, 8), (8, 10, 11, 10), far)
    assert (len(fingers(p, t, 1)), len(fingers(p, t, -1))) == (5, 4)


def test_lengths_come_longest_first_and_a_stump_is_shorter():
    p, t = body((8, 10, 11, 10, 8), (3, 4, 14, 4, 3))
    good, bad = fingers(p, t, 1), fingers(p, t, -1)
    assert good == sorted(good, reverse=True)
    assert good[1] / good[0] > 0.8 > bad[1] / bad[0]


def test_a_fist_and_a_single_finger_are_not_five():
    p, t = body((), (10,))
    assert len(fingers(p, t, 1)) < 5
    assert len(fingers(p, t, -1)) < 5
