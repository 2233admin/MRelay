# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Bone chains and joints, on shapes built here, so where everything should be is known."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mrelay.asset import chains, joints, palm


def bent_tube():
    """A tube of radius 0.05 that hangs down a quarter circle of radius 1, from (0, 0, 1) to (1, 0, 0)."""
    t = np.linspace(0, np.pi / 2, 60)[:, None]
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)[None, :]
    wide = 1 - 0.05 * np.cos(a)
    rings = np.stack([1 - wide * np.cos(t), 0.05 * np.sin(a) + 0 * t, wide * np.sin(t)], 2)
    return rings[::-1].reshape(-1, 3)


def test_blend_gives_every_point_one_whole():
    w = chains.blend(np.linspace(-1, 6, 200), 4)
    assert w.shape == (200, 5)
    assert np.allclose(w.sum(1), 1)
    assert w.min() >= 0
    assert w[0, 0] == 1 and w[-1, -1] == 1  # the root is held, the far end follows the last bone


def test_middle_runs_down_a_bent_tube():
    line = chains.middle(bent_tube(), many=6)
    assert line.shape == (6, 3)
    assert (np.diff(line[:, 2]) < 0).all()
    off = np.linalg.norm(line[:, [0, 2]] - (1, 0), axis=1) - 1
    assert np.abs(off).max() < 0.06  # stays inside the tube
    assert chains.middle(bent_tube()[:11]) is None


def test_ring_shares_between_the_two_nearest_chains():
    each = 2 * np.pi / 8
    down = np.linspace(1, 0, 4)
    turns = [i * each for i in range(8)]
    lines = [np.stack([np.full(4, np.cos(a)), np.full(4, np.sin(a)), down], 1) for a in turns]
    turn = np.array([2, 2.5, 7.5]) * each
    w = chains.ring(np.stack([np.cos(turn), np.sin(turn), np.zeros(3)], 1), lines)
    assert w.shape == (3, 8, 4)
    assert np.allclose(w.sum((1, 2)), 1)
    used = w[:, :, 1:].sum(2)
    assert np.nonzero(used[0] > 1e-9)[0].tolist() == [2]  # on a chain: that one alone
    assert np.allclose(used[1, [2, 3]], 0.5)  # half a step on: the two beside it
    assert np.allclose(used[2, [7, 0]], 0.5)  # and round the end of the circle
    top = chains.ring(np.array([[1.0, 0, 1]]), lines)
    assert top[0, 0, 0] == pytest.approx(1)  # what is held is counted under the first chain


def test_pieces_are_what_is_joined():
    found = chains.pieces(7, np.array([[0, 1], [2, 3], [3, 4], [1, 5]]))
    assert sorted(p.tolist() for p in found) == [[0, 1, 5], [2, 3, 4], [6]]


def doll():
    """(points, triangles) of a person in a T pose, built of cubes a centimetre wide, facing -Y."""
    full = np.zeros((174, 40, 164), bool)
    x0, y0 = 87, 24

    def box(x, y, z):
        full[x0 + x[0] : x0 + x[1], y0 + y[0] : y0 + y[1], z[0] : z[1]] = True

    for s in (1, -1):

        def limb(x, y, z, s=s):
            box(x if s > 0 else (-x[1], -x[0]), y, z)

        limb((2, 14), (-16, 6), (0, 8))  # foot
        limb((4, 12), (-4, 4), (8, 18))  # ankle
        limb((2, 14), (-6, 6), (18, 76))  # leg
        limb((15, 56), (-6, 6), (114, 126))  # arm
        limb((56, 61), (-4, 4), (116, 124))  # wrist
        limb((61, 72), (-7, 7), (117, 123))  # palm
        for y, end in ((-7, 83), (-3, 84), (1, 83), (5, 81)):
            limb((72, end), (y, y + 2), (118, 120))  # fingers, the middle one the furthest out
        limb((69, 76), (-10, -8), (118, 120))  # thumb, two thirds of the hand as on people
        limb((69, 71), (-8, -7), (118, 120))
    box((-16, 16), (-8, 8), (76, 126))  # trunk
    box((-5, 5), (-5, 5), (126, 138))  # neck
    box((-11, 11), (-11, 11), (138, 162))  # head

    points, faces, n = [], [], 0
    for axis in range(3):
        u, v = np.eye(3, dtype=int)[[(axis + 1) % 3, (axis + 2) % 3]]
        for way in (1, -1):
            at = np.argwhere(full & ~np.roll(full, -way, axis))
            base = at + (np.eye(3, dtype=int)[axis] if way > 0 else 0)
            points.append(np.stack([base, base + u, base + u + v, base + v], 1).reshape(-1, 3))
            faces.append(n + np.arange(len(at) * 4).reshape(-1, 4))
            n += len(at) * 4
    points, same = np.unique(np.concatenate(points), axis=0, return_inverse=True)
    faces = same.ravel()[np.concatenate(faces)]
    points = (points - (x0, y0, 0)) * 0.01
    return points, np.concatenate([faces[:, :3], faces[:, [0, 2, 3]]])


def test_joints_of_a_doll_sit_where_its_parts_are():
    found = joints.measure(*doll())
    hand, elbow, shoulder = (found[n] for n in ("hand_l", "lowerarm_l", "upperarm_l"))
    assert 0 < shoulder[0] < elbow[0] < hand[0] < found["middle_01_l"][0] < found["middle_tip_l"][0]
    assert found["thigh_l"][2] > found["calf_l"][2] > found["foot_l"][2] > 0
    assert found["pelvis"][2] < found["spine_03"][2] < found["neck_01"][2] < found["head"][2]
    assert found["head"][2] < found["head_top"][2]

    bones = {name: (head, tail) for name, _, head, tail in joints.skeleton(found)}
    left = [n for n in bones if n.endswith("_l")]
    assert len(left) == 23  # eight of the limbs and three to a finger
    for name in left:
        for a, b in zip(bones[name], bones[name[:-2] + "_r"], strict=True):
            assert np.allclose(a * (-1, 1, 1), b)


def test_fingers_are_named_from_the_thumb_across():
    found = joints.measure(*doll())
    across = [found[f"{f}_tip_l"][1] for f in ("thumb", "index", "middle", "ring", "pinky")]
    assert across == sorted(across)


def test_a_hand_is_measured_along_its_skin():
    points, faces = doll()
    hand = palm.read(points, faces)
    assert hand["手指数"] == 5
    for name in ("食指和中指", "中指和无名指", "无名指和小指"):
        assert 0.45 < hand[f"{name}的指缝 / 手长"] < 0.65  # the palm is about half of the hand
    bigger = palm.read(points * 3 + (0, 0, 1), faces)
    assert all(np.isclose(hand[k], bigger[k]) for k in hand)


def test_a_hand_nobody_has_is_told_with_what_it_should_be():
    good = {k: (low + high) / 2 for k, (low, high) in palm.RANGES.items()}
    assert palm.odd(good) == {}
    webbed = {**good, "食指和中指的指缝 / 手长": 0.9, "手指数": 4.0}
    told = palm.odd(webbed)
    assert set(told) == {"食指和中指的指缝 / 手长", "手指数"}
    assert told["手指数"] == (4.0, 5, 5)


def test_bind_poses_are_directions():
    poses = json.loads(Path(joints.__file__).with_name("bind_pose.json").read_text(encoding="utf8"))
    for name in "AT":
        for way in poses[name].values():
            assert np.isclose(np.linalg.norm(way), 1, atol=1e-3)
    assert poses["T"]["upperarm_l"] == [1, 0, 0]
    assert poses["A"]["upperarm_l"][2] < 0


@pytest.mark.parametrize("first", ["home", "mrelay.asset.twist"])
def test_the_rig_tools_reach_every_plain_package_without_the_plugin(first):
    """Whichever comes first, the solvers are there by name: an empty stand-in once hid them."""
    root = Path(__file__).parents[2]
    code = (
        f"import sys; sys.path[:0] = [{str(root / 'tools' / 'rig')!r}]; import home; import {first}; "
        "from mrelay.asset import residual, twist; from mrelay.fitting import levenberg_marquardt"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
