# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pytest

from mrelay.asset import twist

SKELETON = [
    ("upperarm_l", "clavicle_l", (0, 0, 0), (3, 0, 0)),
    ("lowerarm_l", "upperarm_l", (3, 0, 0), (6, 0, 0)),
    ("hand_l", "lowerarm_l", (6, 0, 0), (7, 0, 0)),
]
NAMES = [n for n, *_ in SKELETON]


def round_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def arm():
    """A tube along X, every ring on the bone it lies by, the wrist shared half and half."""
    x, t = np.meshgrid(np.linspace(0, 7, 71), np.linspace(0, 2 * np.pi, 12, endpoint=False), indexing="ij")
    p = np.c_[x.ravel(), 0.4 * np.cos(t.ravel()), 0.4 * np.sin(t.ravel())]
    hand = np.interp(p[:, 0], [5.8, 6.2], [0, 1])
    fore = np.interp(p[:, 0], [2.8, 3.2], [0, 1])
    return p, np.c_[1 - fore, fore - hand, hand]


def posed(p, w, names, angle):
    """The palm turned over by `angle`; the twist bones go as far as their share says."""
    every = twist.table(NAMES)
    out = np.zeros_like(p)
    for i, n in enumerate(names):
        share = {"hand_l": 1.0}.get(n, every[n][2] if n in every and every[n][1] == "hand_l" else 0.0)
        out += w[:, [i]] * (p @ round_x(share * angle).T)
    return out


def kept(p, q, w):
    a, b = (np.array(v, float) for v in SKELETON[1][2:])
    return min(twist.section(p[r], q[r], b - a) for _, r in twist.rings(p, w, a, b))


def test_twist_bones_keep_the_forearm_round_when_the_palm_turns_over():
    p, w = arm()
    held = w[:, 1:].sum(1)
    bare = kept(p, posed(p, w, NAMES, np.radians(120)), held)
    more = twist.split(w, NAMES, p, SKELETON)
    names = [*NAMES, *(n for n, *_ in twist.bones(SKELETON))]
    assert bare < 0.5  # wrung like a sweet wrapper
    assert kept(p, posed(p, more, names, np.radians(120)), held) > 0.85


def test_undriven_twist_bones_change_nothing_and_a_point_keeps_four_bones():
    p, w = arm()
    more = twist.split(w, NAMES, p, SKELETON)
    names = [*NAMES, *twist.table(NAMES)]
    assert np.allclose(more.sum(1), 1) and (more > 0).sum(1).max() <= 4
    for part in NAMES:
        mine = [i for i, n in enumerate(names) if n.startswith(part[:-2])]
        assert np.allclose(more[:, mine].sum(1), w[:, NAMES.index(part)], atol=1e-9)


def test_the_shoulder_end_stays_behind_and_the_elbow_end_goes_along():
    every = twist.table(NAMES)
    p = np.array([[0.1, 0, 0.4], [2.99, 0, 0.4]])
    more = twist.split(np.array([[1.0, 0, 0], [1, 0, 0]]), NAMES, p, SKELETON)
    names = [*NAMES, *every]
    net = [
        sum(row[i] * (1 + (every[n][2] if n in every else 0)) for i, n in enumerate(names)) for row in more
    ]
    assert net[0] == pytest.approx(1 / 3) and net[1] > 0.95


def test_bones_lie_along_their_part_and_need_the_one_that_leads():
    got = {n: (parent, a, b) for n, parent, a, b in twist.bones(SKELETON)}
    assert set(got) == {f"{k}_twist_0{i}_l" for k in ("upperarm", "lowerarm") for i in (1, 2)}
    assert got["lowerarm_twist_01_l"][0] == "lowerarm_l" and np.allclose(
        got["lowerarm_twist_01_l"][1], (5, 0, 0)
    )
    assert not [n for n in twist.table(NAMES[:2]) if n.startswith("lowerarm")]


@pytest.mark.parametrize("angle", [0.0, 0.7, -1.9, 2.8])
def test_about_reads_the_turn_round_the_bone_only(angle):
    c, s = np.cos(angle), np.sin(angle)
    spin = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    swing = round_x(0.6)
    assert twist.about(spin) == pytest.approx(angle)
    assert twist.about(swing) == pytest.approx(0)
    assert twist.about(swing @ spin) == pytest.approx(angle)


def test_a_bangle_is_worn_and_a_sash_lying_beside_the_arm_is_not():
    a, b = np.zeros(3), np.array([0.0, 0.0, -1.0])
    t = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    bangle = np.c_[0.1 * np.cos(t), 0.1 * np.sin(t), np.full(30, -0.6)]
    s = np.linspace(-1, 1, 30)
    sash = np.c_[np.full(30, 0.1), s, -0.5 + 0.2 * s]
    assert twist.worn(bangle, a, b)
    assert not twist.worn(sash, a, b)
    assert not twist.worn(bangle - [0, 0, 2], a, b)  # round the line, but past its end
