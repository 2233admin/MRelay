# SPDX-License-Identifier: GPL-3.0-only
"""表情做到头也不能坏：眼皮合得上、睫毛是一条顺的弧线、上唇不跟着下巴走。"""

import numpy as np

from mrelay.character import expression


def eye(step=0.0):
    """一只画出来的眼睛的开口：下面圆、上面平，`step` 是两个眼角直上直下的台阶。"""
    x = np.linspace(0.2, 0.9, 60)
    u = (x - x[0]) / (x[-1] - x[0])
    low = 0.1 - 0.35 * np.sqrt(np.clip(u * (1 - u) * 4, 0, 1)) - step / 2
    top = 0.1 + 0.08 * np.sin(np.pi * u) + step / 2
    y = -1 + 0.3 * u
    return np.vstack([np.c_[x, y, low], np.c_[x, y, top][::-1]])


def test_shut_lids_meet_on_one_line():
    lid = eye(0.1)
    x, *_ = expression.closed(lid)
    q = expression.blink(lid, lid, None, None)
    bottom, top = q[:60], q[60:][::-1]
    assert np.abs(top[:, 2] - bottom[:, 2]).max() < 0.05 * 0.45
    assert np.abs(q[:, 1] - lid[:, 1]).max() < 0.3  # flat in the face, no bulge
    assert len(x) == 60


def test_lashes_of_a_shut_eye_are_one_smooth_arc():
    lid = eye(0.12)
    lash = lid[60:] + np.array([0, -0.01, 0.01])
    q = expression.blink(lash, lid, None, None, "Lash")
    u = np.linspace(0, 1, 60)
    z = np.interp(u, (q[:, 0] - 0.2) / 0.7, q[:, 2]) if q[0, 0] < q[-1, 0] else q[::-1, 2]
    assert np.abs(z - np.polyval(np.polyfit(u, z, 4), u)).max() < 0.01
    assert z[30] < z[0] and z[30] < z[-1]  # it hangs down between its corners


def test_only_the_lower_lip_goes_down_with_the_chin():
    turn = np.linspace(-np.pi, np.pi, 40, endpoint=False)
    lips = np.c_[0.07 * np.cos(turn), np.full(40, -1.4), 0.004 * np.sin(turn) - 0.6]
    neck = np.array([[0, 0, -1.5]])
    inner = np.array([[0.0, -1.38, -0.63], [0.0, -1.38, -0.63]])  # the same place: once of each lip
    q = expression.jaw(inner, lips, neck, 0.1, np.array([-1.0, 1.0]))
    assert np.allclose(q[0], inner[0])
    assert q[1, 2] < inner[1, 2] - 0.05


def test_a_small_mouth_leaves_the_cheeks_alone():
    turn = np.linspace(-np.pi, np.pi, 40, endpoint=False)
    lips = np.c_[0.07 * np.cos(turn), np.full(40, -1.4), 0.004 * np.sin(turn) - 0.6]
    neck = np.array([[0, 0, -1.9]])
    face = np.array([[0.0, -1.35, -0.85], [0.8, -1.2, -0.85]])
    moved = (face - expression.jaw(face, lips, neck, 0.1))[:, 2]
    assert moved[0] > 0.08 and moved[1] < 0.02
