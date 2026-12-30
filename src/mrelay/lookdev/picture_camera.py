# SPDX-License-Identifier: GPL-3.0-only
"""The camera a picture was drawn from, worked out from the corners of a box or the rim of a circle in it.

The world has Z up and the thing stands on Z = 0. The view has x right, y down and z ahead. Pure numpy.
"""

from __future__ import annotations

import numpy as np

SHAPES = ("box", "circle")
TRUST = 10.0  # how firmly the picture's middle is taken for the lens's middle, in pixels per width


def project(places, eye, turn, lens, shift, width, height):
    """Pixels of places in the world, and how far ahead of the camera they are."""
    seen = (places - eye) @ turn
    ahead = np.where(seen[:, 2] > 1e-6, seen[:, 2], 1e-6)
    x = width * (0.5 - shift[0]) + lens * width * seen[:, 0] / ahead
    y = height * 0.5 + width * shift[1] + lens * width * seen[:, 1] / ahead
    return np.stack([x, y], 1), seen[:, 2]


def _view(p):
    """Eye and axes: distance, round, up, roll."""
    far, around, up, roll = np.exp(p[0]), *p[1:4]
    eye = far * np.array([np.cos(up) * np.sin(around), -np.cos(up) * np.cos(around), np.sin(up)])
    ahead = -eye / far
    right = np.array([np.cos(around), np.sin(around), 0.0])
    down = np.cross(ahead, right)
    right, down = right * np.cos(roll) + down * np.sin(roll), down * np.cos(roll) - right * np.sin(roll)
    return eye, np.stack([right, down, ahead], 1)


# PROTECTED-FITTING-HOOK: BEGIN picture_camera_fit
def _fit(off, start, rounds=60, *, robust_delta=None, robust_slice=None, group_size=1):
    """Least squares / robust Huber-IRLS by central-difference Levenberg-Marquardt."""
    from ..fitting.robust_lm import levenberg_marquardt

    return levenberg_marquardt(
        off,
        start,
        rounds=rounds,
        robust_delta=robust_delta,
        robust_slice=robust_slice,
        group_size=group_size,
    )


# PROTECTED-FITTING-HOOK: END picture_camera_fit


def _box(p):
    """Width 1, middle of the ground face at the origin: top near left, near right, far right, far left, then
    the bottom near left, near right, far left, far right."""
    deep, tall = np.exp(p[7]) / 2, np.exp(p[8])
    flat = np.array([(-0.5, -deep), (0.5, -deep), (0.5, deep), (-0.5, deep)])
    low = flat[[0, 1, 3, 2]]
    return np.concatenate([np.c_[flat, np.full(4, tall)], np.c_[low, np.zeros(4)]])


def solve(shape, points, width, height, across=None, center=None):
    """place, turn (columns right, down, ahead), lens in parts of the width, shift as Blender counts it."""
    if points.shape[1] != 2:
        raise ValueError("每个点要两个数：图上的 x 和 y")
    if shape == "box":
        if not 6 <= len(points) <= 8:
            raise ValueError("box 要按顺序给 6 到 8 个角，看不见的写 [-1, -1]")
        known = (points >= 0).all(axis=1)
        if known.sum() < 6 or known[:4].sum() < 3 or known[4:].sum() < 2:
            raise ValueError("box 至少要 6 个看得见的角，其中顶面 3 个、底面 2 个")
    elif len(points) < 6:
        raise ValueError("circle 至少要圆边上的 6 个点")
    elif across is None or across.shape != (2, 2):
        raise ValueError("circle 要用 across 给出横向：图上从左到右两个点")
    elif center is not None and center.shape != (1, 2):
        raise ValueError("center 是一个点，写成 [[x, y]]")

    def flat(at, p):
        eye, turn = _view(p)
        lens = np.exp(p[4]) * width
        over = (at[:, 0] - width * (0.5 - p[5])) / lens
        down = (at[:, 1] - height / 2 - width * p[6]) / lens
        ray = np.stack([over, down, np.ones(len(at))], 1)
        ray = ray @ turn.T
        fall = np.where(ray[:, 2] < -1e-4, ray[:, 2], -1e-4)
        return (eye + ray * (-eye[2] / fall)[:, None])[:, :2]

    def off(p):
        eye, turn = _view(p)
        held = [
            TRUST * p[5],
            TRUST * p[6],
            1.5 * (p[4] - np.log(1.2)),
            40 * max(0.05 - p[2], 0),
            40 * max(p[2] - 1.55, 0),
        ]
        if shape == "box":
            at, _ = project(_box(p), eye, turn, np.exp(p[4]), p[5:7], width, height)
            return np.concatenate([((at[: len(points)] - points)[known] / width * 640).ravel(), held])
        rim = np.linalg.norm(flat(points, p), axis=1) - 1.0
        way = np.diff(flat(across, p), axis=0)[0]
        way = way / max(np.linalg.norm(way), 1e-9)
        level = [100 * way[1], 100 * max(-way[0], 0.0), 5.0 * p[3]]
        middle = [] if center is None else flat(center, p)[0] * 200
        return np.concatenate([rim * 200, level, middle, held])

    # PROTECTED-FITTING-HOOK: BEGIN picture_camera_multistart
    from ..fitting.robust_lm import multistart_lm

    starts = [
        [*([np.log(3.0), around, up, 0.0, np.log(1.2), 0.0, 0.0]), *([0.3, -1.2] if shape == "box" else [])]
        for around in np.linspace(-np.pi, np.pi, 12, endpoint=False)
        for up in (0.35, 0.8, 1.2)
    ]
    if shape == "box":
        data_len = 2 * int(known.sum())
        r_delta, r_slice, g_size = 3.0, slice(0, data_len), 2
    else:
        data_len = len(points)
        r_delta, r_slice, g_size = 3.0, slice(0, data_len), 1
    p, _ = multistart_lm(
        off,
        starts,
        coarse_rounds=8,
        refine_top=3,
        refine_rounds=25,
        polish_rounds=80,
        robust_delta=r_delta,
        robust_slice=r_slice,
        group_size=g_size,
        redescending_polish=True,
    )
    # PROTECTED-FITTING-HOOK: END picture_camera_multistart
    eye, turn = _view(p)
    lens = float(np.exp(p[4]))
    if shape == "box":
        at, ahead = project(_box(p), eye, turn, lens, p[5:7], width, height)
        gap = np.linalg.norm(at[: len(points)] - points, axis=1)[known].max()
        size = {"width": 1.0, "depth": float(np.exp(p[7])), "height": float(np.exp(p[8]))}
        if ahead.min() <= 0:
            raise ValueError("解出来有角在相机后面：检查 points 的顺序")
    else:
        ground = flat(points, p)
        rim = ground / np.linalg.norm(ground, axis=1)[:, None]
        at, _ = project(np.c_[rim, np.zeros(len(rim))], eye, turn, lens, p[5:7], width, height)
        gap = np.linalg.norm(at - points, axis=1).max()
        size = {"radius": 1.0}
    return {
        "place": eye.tolist(),
        "turn": turn.tolist(),
        "lens": lens,
        "shift": [float(p[5]), float(p[6])],
        "shape": size,
        "off": float(gap),
    }


def sample(rgb, at, ahead):
    """The picture between its pixels; black where it does not reach."""
    height, width = rgb.shape[:2]
    x, y = at[:, 0] - 0.5, at[:, 1] - 0.5
    inside = (ahead > 0) & (x >= 0) & (y >= 0) & (x <= width - 1) & (y <= height - 1)
    x, y = np.where(inside, x, 0.0), np.where(inside, y, 0.0)
    left, top = np.minimum(x.astype(int), width - 2), np.minimum(y.astype(int), height - 2)
    u, v = (x - left)[:, None], (y - top)[:, None]
    mixed = (rgb[top, left] * (1 - u) + rgb[top, left + 1] * u) * (1 - v)
    mixed += (rgb[top + 1, left] * (1 - u) + rgb[top + 1, left + 1] * u) * v
    return mixed * inside[:, None]


def ruled(rgb, left, top, per_unit, step):
    """Lines at every step, yellow for zero."""
    rgb = rgb.copy()
    for axis, start, way in ((1, left, 1), (0, top, -1)):
        count = rgb.shape[axis]
        ends = sorted((start, start + way * count / per_unit))
        if (ends[1] - ends[0]) / step > 400:
            raise ValueError("坐标线太密：把 grid 调大")
        for k in range(int(np.ceil(ends[0] / step)), int(ends[1] / step) + 1):
            at = min(max(int((k * step - start) * way * per_unit), 0), count - 1)
            line = (slice(None), at) if axis == 1 else (at,)
            rgb[line] = (1.0, 0.9, 0.1) if k == 0 else 0.5 * rgb[line] + 0.25
    return rgb
