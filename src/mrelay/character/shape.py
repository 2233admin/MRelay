# SPDX-License-Identifier: GPL-3.0-only
"""Proportions of the doll base as ratios anyone can read off a picture, and the moves that reach them.

The base never changes topology, so a point that is the waist stays the waist. Which part a point belongs to is read
from `rest`, the base as shipped (6.84 tall); what is measured and moved is the figure in the scene.
"""

from __future__ import annotations

import numpy as np

# name: (what it is, how to read it off a front view)
RATIOS = {
    "heads": "全高 ÷ 头高（下巴到头顶，不含头发）",
    "head_height": "头高 ÷ 头宽（不含耳朵）",
    "head_depth": "头前后深 ÷ 头宽",
    "legs": "裆的高度 ÷ 下巴的高度",
    "shoulder": "肩宽 ÷ 头宽",
    "chest": "胸宽 ÷ 头宽",
    "waist": "腰宽 ÷ 头宽",
    "hip": "胯宽 ÷ 头宽",
    "arm": "肩到指尖 ÷ 头宽",
    "upper_arm": "上臂粗 ÷ 头宽",
    "thigh": "大腿粗 ÷ 头宽",
    "calf": "小腿粗 ÷ 头宽",
}
EAR = slice(373, 462)
CROTCH, CHIN, SHOULDER, LEG = 2.13, 4.35, 0.52, 0.29  # places on `rest`


def ease(v, lo, hi):
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _near(rest, z, wide=0.08, x=(0.0, 0.62)):
    away = np.abs(rest[:, 0])
    return (np.abs(rest[:, 2] - z) < wide) & (away >= x[0]) & (away <= x[1])


def _span(p, mask, axis):
    return float(np.ptp(p[mask, axis]))


def measure(body, head, body_rest, head_rest):
    """Every ratio of the figure. `head` is the half head."""
    skin = np.ones(len(head), bool)
    skin[EAR] = False
    chin = float(head[skin & (head_rest[:, 2] < 4.6), 2].min())
    crown = float(head[skin, 2].max())
    ground = float(body[:, 2].min())
    outer = skin & (np.abs(head_rest[:, 2] - 5.7) < 0.35)
    wide = 2 * float(head[outer, 0].max())
    tall = crown - chin
    middle = (np.abs(body_rest[:, 0]) < 1e-3) & (body_rest[:, 2] < 2.6)
    crotch = float(body[middle, 2].min())
    side = body_rest[:, 0] > 0
    joint = float(body[_near(body_rest, 3.95, 0.12, (0.4, 0.62)), 0].max())
    limb = lambda x: side & (np.abs(body_rest[:, 0] - x) < 0.06) & (body_rest[:, 2] > 3.7)  # noqa: E731
    out = {
        "heads": (crown - ground) / tall,
        "head_height": tall / wide,
        "head_depth": _span(head, skin, 1) / wide,
        "legs": (crotch - ground) / (chin - ground),
        "shoulder": 2 * joint / wide,
        "chest": _span(body, _near(body_rest, 3.6), 0) / wide,
        "waist": _span(body, _near(body_rest, 3.2), 0) / wide,
        "hip": _span(body, _near(body_rest, 2.4), 0) / wide,
        "arm": (float(body[:, 0].max()) - joint) / wide,
        "upper_arm": _span(body, limb(1.0), 2) / wide,
        "thigh": _span(body, side & _near(body_rest, 1.75), 0) / wide,
        "calf": _span(body, side & _near(body_rest, 0.95), 0) / wide,
    }
    return {k: round(float(v), 4) for k, v in out.items()}


def _along(z, knots):
    """A smooth factor along the height."""
    z0, f = np.array([k[0] for k in knots]), np.array([k[1] for k in knots])
    fine = np.arange(-0.5, 5.5, 0.02)
    v = np.interp(fine, z0, f)
    k = np.exp(-(np.linspace(-2, 2, 21) ** 2) / 2)
    return np.interp(z, fine, np.convolve(np.pad(v, 10, mode="edge"), k / k.sum(), "valid"))


def move_body(p, rest, f):
    """f: factor per ratio, 1 = leave as it is."""
    p = p.copy()
    s = np.sign(rest[:, 0])
    x, y, z = np.abs(p[:, 0]), p[:, 1].copy(), p[:, 2].copy()
    ax, rz = np.abs(rest[:, 0]), rest[:, 2]
    ground = z.min()
    mark = lambda mask: float(z[mask].mean())  # noqa: E731

    if f["legs"] != 1:
        low, crotch = mark(np.abs(rz - 0.35) < 0.06), float(z[(ax < 1e-3) & (rz < 2.6)].min())
        top = mark(np.abs(rz - 4.45) < 0.08)
        want = ground + (crotch - ground) * f["legs"]
        old, new = (
            np.array([ground, low, crotch, top, top + 10]),
            np.array([ground, low, want, top, top + 10]),
        )
        fine = np.linspace(ground - 1, top + 1, 400)
        k = np.exp(-(np.linspace(-2, 2, 61) ** 2) / 2)
        shift = np.convolve(np.pad(np.interp(fine, old, new) - fine, 30, mode="edge"), k / k.sum(), "valid")
        z = z + np.interp(z, fine, shift) * ease(rz, 0.25, 0.5)  # rounded, so the thigh does not kink

    arm = ease(ax, 0.40, 0.66) * ease(rz, 3.5, 3.72)
    leg = 1 - ease(rz, 1.55, 2.4)
    width = _along(rz, [(2.1, f["hip"]), (2.5, f["hip"]), (3.2, f["waist"]), (3.62, f["chest"]), (3.95, f["shoulder"]), (4.15, f["shoulder"]), (4.4, 1.0)])  # fmt: skip
    depth = (
        _along(rz, [(2.1, f["hip"]), (2.5, f["hip"]), (3.2, f["waist"]), (3.62, f["chest"]), (4.0, 1.0)])
        ** 0.7
    )
    joint = float(x[(np.abs(rz - 3.95) < 0.12) & (ax > 0.4) & (ax < 0.62)].max())
    centre = float(x[rz < 0.3].min() + x[rz < 0.3].max()) / 2
    thick = _along(rz, [(0.3, 1.0), (0.6, f["calf"]), (1.2, f["calf"]), (1.6, f["thigh"]), (2.0, f["thigh"])])

    trunk_x = x * width
    leg_x = centre * (1 + (f["hip"] - 1) * 0.5 * ease(rz, 0.4, 2.0)) + (x - centre) * thick
    leg_x = np.where(ax < 0.045, np.minimum(leg_x, x), leg_x)
    arm_x = joint * f["shoulder"] + (x - joint) * f["arm"]
    nx = trunk_x * (1 - leg) + leg_x * leg
    nx = nx * (1 - arm) + arm_x * arm
    ny = y * (depth * (1 - leg) + thick * leg)
    hand = ease(ax, 1.70, 1.89)
    fat = 1 + (f["upper_arm"] - 1) * arm * (1 - hand)
    line = float(z[(np.abs(ax - 1.0) < 0.06) & (rz > 3.7)].mean())
    ny = ny * (1 - arm) + y * fat * arm
    nz = z + (z - line) * (fat - 1) * arm
    nx[rest[:, 0] == 0] = 0
    return np.stack([nx * s, ny, nz], 1)


def move_head(p, f):
    return p * [1 / f["head_height"], f["head_depth"] / f["head_height"], 1]


def heads(body, chin, tall, want):
    """Scale the body under the head until the figure is `want` heads tall. Returns body, how far the head rises."""
    ground = body[:, 2].min()
    k = (want - 1) * tall / (chin - ground)
    out = body.copy()
    out[:, :2] *= k**0.5
    out[:, 2] = ground + (out[:, 2] - ground) * k
    return out, (chin - ground) * (k - 1)
