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
    "neck": "脖子粗 ÷ 头宽",
    "hand": "手长（手腕到指尖）÷ 头宽",
    "foot": "脚长 ÷ 头宽",
}
EAR = slice(373, 462)
WRIST = 1.89  # on `rest`
CROTCH = 2.27, 2.6  # on `rest`: the middle line in front of and behind it, not the underside


def ease(v, lo, hi):
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _near(rest, z, wide=0.08, x=(0.0, 0.62)):
    away = np.abs(rest[:, 0])
    return (np.abs(rest[:, 2] - z) < wide) & (away >= x[0]) & (away <= x[1])


def _middle(rest):
    return (np.abs(rest[:, 0]) < 1e-3) & (rest[:, 2] > CROTCH[0]) & (rest[:, 2] < CROTCH[1])


def _wrist(rest):
    return (np.abs(rest[:, 0] - WRIST) < 0.03) & (rest[:, 2] > 3.7)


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
    middle = _middle(body_rest)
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
        "neck": _span(body, _near(body_rest, 4.52, 0.05, (0, 0.3)), 0) / wide,
        "hand": (float(body[:, 0].max()) - float(body[_wrist(body_rest), 0].mean())) / wide,
        "foot": _span(body, side & (body_rest[:, 2] < 0.2), 1) / wide,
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
        low, crotch = mark(np.abs(rz - 0.35) < 0.06), float(z[_middle(rest)].min())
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
    width = _along(rz, [(2.1, f["hip"]), (2.5, f["hip"]), (3.2, f["waist"]), (3.62, f["chest"]), (3.95, f["shoulder"]), (4.12, f["shoulder"]), (4.4, f["neck"])])  # fmt: skip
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
    wrist, tip = float(x[_wrist(rest)].mean()), float(x.max())
    hand_size, reach = (tip - wrist) * f["hand"], (tip - joint) * f["arm"]
    fore = (reach - hand_size) / (wrist - joint)  # what is left of the arm for upper arm and forearm
    arm_x = joint * f["shoulder"] + np.where(
        x < wrist, (x - joint) * fore, reach - hand_size + (x - wrist) * f["hand"]
    )
    nx = trunk_x * (1 - leg) + leg_x * leg
    nx = nx * (1 - arm) + arm_x * arm
    ny = y * (depth * (1 - leg) + thick * leg)
    hand = ease(ax, 1.62, WRIST + 0.06)
    fat = 1 + (f["upper_arm"] * (1 - hand) + f["hand"] * hand - 1) * arm
    line = float(z[(np.abs(ax - 1.0) < 0.06) & (rz > 3.7)].mean())
    ny = ny * (1 - arm) + y * fat * arm
    nz = z + (z - line) * (fat - 1) * arm
    sole = 1 - ease(rz, 0.22, 0.5)
    heel = float(y[(rz < 0.2)].max())
    ny += sole * ((y - heel) * f["foot"] + heel - y)
    nx = nx + sole * leg * (x - centre) * (f["foot"] - 1) * 0.8
    nz = nz + sole * (z - ground) * (f["foot"] - 1) * 0.6
    nx[rest[:, 0] == 0] = 0
    return np.stack([nx * s, ny, nz], 1)


def _table(rows, at, wide=0.05):
    rows = np.asarray(rows, float)
    fine = np.arange(rows[0, 0], rows[-1, 0] + 1e-6, 0.01)
    k = np.exp(-(np.linspace(-2, 2, 2 * int(wide * 200) + 1) ** 2) / 2)
    pad, out = len(k) // 2, []
    for c in range(1, rows.shape[1]):
        v = np.interp(fine, rows[:, 0], rows[:, c])
        v = np.concatenate([2 * v[0] - v[pad:0:-1], v, 2 * v[-1] - v[-2 : -pad - 2 : -1]])
        out.append(np.interp(at, fine, np.convolve(v, k / k.sum(), "valid")))
    return out


def _edges(value, station, mask, at):
    """Lowest and highest value of the ring at every station."""
    where = np.unique(np.round(station[mask], 2))
    low, high = [], []
    for w in where:
        ring = value[mask & (np.abs(station - w) < 0.035)]
        low.append(ring.min())
        high.append(ring.max())
    return np.interp(at, where, low), np.interp(at, where, high)


def anatomy(p, rest, faces, form, wide, chin):
    """Give the limbs and trunk the sections of another kind of figure. Same points, another body."""
    q = p.copy()
    s = np.sign(rest[:, 0])
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    ax, rz = np.abs(rest[:, 0]), rest[:, 2]
    nx, ny, nz = x.copy(), y.copy(), z.copy()
    fit = lambda v, lo, hi, a, b: a + (v - lo) / np.maximum(hi - lo, 1e-6) * (b - a)  # noqa: E731

    ground = z.min()
    length = float(np.ptp(y[rz < 0.2]))
    low = float(z[np.abs(rz - 0.36) < 0.08].mean())
    top = float(z[_middle(rest)].min())
    want = ground + form["foot"] * length
    nz = np.where(rz < 0.36, ground + (z - ground) * (want - ground) / (low - ground), z)
    up = (rz >= 0.36) & (rz < 2.3) & (z < top)
    nz = np.where(up, want + (z - low) * (top - want) / (top - low), nz)

    thigh = 1 - ease(rz, 2.05, 2.4)
    leg = ease(rz, 0.34, 0.5) * thigh
    a, b, front, back = (v * wide for v in _table(form["leg"], np.clip(rz, 0.38, 2.25)))
    mask = (rz > 0.33) & (rz < 2.28)
    middle = float(x[rz < 0.2].min() + x[rz < 0.2].max()) / 2 + 0.05 * wide * ease(rz, 0.4, 2.1)
    lx = fit(x, *_edges(x, rz, mask, rz), middle + a, middle + b)
    lx = np.maximum(lx, 0.012 * wide)
    ly = fit(y, *_edges(y, rz, mask, rz), front, back)

    arm = ease(ax, 0.48, 0.70) * ease(rz, 3.5, 3.7)
    trunk = (1 - thigh) * (1 - arm)
    mask = (rz > 2.1) & (rz < 4.75) & (ax < np.where(rz < 3.6, 0.7, 0.5))
    half, front, back = (v * wide for v in _table(form["trunk"], np.clip(rz, 2.13, 4.72)))
    _, edge = _edges(x, rz, mask, rz)
    tx = x / np.maximum(edge, 1e-6) * half
    open_ = ease(rz, 3.6, 3.75) * (1 - ease(rz, 4.2, 4.3))
    ty = fit(y, *_edges(y, rz, mask, rz), front, back)

    mask = (ax > 0.44) & (ax < 1.95) & (rz > 3.68)
    front, back, down, over = (v * wide for v in _table(form["arm"], np.clip(ax, 0.50, 1.92)))
    line = float(z[(np.abs(ax - 1.3) < 0.1) & (rz > 3.7)].mean())
    far = 1 - ease(ax, WRIST - 0.05, WRIST + 0.12)
    hand = ease(ax, WRIST - 0.05, WRIST + 0.12) * (rz > 3.6)
    thin_y, thin_z = form.get("hand", (1, 1))
    y = y + hand * (thin_y - 1) * (y - 0.03 * wide)
    z = z + hand * (thin_z - 1) * (z - line)
    ay = y + far * (fit(y, *_edges(y, ax, mask, ax), front, back) - y)
    az = z + far * (fit(z, *_edges(z, ax, mask, ax), line + down, line + over) - z)

    nx = nx + leg * (lx - x) + trunk * (1 - open_) * (tx - x)
    ny = ny + leg * (ly - p[:, 1]) + trunk * (ty - p[:, 1]) + arm * (ay - p[:, 1])
    nz = nz + arm * (az - p[:, 2])
    if "shoulder" in form:
        drop = ground + form["shoulder"] * (chin - ground) - line
        body = np.where(rz < 2.3, 0, np.clip((nz - top) / (line - top), 0, 1))
        nz = nz + drop * body * (1 - ease(rz, 4.15, 4.72) * (ax < 0.45))
    nx[rest[:, 0] == 0] = 0
    q = np.stack([nx * s, ny, nz], 1)

    corner = q[faces]
    flat = np.cross(corner[:, 2] - corner[:, 0], corner[:, 3] - corner[:, 1])
    out = np.zeros_like(q)
    for c in range(4):
        np.add.at(out, faces[:, c], flat)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    near = np.stack([ax, rest[:, 1], rz], 1)
    lift = np.zeros(len(q))
    for one, two, size, much in form["under"]:
        one, two = np.array(one), np.array(two)
        t = np.clip(((near - one) @ (two - one)) / ((two - one) @ (two - one)), 0, 1)
        lift += much * np.exp(-(((near - one - t[:, None] * (two - one)) ** 2).sum(1)) / size**2)
    q += out * lift[:, None] * wide
    q[rest[:, 0] == 0, 0] = 0
    return q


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
