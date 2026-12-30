# SPDX-License-Identifier: GPL-3.0-only
"""Where a flat piece is laid round the figure before it is sewn. Lengths are kept: it starts unstretched.

    panel   upright before or behind the body         {"side": "front", "x": 0, "y": -0.22, "z": 1.2}
    flat    level, going away from the body           {"side": "front", "x": 0, "y": -0.13, "z": 1.05}
    tube    rolled round an axis                      {"axis": "arm L", "side", "at", "wrap": 350, "shift"}
            with "cap": true for a set-in sleeve
    cone    a sector round an axis; "wrap" 180 with a sweep of 180 lies level
    follow  waving along edges already laid           {"edges": ["Skirt.hem"], "waves": 30, "flare": 0}; flare
            turns it towards the right side by degrees
    loop    a flat closed loop, as a bow              {"side", "y", "z", "thick"}
    pleats  a skirt with its knife pleats folded      {"side", "count", "period", "waist", "hip", "deep"}
            already, round the hull of body and blouse; draft.py writes it

Each returns the points and, for every point, the way the right side of the cloth faces. No bpy here.
"""

from __future__ import annotations

import math

import numpy as np

from . import bow as bows

SIDE = {"front": -1.0, "back": 1.0}


def frame(guides, axis, side):
    """Start, direction, the middle of the piece, and the way +x of the piece turns."""
    if axis not in guides:
        raise ValueError(f"没有 {axis} 这条轴；可用 {sorted(guides)}")
    start, along = (np.asarray(v, float) for v in guides[axis][:2])
    along = along / np.linalg.norm(along)
    if axis.startswith("arm"):
        over = np.cross(along, (0.0, 1.0, 0.0))
        over *= np.sign(over[2]) / np.linalg.norm(over)
        # a piece is drawn as seen from outside, so +x turns back on the left arm and forward on the right
        return start, along, over, np.cross(over, along)
    return start, along, np.array((0.0, SIDE[side], 0.0)), np.array((1.0, 0.0, 0.0))


def _width(uv, ring):
    """The width of the outline at the height of each point."""
    heights = np.linspace(ring[:, 1].min(), ring[:, 1].max(), 60)
    a, b = ring, np.roll(ring, -1, axis=0)
    wide = []
    for h in np.clip(heights, ring[:, 1].min() + 1e-6, ring[:, 1].max() - 1e-6):
        cut = (a[:, 1] - h) * (b[:, 1] - h) < 0
        t = (h - a[cut, 1]) / (b[cut, 1] - a[cut, 1])
        x = a[cut, 0] + t * (b[cut, 0] - a[cut, 0])
        wide.append(np.ptp(x) if len(x) else 0.0)
    return np.interp(uv[:, 1], heights, wide)


def panel(uv, ring, guides, side="front", x=0.0, y=-0.22, z=1.2):
    return np.c_[uv[:, 0] + x, np.full(len(uv), y), uv[:, 1] + z], np.tile((0, SIDE[side], 0.0), (len(uv), 1))


def flat(uv, ring, guides, side="front", x=0.0, y=-0.13, z=1.0):
    return np.c_[uv[:, 0] + x, y - SIDE[side] * uv[:, 1], np.full(len(uv), z)], np.tile(
        (0, 0, 1.0), (len(uv), 1)
    )


def _middle(guide, start, along, d):
    """The middle of the limb at the distances `d` along it, and which way it runs there: an elbow or a
    knee is
    not on the straight axis, and what goes round it turns with it."""
    if len(guide) < 3:
        return start + d[:, None] * along, np.tile(along, (len(d), 1))
    bent = np.asarray(guide[2], float)
    t = np.linspace(min(d.min(), 0) - 0.05, max(d.max(), 0) + 0.05, 200)
    line = start + t[:, None] * along
    line += np.c_[[np.interp(t, bent[:, 0], bent[:, i]) for i in (1, 2, 3)]].T
    line = _even(line, 6)
    way = _soft(np.gradient(line, axis=0), 8)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    far -= np.interp(0.0, t, far)

    def at(values):
        return np.c_[[np.interp(d, far, values[:, i]) for i in range(3)]].T

    ways = at(way)
    return at(line), ways / np.linalg.norm(ways, axis=1)[:, None]


def tube(
    uv,
    ring,
    guides,
    axis="body",
    side="front",
    at=1.0,
    wrap=350.0,
    shift=0.0,
    turned=0.0,
    cap=False,
    room=None,
):
    start, along, o, f = frame(guides, axis, side)
    turn = math.radians(wrap)
    wide = _width(uv, ring)
    if cap:  # above its widest row a sleeve is no ring any more, it lies on the shoulder
        rows = np.linspace(ring[:, 1].min(), ring[:, 1].max(), 200)
        most = np.maximum.accumulate(_width(np.c_[0 * rows, rows], ring))
        wide = np.interp(uv[:, 1], rows, most)
    r = wide / turn
    up = -1.0 if axis.startswith("arm") else 1.0  # an arm is measured from the shoulder outwards
    d = at + up * uv[:, 1]
    if room is not None:  # where the limb is thicker the piece stays open wider instead of being stretched
        r = np.maximum(r, np.interp(d, room[:, 0], room[:, 1]))
    k = uv[:, 0] / r + math.radians(turned)
    middle, way = _middle(guides[axis], start, along, d)
    o1 = o - (way @ o)[:, None] * way
    o1 /= np.linalg.norm(o1, axis=1)[:, None]
    f1 = f - (way @ f)[:, None] * way - (o1 @ f)[:, None] * o1
    f1 /= np.linalg.norm(f1, axis=1)[:, None]
    out = np.cos(k)[:, None] * o1 + np.sin(k)[:, None] * f1
    return middle + r[:, None] * out + shift * o, out


def rings(guides, axis, levels, count=24):
    """Points on the middle line of a limb at these distances, and `count` ways out round it at each."""
    start, along, o, _ = frame(guides, axis, "front")
    middle, way = _middle(guides[axis], start, along, levels)
    one = o - (way @ o)[:, None] * way
    one /= np.linalg.norm(one, axis=1)[:, None]
    two = np.cross(way, one)
    k = np.linspace(0, 2 * math.pi, count, endpoint=False)
    return middle, np.cos(k)[None, :, None] * one[:, None] + np.sin(k)[None, :, None] * two[:, None]


def cone(uv, ring, guides, axis="body", side="front", at=1.0, wrap=180.0, shift=0.0):
    start, along, o, f = frame(guides, axis, side)
    r, angle = np.hypot(*uv.T), np.arctan2(uv[:, 0], -uv[:, 1])
    corner = np.arctan2(ring[:, 0], -ring[:, 1])
    lean = np.abs(corner).max() / math.radians(wrap / 2)
    if lean > 1 + 1e-6:
        raise ValueError(f"cone 的 wrap 至少要有板片自己的角度 {np.degrees(np.ptp(corner)):.0f} 度")
    lean = min(lean, 1.0)
    out = np.cos(angle / lean)[:, None] * o + np.sin(angle / lean)[:, None] * f
    fall = math.sqrt(1 - lean * lean)
    down = 1.0 if axis.startswith("arm") else -1.0
    d = at + down * (r - np.hypot(*ring.T).min()) * fall
    return _middle(guides[axis], start, along, d)[0] + (r * lean)[
        :, None
    ] * out + shift * o, fall * out - down * lean * along


def leaned(points, out, line):
    """A level ring turned to lie as `line` does: a neckline is lower in front."""
    lean = math.atan(np.polyfit(line[:, 1], line[:, 2], 1)[0])
    turn = np.array(((1, 0, 0), (0, math.cos(lean), -math.sin(lean)), (0, math.sin(lean), math.cos(lean))))
    about = np.array((0.0, (line[:, 1].min() + line[:, 1].max()) / 2, line[:, 2].mean()))
    return (points - about) @ turn.T + about, out @ turn.T


def follow(uv, ring, guides, path=None, away=None, right=None, waves=10, gap=0.006, flare=0.0):
    """The strip's edge nearest v = 0 lies on `path`; it goes on `away` and waves to use up its length."""
    path, away = np.asarray(path, float), np.asarray(away, float)
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.r_[0, np.cumsum(step)] / step.sum()
    t = np.linspace(0, 1, max(400, waves * 24))
    base = np.c_[[np.interp(t, s, path[:, i]) for i in range(3)]].T
    out = np.c_[[np.interp(t, s, away[:, i]) for i in range(3)]].T
    soft = len(t) // max(waves, 1)  # the edge of a mesh has corners; a wave must not jump at them
    out = _soft(out, soft)
    base = _even(base, soft // 3)  # nor at the kinks of a band that is still pulled over the body
    face = _soft(np.cross(_soft(np.gradient(base, axis=0), soft), out), soft)
    if right is not None:  # `right`: which way the right side of the cloth faces at each point of the path
        face = face * np.sign(
            (np.c_[[np.interp(t, s, np.asarray(right)[:, i]) for i in range(3)]].T * face).sum() or 1
        )
    turn = math.radians(flare)
    out, face = math.cos(turn) * out + math.sin(turn) * face, math.cos(turn) * face - math.sin(turn) * out
    depth = np.abs(uv[:, 1])
    wide = _width(uv, ring)
    levels = np.linspace(0, np.abs(ring[:, 1]).max(), 9)
    rows = []
    for d in levels:
        near = np.abs(depth - d) <= np.abs(depth - d).min() + 1e-9
        want = float(np.median(wide[near]))
        middle = base + (gap + d) * out

        def row(size, middle=middle):
            return middle + (size * np.sin(2 * math.pi * waves * t))[:, None] * face

        low, high = 0.0, want / max(waves, 1)
        for _ in range(40):
            size = (low + high) / 2
            low, high = (size, high) if _long(row(size)) < want else (low, size)
        c = row((low + high) / 2)
        if (
            not rows
        ):  # the sewn row says where along the path a thread stands; the others follow, or it shears
            a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        share = np.clip(uv[:, 0] / wide + 0.5, 0, 1)
        rows.append(np.c_[[np.interp(share, a / a[-1], c[:, i]) for i in range(3)]].T)
    rows = np.array(rows)
    k = np.clip(np.searchsorted(levels, depth) - 1, 0, len(levels) - 2)
    w = ((depth - levels[k]) / (levels[k + 1] - levels[k]))[:, None]
    i = np.arange(len(uv))
    share = np.clip(uv[:, 0] / wide + 0.5, 0, 1)
    return rows[k, i] * (1 - w) + rows[k + 1, i] * w, np.c_[
        [np.interp(share, t, face[:, j]) for j in range(3)]
    ].T


def loop(uv, ring, guides, side="back", y=0.15, z=1.0, thick=0.02):
    """Rolled flat like a ribbon bow: the middle of the strip outside, both ends behind it."""
    total = np.ptp(ring[:, 0])
    r = thick / 2
    half = (total / 2 - math.pi * r + 0.004) / 2  # the ends stay apart by twice 4 mm
    s = uv[:, 0]
    sign, a = np.where(s < 0, -1.0, 1.0), np.abs(s)
    turn = np.clip((a - half) / r, 0, math.pi)
    x = np.minimum(a, half) + r * np.sin(turn) - np.maximum(a - half - math.pi * r, 0)
    outer = r * np.cos(turn)
    points = np.c_[sign * x, y + SIDE[side] * outer, uv[:, 1] + z]
    return points, np.c_[sign * np.sin(turn), SIDE[side] * np.cos(turn), 0 * s]


def _soft(vectors, reach):
    """Unit vectors, each the mean of its neighbours."""
    v = vectors / np.maximum(np.linalg.norm(vectors, axis=1), 1e-12)[:, None]
    wide = np.pad(v, ((reach, reach), (0, 0)), mode="edge")
    total = np.vstack([np.zeros(3), np.cumsum(wide, axis=0)])
    v = total[2 * reach + 1 :] - total[: -2 * reach - 1]
    return v / np.linalg.norm(v, axis=1)[:, None]


def _even(points, reach):
    """A line without its small kinks; both ends stay."""
    before, after = 2 * points[0] - points[reach:0:-1], 2 * points[-1] - points[-2 : -reach - 2 : -1]
    total = np.vstack([np.zeros(3), np.cumsum(np.vstack([before, points, after]), axis=0)])
    return (total[2 * reach + 1 :] - total[: -2 * reach - 1]) / (2 * reach + 1)


def _long(curve):
    return np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()


def bow(uv, ring, guides, side="back", x=0.0, y=0.15, z=1.0, thick=0.03, tight=0.35, folds=4):
    """A closed loop, folded small in the middle: see bow.py."""
    return bows.folded(uv, np.ptp(ring[:, 0]), side, x, y, z, thick, tight, folds)


def band(uv, ring, guides, side="back", x=0.0, y=0.15, z=1.0, deep=0.02):
    """The band round the middle of a bow."""
    return bows.band(uv, np.ptp(ring[:, 0]), side, x, y, z, deep)


def _hulls(body, z, need):
    """Closed curves round the body at the heights z, each `need` long where the body leaves room, by the
    share of the way round from the middle of the front over the wearer's left; and the ways out."""
    t = np.linspace(-math.pi / 2, 1.5 * math.pi, 361)
    out = np.c_[np.cos(t), np.sin(t)]
    share = np.linspace(0, 1, 361)
    line, way, wide = [], [], [np.full(len(t), 0.02)]
    for h in z:
        near = body[np.abs(body[:, 2] - h) < 0.02]
        wide.append(np.maximum(wide[-1], (near[:, :2] @ out.T).max(0)) if len(near) else wide[-1])
    # it only widens downwards, and evenly, or the cloth would shear; and it turns no sharp corner
    soft = np.array(wide[1:])
    for how in (np.max, np.mean):
        soft = how([np.roll(soft[:, :-1], k, axis=1) for k in range(-10, 11)], axis=0)
        soft = np.pad(np.c_[soft, soft[:, 0]], ((4, 4), (0, 0)), mode="edge")
        soft = how([soft[k : k + len(z)] for k in range(9)], axis=0)
    for reach, long in zip(soft, need, strict=True):
        room = max((long - reach.sum() * (t[1] - t[0])) / (2 * math.pi), 0.007)
        r = reach + room
        turn = np.gradient(np.r_[r[-2], r, r[1]], t[1] - t[0])[1:-1]  # a closed curve
        curve = r[:, None] * out + turn[:, None] * np.c_[-out[:, 1], out[:, 0]]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
        line.append(np.c_[[np.interp(share, d / d[-1], c) for c in curve.T]].T)
        way.append(np.c_[[np.interp(share, d / d[-1], c) for c in out.T]].T)
    return np.array(line), np.array(way)


def pleats(uv, ring, guides, side="front", count=10, period=0.126, waist=0.03, hip=0.05, deep=0.2, at=1.05,
           thick=0.012, body=None):  # fmt: skip
    """Folded as the iron leaves it. In every pleat the cloth runs forward past the next one's fold and back
    under itself. It rises evenly on the way forward, like roof tiles, so the layers never meet, however
    many lie over each other at the waist."""
    u, y = uv[:, 0] - ring[:, 0].min(), ring[:, 1].max() - uv[:, 1]
    if side == "back":  # the pleats go on in one direction all the way round
        u = np.ptp(ring[:, 0]) - u
    s = waist + (hip - waist) * np.clip(y / deep, 0, 1)
    k = np.clip(np.round(u / period), 0, count)
    f = u - k * period
    front = f <= s / 2
    along = k * s + np.where(front, f, s - f)
    up = np.where(front, (2 * f + period) / (s + period), 1 - (2 * f - s) / np.maximum(period - s, 1e-6))
    along += (0.5 - along / (count * s)) * 0.003  # the side seams start a little open
    share = along / (2 * count * s) + (-0.25 if side == "front" else 0.25)

    rows = np.linspace(0, max(y.max(), deep), 60)
    lean = min((hip - waist) * count / math.pi / deep, 0.9)  # it slants out from waist to hip
    fall = np.minimum(rows, deep) * math.sqrt(1 - lean * lean) + np.maximum(rows - deep, 0)
    need = 2 * count * (waist + (hip - waist) * np.clip(rows / deep, 0, 1)) - math.pi * thick
    line, way = _hulls(np.asarray(body, float), at - fall, need)
    r = y / rows[-1] * (len(rows) - 1)
    c = (share % 1.0) * 360
    i, j = np.minimum(r.astype(int), len(rows) - 2), np.minimum(c.astype(int), 359)
    a, b = (r - i)[:, None], (c - j)[:, None]

    def read(q):
        low, high = ((1 - b) * q[n, j] + b * q[n, j + 1] for n in (i, i + 1))
        return (1 - a) * low + a * high

    out = read(way)
    flat = read(line) + (thick * up)[:, None] * out
    return np.c_[flat, at - np.interp(y, rows, fall)], np.c_[out, np.zeros(len(out))]


WAYS = {
    "pleats": pleats,
    "panel": panel,
    "flat": flat,
    "tube": tube,
    "cone": cone,
    "follow": follow,
    "loop": loop,
    "bow": bow,
    "band": band,
}


def lay(place, uv, ring, guides, **more):
    place = dict(place)
    kind = place.pop("kind", "panel")
    if kind not in WAYS:
        raise ValueError(f"没有 {kind} 这种摆法，可用 {sorted(WAYS)}")
    place.pop("edges", None)
    try:
        return WAYS[kind](np.asarray(uv, float), np.asarray(ring, float), guides, **place, **more)
    except TypeError as error:
        raise ValueError(f"摆法 {kind} 的参数不对：{error}") from None
