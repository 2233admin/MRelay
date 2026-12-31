# SPDX-License-Identifier: GPL-3.0-only
"""Depth, normals and lines of one picture put together. Each knows something else: depth knows what lies
before what but is blurred, normals know how everything swells but not where it stands, lines know the places.
Out come a surface with both, the lines that are structure apart from those that only decorate a surface, and
the structure as curves in space. numpy only.

Normals: right, up, towards the viewer. Depth: grows towards the viewer, in pixels."""

from __future__ import annotations

import numpy as np

from .strokes import _at, blur, even, long

STEEP = 3.0  # rise per pixel that is still believed


def half(a):
    """Half the size, every pixel the mean of four."""
    a = a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2]
    return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4


def unit(n):
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def _slopes(z):
    return np.diff(z, axis=1, append=z[:, -1:]), np.diff(z, axis=0, append=z[-1:])


def _inner(a, there, wide):
    """Blurred without what lies outside running in."""
    return blur(a * there, wide) / np.maximum(blur(there.astype(float), wide), 1e-3)


def scale(near, n, there):
    """(pixels to one unit of the depth picture, how well both agree): from the slopes of the normals."""
    q = (blur((~there).astype(float), 6) < 0.02) & (n[..., 2] > 0.35)
    if q.sum() < 200:
        q = there
    z = np.maximum(n[..., 2], 0.3)
    a = np.r_[_inner(-n[..., 0] / z, there, 8)[q], _inner(n[..., 1] / z, there, 8)[q]]
    dx, dy = _slopes(_inner(near, there, 8))
    b = np.r_[dx[q], dy[q]]
    ok = np.abs(b) <= np.percentile(np.abs(b), 90)
    a, b = a[ok], b[ok]
    if (b * b).sum() < 1e-12 or a.std() < 1e-9:
        return 0.0, 0.0
    return float(np.sqrt((a * a).sum() / (b * b).sum())), float(np.corrcoef(a, b)[0, 1])


def fuse(depth, n, there, hold=2e-5, rounds=80):
    """One surface: where it is smooth it follows the normals, at steps and as a whole the depth."""
    z = np.maximum(n[..., 2], 0.18)
    gx, gy = np.clip(-n[..., 0] / z, -STEEP, STEEP), np.clip(n[..., 1] / z, -STEEP, STEEP)
    gx, gy = (gx + np.roll(gx, -1, 1)) / 2, (gy + np.roll(gy, -1, 0)) / 2
    dx, dy = _slopes(depth)
    ex, ey = blur(np.abs(dx - gx), 2.0), blur(np.abs(dy - gy), 2.0)
    jump = np.hypot(np.where(np.abs(dx) > np.abs(gx), ex, 0), np.where(np.abs(dy) > np.abs(gy), ey, 0))
    step = np.clip(jump - 0.5, 0, 1)
    mx, my = there & np.roll(there, -1, 1), there & np.roll(there, -1, 0)
    mx[:, -1] = my[-1] = False
    tx, ty = np.where(mx, gx * (1 - step) + dx * step, 0), np.where(my, gy * (1 - step) + dy * step, 0)
    wx, wy = (1 - 0.7 * step) * mx, (1 - 0.7 * step) * my

    def gather(a, b):
        r = -a - b
        r[:, 1:] += a[:, :-1]
        r[1:] += b[:-1]
        return r

    def system(v):
        a, b = _slopes(v)
        return gather(wx * a, wy * b) + hold * there * v + 1e-7 * v

    tall, wide = depth.shape
    ky = np.minimum(np.arange(2 * tall), 2 * tall - np.arange(2 * tall))
    waves = 4 - 2 * np.cos(np.pi * ky / tall)[:, None] - 2 * np.cos(np.pi * np.arange(wide + 1) / wide) + hold

    def easy(r):  # the same without holes or weights is solved at once and leads the way
        q = np.block([[r, r[:, ::-1]], [r[::-1], r[::-1, ::-1]]])
        return np.fft.irfft2(np.fft.rfft2(q) / waves, q.shape)[:tall, :wide]

    base = np.where(there, depth - depth[there].mean(), 0)
    right = gather(wx * tx, wy * ty) + hold * there * base
    v = base.copy()
    r = right - system(v)
    y = easy(r)
    p, ry, first = y, (r * y).sum(), np.sqrt((r * r).sum())
    for _ in range(rounds):
        if np.sqrt((r * r).sum()) <= 2e-3 * first:
            break
        ap = system(p)
        a = ry / (p * ap).sum()
        v = v + a * p
        r = r - a * ap
        y = easy(r)
        new = (r * y).sum()
        p, ry = y + new / ry * p, new
    return np.where(there, v, 0)


def smooth(n, there, wall, rounds=160):
    """Normals evened out inside every piece; nothing gets past a wall. What is left is the big form."""
    open_ = (there & ~wall).astype(np.float32)
    v = n.astype(np.float32) * open_[..., None]
    ways = ((0, 1), (0, -1), (1, 1), (1, -1))
    count = open_ + sum(np.roll(open_, s, ax) for ax, s in ways)
    share = np.where(open_ > 0, 1 / np.maximum(count, 1), 0)[..., None]
    for _ in range(rounds):
        v = (v + sum(np.roll(v, s, ax) for ax, s in ways)) * share
    for _ in range(12):  # the walls take what lies beside them
        have = (np.abs(v).sum(2) > 0).astype(np.float32)
        a = sum(np.roll(v, s, ax) for ax, s in ways)
        c = sum(np.roll(have, s, ax) for ax, s in ways)
        v = np.where((there & (have == 0) & (c > 0))[..., None], a / np.maximum(c, 1)[..., None], v)
    return unit(v.astype(float))


def _across(line):
    t = unit(np.gradient(line, axis=0))
    return np.stack([-t[:, 1], t[:, 0]], 1)


def told(lines, z, n, there, rim):
    """What the surface does at every line: how far it folds (degrees), how high it jumps, whether it is the
    border of the whole. `lines`: (strength, points)."""
    soft = np.dstack([blur(n[..., i], 2.5) for i in range(3)])
    z = blur(np.where(there, z, z[there].min()), 1.0)
    out = []
    for ink, q in lines:
        u = _across(q)
        lean = []
        for d in (8, -8):
            v = unit(np.stack([_at(soft[..., i], *(q + d * u).T) for i in range(3)], 1))
            lean.append(np.degrees(np.arcsin(np.clip(v[:, 0] * u[:, 0] - v[:, 1] * u[:, 1], -1, 1))))
        h = {d: _at(z, *(q + d * u).T) for d in (-11, -4, 4, 11)}
        jump = np.abs(h[4] - h[-4] - (h[11] - h[4] + h[-4] - h[-11]) * 8 / 14)
        out.append(
            {
                "line": q,
                "ink": float(ink),
                "long": float(long(q)),
                "fold": abs(float(np.median(lean[0] - lean[1]))),
                "step": float(np.median(jump)),
                "rim": float(np.mean(_at(rim.astype(float), *q.T))),
            }
        )
    return out


def sort(lines, shape, fold=16.0, step=6.0, reach=45.0):
    """(structure, strands). A line is structure when the surface folds or jumps there, when it is the border,
    or when it is stronger than those round it: a fringe is flatter than long hair and has structure too.
    Of two lines on the same place one stays."""
    raw = np.array([max(a["fold"] / fold, min(a["step"] / step, 3)) for a in lines])
    ink, far = (np.array([a[k] for a in lines]) for k in ("ink", "long"))
    inner = np.array([a["rim"] < 0.5 for a in lines])
    spots = [a["line"][:: max(len(a["line"]) // 6, 1)] for a in lines]
    everything = np.concatenate(spots)
    ends = np.cumsum([0, *map(len, spots)])[:-1]
    for i, one in enumerate(lines):
        d = np.hypot(*(everything[:, None] - spots[i]).transpose(2, 0, 1)).min(1)
        w = np.minimum(far, 80) * ((np.minimum.reduceat(d, ends) < reach) & inner)
        here = 0.0
        if w.sum() > 0:
            usual = [
                max((v * w).sum() / w.sum(), low)
                for v, low in ((raw, 0.15), (ink, 0.1), (np.minimum(far, 160), 20))
            ]
            here = (raw[i] / usual[0] * ink[i] / usual[1] * min(far[i], 160) / usual[2]) ** (1 / 3)
        one["score"] = float(max(raw[i], one["rim"] * 1.5, here))
    taken = np.zeros((shape[0] + 8, shape[1] + 8), bool)
    y, x = np.mgrid[-3:4, -3:4]
    disc = np.stack([x, y], -1)[x * x + y * y <= 9]
    structure, strands = [], []
    for one in sorted(lines, key=lambda a: -a["score"] * min(a["long"], 80) ** 0.5):
        q = np.round(even(one["line"], 1.0) if len(one["line"]) > 3 else one["line"]).astype(int)
        q = np.clip(q, 0, [shape[1] - 1, shape[0] - 1]) + 4
        if taken[q[:, 1], q[:, 0]].mean() > 0.65:
            continue
        p = (q[:, None] + disc).reshape(-1, 2)
        taken[p[:, 1], p[:, 0]] = True
        (structure if one["score"] >= 1 and one["long"] > 18 else strands).append(one)
    return structure, strands


# ---------------------------------------------------------------- curves
def _knots(n):
    return np.r_[[0.0] * 3, np.linspace(0, 1, n - 2), [1.0] * 3]


def _basis(u, n):
    """Cubic B-splines with n controls, first and last on the ends."""
    k = _knots(n)
    u = np.minimum(u, 1 - 1e-9)[:, None]
    b = ((u >= k[:-1]) & (u < k[1:])).astype(float)
    for d in range(1, 4):
        left, right = k[d:-1] - k[: -d - 1], k[d + 1 :] - k[1:-d]
        up = (u - k[: -d - 1]) / np.where(left > 0, left, 1) * (left > 0)
        down = (k[d + 1 :] - u) / np.where(right > 0, right, 1) * (right > 0)
        b = up * b[:, :-1] + down * b[:, 1:]
    return b


def curve(controls, count=60):
    """Points along such a curve."""
    controls = np.asarray(controls, float)
    return _basis(np.linspace(0, 1, count), len(controls)) @ controls


def fit(p, off=1.2, most=14):
    """(controls, middle miss, largest miss) of the shortest cubic curve that stays within `off` of the
    points across the picture."""
    p = np.asarray(p, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
    out = None
    for n in range(4, most + 1):
        if out is not None and len(p) <= n + 1:
            break
        b = _basis(d / max(d[-1], 1e-9), n)
        c = np.linalg.lstsq(b, p, rcond=None)[0]
        miss = np.hypot(*(b @ c - p)[:, :2].T)
        out = c, float(np.median(miss)), float(miss.max())
        if out[2] <= off:
            break
    return out


def bands(lines, z, there, reach=70):
    """How wide the surface beside every line is until the next line or the border, near its beginning and
    near its end, and how much it rises in between, in widths: a lock of hair as numbers."""
    tall, wide = there.shape
    own = np.zeros((tall, wide), int)
    for i, q in enumerate(lines):
        p = np.clip(np.round(even(q, 0.7)), 0, [wide - 1, tall - 1]).astype(int)
        own[p[:, 1], p[:, 0]] = i + 1
        own[p[:, 1], np.minimum(p[:, 0] + 1, wide - 1)] = i + 1
    g = np.arange(3, reach)
    out = []
    for i, q in enumerate(lines):
        u, found = _across(q), {1: [], -1: []}
        for a in np.linspace(0.1, 0.9, 9):
            r = int(a * (len(q) - 1))
            for side in (1, -1):
                ray = np.round(q[r] + side * g[:, None] * u[r]).astype(int)
                inside = ((ray >= 0) & (ray < [wide, tall])).all(1)
                x, y = np.clip(ray, 0, [wide - 1, tall - 1]).T
                stop = np.flatnonzero(~inside | ~there[y, x] | ((own[y, x] > 0) & (own[y, x] != i + 1)))
                if len(stop) and stop[0] > 2:
                    h = z[y[: stop[0]], x[: stop[0]]]
                    rise = float((h - np.linspace(h[0], h[-1], len(h))).max() / g[stop[0]])
                    found[side].append((a, float(g[stop[0]]), rise))
        sides = [v for v in found.values() if len(v) >= 4]
        if not sides:
            out.append(None)
            continue
        # the closer neighbour is the other edge of the lock
        a, w, rise = np.array(min(sides, key=lambda v: np.median([one[1] for one in v]))).T
        out.append(
            {
                "wide": float(np.median(w)),
                "first": float(np.median(w[a < 0.5])) if (a < 0.5).any() else None,
                "last": float(np.median(w[a > 0.5])) if (a > 0.5).any() else None,
                "rise": float(np.median(rise)),
            }
        )
    return out


def clay(z, there):
    """The surface as grey clay, lit from the upper left; 0 to 1, white outside."""
    gx, gy = np.gradient(z, axis=1), np.gradient(z, axis=0)
    n = unit(np.dstack([-gx, -gy, np.ones_like(z)]))
    return np.where(there, 0.18 + 0.7 * np.clip(n @ [-0.45, -0.6, 0.66], 0, 1), 1.0)
