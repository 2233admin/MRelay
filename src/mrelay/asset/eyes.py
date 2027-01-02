# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Eyes as games build them: a few thin sheets one behind the other, and the drawing on them. No eyeball, no carved
pupil. One layer of the drawing makes one sheet:

    eyewhite   a bent sheet behind the lids        iris       a shallow dish, whole, the pupil is painted on it
    highlight  small cards before the iris         lashup     one smooth band and a few single spikes
    shade      a strip under the lashes, no layer  lashlow    a thin line and its spikes

Layers are pictures of one size, in place, (rows, columns, rgba) from 0 to 1, with the eye in the right half. The
head is points and quads with the eyes' openings as closed rings; the eye is made at x > 0. Every size is measured
on the layers and the head. Sheets are (points, quads, where each point lies in the picture)."""

from __future__ import annotations

import numpy as np

from . import wires

NEEDED = ("eyewhite", "iris", "lashup")
LAYERS = (*NEEDED, "lashlow", "highlight")
# of 37 finished irises: 5% deep, 8 and 15 degrees off the front, hardly more than 10 and 17
DISH, LEAN, TURN = 0.055, (4, 12), (0, 17)
SHOWN = 0.5  # opaque
MADE = "mrelay_eye"  # on every sheet: which one it is


# ---- small tools, without scipy


def _smooth(y, width):
    t = np.arange(-int(3 * width) - 1, int(3 * width) + 2)
    k = np.exp(-((t / max(width, 1e-6)) ** 2) / 2)
    return np.convolve(np.pad(np.asarray(y, float), len(t) // 2, "edge"), k / k.sum(), "valid")


def _opened(mask, r):
    """What a disc of radius r can cover without leaving the mask."""
    r = max(1, round(r))
    steps = [(a, b) for a in range(-r, r + 1) for b in range(-r, r + 1) if a * a + b * b <= r * r]
    if not mask.any():
        return mask.copy()
    (a0, b0), (a1, b1) = np.argwhere(mask).min(0), np.argwhere(mask).max(0) + 1
    m = np.pad(mask[a0:a1, b0:b1], r + 1)
    less = np.logical_and.reduce([np.roll(m, s, (0, 1)) for s in steps])
    more = np.logical_or.reduce([np.roll(less, s, (0, 1)) for s in steps])
    out = np.zeros_like(mask)
    out[a0:a1, b0:b1] = more[r + 1 : -r - 1, r + 1 : -r - 1]
    return out


def _pieces(mask):
    """The connected parts of a mask as (row, column) arrays, the largest first."""
    left, out = {tuple(p) for p in np.argwhere(mask).tolist()}, []
    while left:
        todo = [left.pop()]
        piece = list(todo)
        while todo:
            a, b = todo.pop()
            for q in ((a + i, b + j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
                if q in left:
                    left.remove(q)
                    todo.append(q)
                    piece.append(q)
        out.append(np.array(piece))
    return sorted(out, key=len, reverse=True)


def _span(mask):
    """(columns, first row, last row) of a mask, column by column."""
    c = np.flatnonzero(mask.any(0))
    return c, mask[:, c].argmax(0).astype(float), (len(mask) - 1 - mask[::-1][:, c].argmax(0)).astype(float)


def _plate(at, value, even=1e-3):
    """A thin plate through values at places (n, 2), a little loose."""
    at = np.asarray(at, float)
    n = len(at)

    def bend(a, b):
        r2 = ((a[:, None] - b[None]) ** 2).sum(2)
        return 0.5 * r2 * np.log(np.maximum(r2, 1e-18))

    flat = np.c_[np.ones(n), at]
    m = np.block([[bend(at, at) + even * np.eye(n), flat], [flat.T, np.zeros((3, 3))]])
    w = np.linalg.lstsq(m, np.r_[value, np.zeros(3)], rcond=None)[0]
    return lambda p: (
        bend(np.atleast_2d(p), at) @ w[:n] + np.c_[np.ones(len(np.atleast_2d(p))), np.atleast_2d(p)] @ w[n:]
    )


def _strip(a, b, rows=1):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    p = np.concatenate([a + (b - a) * i / rows for i in range(rows + 1)])
    return p, [
        [r * n + i, r * n + i + 1, (r + 1) * n + i + 1, (r + 1) * n + i]
        for r in range(rows)
        for i in range(n - 1)
    ]


def _disc(n):
    g = np.linspace(-1, 1, n + 1)
    a, b = np.meshgrid(g, g)
    p = np.c_[(a * np.sqrt(1 - b**2 / 2)).ravel(), (b * np.sqrt(1 - a**2 / 2)).ravel()]
    m = n + 1
    return p, [
        [i * m + j, i * m + j + 1, i * m + m + j + 1, i * m + m + j] for i in range(n) for j in range(n)
    ]


def _joined(parts):
    points, quads, k = [], [], 0
    for p, q in parts:
        points.append(p)
        quads += [[i + k for i in f] for f in q]
        k += len(p)
    return np.concatenate(points), quads


# ---- the head


class _Lids:
    """The opening of the eye at x > 0, the skin carried on over it, and where a place in the picture lies there."""

    def __init__(self, points, quads, marks, white):
        self.far = marks["eye"][2] - marks["chin"]
        found = wires.openings(points, quads, marks)["eye_L"]
        if not found:
            raise ValueError("no closed ring of edges goes round the eye: cut the opening of the lids first")
        self.ring = np.array(found[0][1], int)
        self.read(points, quads)
        # the white of the eye is as wide as the opening and stands on its lower edge
        c, _, low = _span(white)
        self.scale = np.ptp(self.rim[:, 0]) / (c[-1] - c[0])
        self.zero = np.array(
            [self.rim[:, 0].min() - c[0] * self.scale, self.rim[:, 2].min() + low.max() * self.scale]
        )

    def read(self, points, quads):
        self.rim = points[self.ring]
        beside = [[] for _ in points]
        for q in quads:
            for a, b in zip(q, [*q[1:], q[0]], strict=True):
                beside[a].append(b)
                beside[b].append(a)
        out = np.zeros(len(points), bool)
        out[self.ring] = True
        todo = [int(np.argmax(points[:, 2]))]
        out[todo] = True
        while todo:
            for i in beside[todo.pop()]:
                if not out[i]:
                    out[i] = True
                    todo.append(i)
        self.outside = out  # of the opening: skin, not socket
        low, high = self.rim.min(0), self.rim.max(0)
        mid, half = (low + high) / 2, max((high[0] - low[0]) / 2, 1e-9)
        off = np.hypot((points[:, 0] - mid[0]) / (2.3 * half), (points[:, 2] - mid[2]) / (1.9 * half))
        near = out & (off < 1) & (points[:, 1] < high[1] + 0.25 * self.far)
        fit = _plate(points[near][:, [0, 2]] / self.far, points[near, 1] / self.far)
        self.skin = lambda p: fit(np.atleast_2d(p) / self.far) * self.far
        self.middle, self.half = mid, half

    def place(self, rows, columns):
        return np.c_[
            self.zero[0] + np.asarray(columns, float) * self.scale,
            self.zero[1] - np.asarray(rows, float) * self.scale,
        ]

    def pixel(self, p):
        """(column, row) of points of the head."""
        return np.c_[(p[:, 0] - self.zero[0]) / self.scale, (self.zero[1] - p[:, 2]) / self.scale]

    def edge(self, way):
        r = self.rim
        a, b = r[r[:, 0].argmin()], r[r[:, 0].argmax()]
        k = (r[:, 2] - np.interp(r[:, 0], [a[0], b[0]], [a[2], b[2]])) * way >= -1e-9
        q = r[k][r[k][:, 0].argsort()]
        return lambda x: np.interp(x, q[:, 0], q[:, 2])


def _reopened(points, quads, lids, layers):
    """The lids go where the drawing has them: the upper edge under the band of the lashes, the lower one along the
    white. An opening that is too low shows as skin between the lashes and the eye."""
    unit = lids.half * 2 / lids.scale
    c, top, low = _span(_opened(layers["lashup"] > SHOWN, _thick(layers["lashup"]) * 0.19))
    top, low = _smooth(top, 0.02 * unit), _smooth(low, 0.02 * unit)
    u = lids.place(low - 0.4 * (low - top), c)
    cw, _, lw = _span(layers["eyewhite"] > SHOWN)
    d = lids.place(_smooth(lw, 0.02 * unit), cw)
    rim = lids.rim
    i, o = rim[:, 0].argmin(), rim[:, 0].argmax()
    line = np.interp(rim[:, 0], rim[[i, o], 0], rim[[i, o], 2])
    corner = np.interp(rim[[i, o], 0], u[:, 0], u[:, 1]) - 0.03 * lids.far * np.array([1, 0])
    goal = rim[:, [0, 2]].copy()
    for j, (x, _, z) in enumerate(rim):
        if j in (i, o):
            goal[j, 1] = corner[int(j == o)]
        elif z >= line[j]:
            goal[j, 1] = np.interp(x, u[:, 0], u[:, 1])
        else:  # never above the corners' line
            goal[j, 1] = min(np.interp(x, d[:, 0], d[:, 1]), np.interp(x, rim[[i, o], 0], corner))
    move = goal - rim[:, [0, 2]]
    off = np.hypot(
        (points[:, 0] - lids.middle[0]) / (1.63 * lids.half),
        (points[:, 2] - lids.middle[2]) / (1.5 * lids.half),
    )
    near = (points[:, 0] > 1e-6) & (points[:, 1] < rim[:, 1].max() + 0.5 * lids.far)
    still, free = near & (off > 1) & (off < 1.6), near & (off <= 1)
    at = np.r_[rim[:, [0, 2]], points[still][:, [0, 2]]]
    dist = np.sqrt(((at[:, None] - at[None]) ** 2).sum(2))
    w = np.linalg.lstsq(dist, np.r_[move, np.zeros((still.sum(), 2))], rcond=None)[0]
    here = points[free]
    step = np.sqrt(((here[:, None, [0, 2]] - at[None]) ** 2).sum(2)) @ w
    there = here.copy()
    there[:, [0, 2]] += step
    there[:, 1] += lids.skin(there[:, [0, 2]]) - lids.skin(here[:, [0, 2]])
    out = points.copy()
    out[free] = there
    _mirrored(points, out, np.flatnonzero(free), lids.far)
    return out


def _mirrored(before, now, moved, far):
    """What was done to points at x > 0 is done to their twins."""
    for k in moved:
        gap = ((before - before[k] * [-1, 1, 1]) ** 2).sum(1)
        m = int(gap.argmin())
        if gap[m] < (1e-3 * far) ** 2:
            now[m] = now[k] * [-1, 1, 1]


def _emptied(points, lids, plane):
    """Walls of an eye socket go behind the sheets: they would hide the edge of the iris."""
    at = points[:, [0, 2]]
    near = np.hypot(*((at - lids.middle[[0, 2]]) / lids.half).T) < 1.5
    k = np.flatnonzero(~lids.outside & near & (points[:, 0] > 1e-6))
    out = points.copy()
    if len(k):
        need = np.maximum(plane(at[k]), lids.skin(at[k])) + 0.03 * lids.far - out[k, 1]
        out[k, 1] += max(0.0, float(need.max()))  # all of it at once, so that it folds nowhere
        _mirrored(points, out, k, lids.far)
    return out


# ---- the sheets


def _thick(alpha):
    """How thick a band is, in pixels, without its spikes."""
    _, a, b = _span(alpha > SHOWN)
    return float(np.median(b - a)) + 1


def _iris(lids, alpha):
    r, c = np.nonzero(alpha > SHOWN)
    ends = lids.place([r.min(), r.max()], [c.min(), c.max()])
    mid, half = ends.mean(0), abs(np.ptp(ends, 0)) / 2
    p, quads = _disc(8)
    q = mid + p * half
    rim = lids.rim
    gx, gz = np.linalg.lstsq(np.c_[rim[:, [0, 2]], np.ones(len(rim))], rim[:, 1], rcond=None)[0][:2]
    gx = np.clip(gx, *np.tan(np.radians(TURN)))
    gz = -np.clip(-gz, *np.tan(np.radians(LEAN)))

    def flat(p):
        return (np.atleast_2d(p) - mid) @ np.array([gx, gz])

    y = flat(q) - DISH * 2 * half[1] * (p**2).sum(1)
    back = float((lids.skin(q) - y).max()) + 0.01 * lids.far  # wholly behind the skin
    return np.c_[q[:, 0], y + back, q[:, 1]], quads, lambda p: flat(p) + back, mid, half


def _white(lids, iris):
    _, _, plane, mid, half = iris
    u = np.linspace(-1, 1, 13)
    x = lids.middle[0] + u * lids.half * 1.05
    p, quads = _strip(
        np.c_[x, lids.edge(1)(x) + 0.05 * lids.far], np.c_[x, lids.edge(-1)(x) - 0.05 * lids.far], 4
    )
    skin = lids.skin(p)
    # right behind the lids, and further in only where the iris lies before it
    r = np.hypot(*((p - mid) / half).T)
    w = np.clip((2.0 - r) / 0.5, 0, 1)
    deep = np.maximum(plane(p) - skin + 0.012 * lids.far, 0.02 * lids.far)
    return np.c_[p[:, 0], skin + 0.02 * lids.far + w * (deep - 0.02 * lids.far), p[:, 1]], quads


def _hairs(lids, alpha, way, columns, rows, most):
    """A band along the lid and the spikes that stand out from it, lifted the more the further they are from it."""
    mask, unit = alpha > SHOWN, lids.half * 2 / lids.scale
    wide = _thick(alpha)
    if wide > 0.05 * unit:
        band = np.zeros_like(mask)
        band[tuple(_pieces(_opened(mask, 0.19 * wide))[0].T)] = True
    else:  # a line: its spikes hang below
        c, a, _ = _span(mask)
        a = np.round(_smooth(a, 0.02 * unit)).astype(int)
        band = np.zeros_like(mask)
        for k in range(max(2, round(0.016 * unit))):
            band[np.minimum(a + k, len(mask) - 1), c] = True
    c, a, b = _span(band)
    a, b = _smooth(a, 0.017 * unit), _smooth(b + 1, 0.017 * unit)
    u = np.linspace(c[0], c[-1], columns + 1)
    parts = [_strip(lids.place(np.interp(u, c, a), u), lids.place(np.interp(u, c, b), u), rows)]
    inner = band & np.roll(band, 1, 0) & np.roll(band, -1, 0) & np.roll(band, 1, 1) & np.roll(band, -1, 1)
    body = np.argwhere(band & ~inner)
    for piece in _pieces(mask & ~band)[:most]:
        if len(piece) < 1e-4 * unit**2:
            continue
        gap = np.sqrt(((piece[:, None] - body[None]) ** 2).sum(2)).min(1)
        root, tip = piece[gap <= gap.min() + 1.5].mean(0), piece[gap.argmax()].astype(float)
        long = np.hypot(*(tip - root))
        if long < 0.014 * unit:
            continue
        ax = (tip - root) / long
        side = np.array([-ax[1], ax[0]])
        t, s = (piece - root) @ ax, (piece - root) @ side
        left, right = [], []
        for h in (0, 0.4, 0.75, 1):
            k = abs(t - h * long) < max(1.5, 0.12 * long)
            mid = s[k].mean() if k.any() else 0.0
            half = 0.5 if h == 1 else max(np.ptp(s[k]) / 2 if k.any() else 0, 0.8)
            base = root + ax * (h * long - (min(0.65 * wide, 0.11 * unit) if h == 0 else 0)) + side * mid
            left.append(base - side * half)
            right.append(base + side * half)
        parts.append(_strip(*(lids.place(*np.array(q).T) for q in (left, right))))
    p, quads = _joined(parts)
    away = np.maximum(0, (p[:, 1] - lids.edge(way)(p[:, 0])) * way)
    return np.c_[p[:, 0], lids.skin(p) - 0.005 * lids.far - 0.35 * away, p[:, 1]], quads


def _shade(lids, band, columns=14):
    """From behind the lashes a little way down over the eye."""
    low = band[2 * (columns + 1) : 3 * (columns + 1)]
    low = low[low[:, 0].argsort()]
    x = np.linspace(*(lids.middle[0] + np.array([-0.94, 0.94]) * lids.half), 9)
    z = np.minimum(lids.edge(1)(x), np.interp(x, low[:, 0], low[:, 2]))
    p, quads = _strip(np.c_[x, z + 0.01 * lids.far], np.c_[x, z - 0.035 * lids.far])
    return np.c_[p[:, 0], lids.skin(p) + 0.006 * lids.far, p[:, 1]], quads


def _lights(lids, alpha, plane):
    parts = []
    for piece in _pieces(alpha > SHOWN)[:4]:
        if len(piece) < 12:
            continue
        rows = np.linspace(piece[:, 0].min(), piece[:, 0].max(), 5)
        ends = [piece[abs(piece[:, 0] - r) <= max(1, np.ptp(rows) / 12)][:, 1] for r in rows]
        a, b = (lids.place(rows, [f(e) + d for e in ends]) for f, d in ((np.min, 0), (np.max, 1)))
        parts.append(_strip(a, b))
    if not parts:
        return None
    p, quads = _joined(parts)
    return np.c_[p[:, 0], plane(p) - 0.075 * lids.far, p[:, 1]], quads


def _within(places, alpha):
    """Places pulled in to where the layer is painted: a sheet wider than its layer would have holes."""
    c, top, low = _span(alpha > SHOWN)
    edge = 0.03 * (c[-1] - c[0])
    x = np.clip(places[:, 0], c[0] + edge, c[-1] - edge)
    top, low, middle = (np.interp(x, c, q) for q in (top, low, (top + low) / 2))
    return np.c_[
        x, np.clip(places[:, 1], np.minimum(top + edge, middle), np.maximum(low - edge, middle)) + 0.5
    ]


def build(points, quads, marks, layers, lids_too=True):
    """(the head with its lids where the drawing has them, {name: (points, quads, places in the picture)}) for the
    eye at x > 0. Without `lids_too` the head stays as it is."""
    missing = [n for n in NEEDED if n not in layers or not (layers[n][..., 3] > SHOWN).any()]
    if missing:
        raise ValueError(f"layers missing or empty: {', '.join(missing)}")
    if len({layers[n].shape for n in layers}) > 1:
        raise ValueError(
            "the layers are not of one size: put each back in its place in the whole picture first"
        )
    half = next(iter(layers.values())).shape[1] // 2
    alpha = {n: np.where(np.arange(a.shape[1]) >= half, a[..., 3], 0.0) for n, a in layers.items()}
    if not all((alpha[n] > SHOWN).any() for n in NEEDED):
        raise ValueError("no eye in the right half of the picture")
    points = np.asarray(points, float)
    lids = _Lids(points, quads, marks, alpha["eyewhite"] > SHOWN)
    if lids_too:
        points = _reopened(points, quads, lids, alpha)
        lids.read(points, quads)
    iris = _iris(lids, alpha["iris"])
    if lids_too:
        points = _emptied(points, lids, iris[2])
    out = {
        "iris": iris[:2],
        "eyewhite": _white(lids, iris),
        "lashup": _hairs(lids, alpha["lashup"], 1, 14, 2, 9),
    }
    out["shade"] = _shade(lids, out["lashup"][0])
    if (alpha.get("lashlow", np.zeros(1)) > SHOWN).any():
        out["lashlow"] = _hairs(lids, alpha["lashlow"], -1, 10, 1, 6)
    if (alpha.get("highlight", np.zeros(1)) > SHOWN).any():
        lights = _lights(lids, alpha["highlight"], iris[2])
        if lights:
            out["highlight"] = lights
    out = {n: (p, q, lids.pixel(p)) for n, (p, q) in out.items()}
    p, q, places = out["eyewhite"]
    out["eyewhite"] = p, q, _within(places, alpha["eyewhite"])
    return points, out


def both(points, quads, marks, layers, lids_too=True):
    """(the head, the sheets at x > 0, those at x < 0), each eye from its own half of the picture. The lids are made
    from the right half and mirrored."""
    points, right = build(points, quads, marks, layers, lids_too)
    wide = next(iter(layers.values())).shape[1]
    _, other = build(points, quads, marks, {n: a[:, ::-1] for n, a in layers.items()}, lids_too=False)
    left = {
        n: (p * [-1, 1, 1], [f[::-1] for f in q], np.c_[wide - uv[:, 0], uv[:, 1]])
        for n, (p, q, uv) in other.items()
    }
    return points, right, left


def carved(points):
    """How far an iris strays from a flat sheet, as a share of its height."""
    p = np.asarray(points, float)
    a = np.c_[np.ones(len(p)), p[:, [0, 2]]]
    return float(
        np.ptp(p[:, 1] - a @ np.linalg.lstsq(a, p[:, 1], rcond=None)[0]) / max(np.ptp(p[:, 2]), 1e-9)
    )


def measures(sheets):
    """{code: value} for asset.checks."""
    return {
        "IRIS_CARVED": carved(sheets["iris"][0]),
        "EYE_HEAVY": float(sum(2 * len(q) for _, q, *_ in sheets.values())),
    }
