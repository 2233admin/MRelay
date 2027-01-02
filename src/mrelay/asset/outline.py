# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The outline of a head against the outline it is drawn with, height by height. Both are given as
(heights, low edge, high edge) in distances from eye to chin: height 0 is the chin, 1 the eyes."""

from __future__ import annotations

import numpy as np

UP = np.arange(-0.45, 4.0, 0.02)  # beyond any crown: some heads are large for their face
# what a stretch of the outline is called
FRONT = {  # below the eyes they begin and end where the jaw leaves the neck, see `corner`
    "脖子": (-0.4, 0.0),
    "下颌": (0.0, 0.5),
    "脸颊": (0.5, 0.75),
    "眼睛两侧": (0.75, 1.3),
    "额头两侧": (1.3, 2.0),
    "头顶": (2.0, 2.5),  # up to the crown that is drawn
}
SIDE = {
    "下巴": (0.0, 0.2),
    "嘴唇": (0.2, 0.48),
    "鼻子": (0.48, 0.85),
    "鼻根": (0.85, 1.25),
    "额头": (1.25, 2.1),
}
BACK = {"后颈": (-0.3, 0.4), "后脑": (0.6, 2.2)}


def of_shape(shapes, chin, far, axis, up=UP):
    """Of triangles (n, 3, xyz), along x (0) or y (1): where each height cuts them, outermost."""
    low, high = np.full(len(up), np.nan), np.full(len(up), np.nan)
    z, w = (shapes[..., 2] - chin) / far, shapes[..., axis] / far
    for i, level in enumerate(up):
        cut = (z.min(1) < level) & (z.max(1) >= level)
        if not cut.any():
            continue
        a, b = z[cut], w[cut]
        met = []
        for p, q in ((0, 1), (1, 2), (2, 0)):
            over = (a[:, p] < level) != (a[:, q] < level)
            t = (level - a[over, p]) / (a[over, q] - a[over, p])
            met.append(b[over, p] + t * (b[over, q] - b[over, p]))
        met = np.concatenate(met)
        low[i], high[i] = met.min(), met.max()
    return np.array([up, low, high])


def of_mask(mask, chin, far, middle, up=UP):
    """Of a cut-out drawing; `chin` is its row, `far` the pixels from eye to chin, `middle` the column that is 0."""
    low, high = np.full(len(up), np.nan), np.full(len(up), np.nan)
    for i, level in enumerate(up):
        row = int(np.floor(chin - level * far))
        if 0 <= row < len(mask) and (there := np.flatnonzero(mask[row])).size:
            low[i], high[i] = (there[0] - middle) / far, (there[-1] + 1 - middle) / far
    return np.array([up, low, high])


def ears(shapes, chin, far, ear, up=UP):
    """Which heights have ears standing out of the outline. `ear`: how far back (y) they sit. In front of them the
    face is nearly as wide as the head, so a height where it is not has an ear."""
    whole = of_shape(shapes, chin, far, 0, up)
    face = of_shape(shapes[shapes[..., 1].max(1) < ear - 0.25 * far], chin, far, 0, up)
    out = (whole[2] - whole[1]) - (face[2] - face[1]) > 0.2
    near = np.flatnonzero(out & (up > 0.3) & (up < 1.7))
    if not len(near):
        return np.zeros(len(up), bool)
    # one stretch, the longest
    runs = np.split(near, np.flatnonzero(np.diff(near) > 2) + 1)
    run = max(runs, key=len)
    there = np.zeros(len(up), bool)
    there[max(run[0] - 2, 0) : run[-1] + 3] = True
    return there


def corner(drawn):
    """The height at which the jaw comes out from behind the neck: below it the front view shows the neck."""
    wide = drawn[2] - drawn[1]
    low = (drawn[0] > -0.1) & (drawn[0] < 0.6) & np.isfinite(wide)
    if not low.any():
        return 0.0
    out = low & (wide > 1.08 * wide[low].min()) & (drawn[0] > drawn[0][low][wide[low].argmin()])
    return float(drawn[0][out][0]) if out.any() else 0.0


def crown(edges):
    """How high the head is."""
    there = np.isfinite(edges[1])
    return float(edges[0][there].max()) if there.any() else 0.0


def widths(own, drawn, skip=None):
    """{stretch: how much wider it is than drawn, as a part of the drawn width}; narrower is below 0. Stretches of
    which less than half can be compared are left out."""
    out, neck = {}, corner(drawn)
    table = FRONT | {
        "脖子": (neck - 0.25, neck - 0.04),
        "下颌": (neck + 0.06, FRONT["下颌"][1]),
        "头顶": (FRONT["头顶"][0], crown(drawn) - 0.1),  # above that a row of pixels decides
    }
    for name, there in _stretches(table, own, drawn, skip):
        a, b = (q[2, there] - q[1, there] for q in (own, drawn))
        out[name] = float(a.sum() / b.sum() - 1)
    return out


def profile(own, drawn):
    """{stretch: how far it lies in front of what is drawn}, tip of the nose laid on tip of the nose; the back of
    the head the same, further back is above 0. Front is the low edge."""
    nose = [_tip(q) for q in (own, drawn)]
    if None in nose:
        return {}
    top = crown(drawn) - 0.25  # nearer to the crown the edge lies nearly flat
    fore, back = SIDE | {"头顶前": (SIDE["额头"][1], top)}, BACK | {"头顶后": (BACK["后脑"][1], top)}
    out = {
        n: float((drawn[1, t] - own[1, t]).mean() - nose[1] + nose[0])
        for n, t in _stretches(fore, own, drawn)
    }
    return out | {
        n: float((own[2, t] - drawn[2, t]).mean() - nose[0] + nose[1])
        for n, t in _stretches(back, own, drawn)
    }


def unlike(one, two):
    """How much two drawn faces differ, each (front, side), in distances from eye to chin: cheeks and jaw, skull, profile
    and how high the crown is. The same face drawn twice differs by about 0.08; two characters should by more."""
    return float(np.sqrt(((_face(*one) - _face(*two)) ** 2).mean()))


def _face(front, side):
    def at(edges, values, levels):
        there = np.isfinite(values)
        return np.interp(levels, edges[0][there], values[there])

    wide = at(front, front[2] - front[1], np.r_[np.linspace(0.24, 0.48, 7), np.linspace(1.45, 2.1, 7)])
    line = at(side, side[1], np.linspace(0.02, 1.9, 14)) - (_tip(side) or 0.0)
    return np.r_[wide, line, crown(front) / 2]


def _tip(edges):
    near = (edges[0] > 0.45) & (edges[0] < 0.9) & np.isfinite(edges[1])
    return float(edges[1, near].min()) if near.any() else None


def forehead(side):
    """How far the forehead stands out before the tip of the nose; less than nothing when it lies behind it."""
    tip, high = _tip(side), (side[0] > 1.2) & (side[0] < 1.9) & np.isfinite(side[1])
    return float(tip - side[1, high].min()) if tip is not None and high.any() else None


def _stretches(table, own, drawn, skip=None):
    both = np.isfinite(own[1:]).all(0) & np.isfinite(drawn[1:]).all(0)
    if skip is not None:
        both &= ~skip
    for name, (low, high) in table.items():
        stretch = (own[0] >= low) & (own[0] < high)
        if (there := stretch & both).any() and there.sum() >= 0.5 * stretch.sum():
            yield name, there
