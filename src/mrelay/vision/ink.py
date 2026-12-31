# SPDX-License-Identifier: GPL-3.0-only
"""The line drawing of a view, part by part. Each part is read whole and as large as there is of it, so its
lines go on where another part covers it; they come as points to build from and as pictures to look at."""

from __future__ import annotations

import numpy as np

from . import parcel, photo, pixels, strokes

RIM = 9  # pixels of a close-up: a line that keeps this near to the outline is the outline read again

SMOOTH = 2


def read(shot, square, at, fine=0.5):
    """[{"kind": "outline" or "inner", "dark", "pixels": in the picture, "points": [across, up] in heights of
    the figure}] of a close-up that covers `square` of the picture; the strongest first."""
    there = shot[..., 3] > 0.5
    if not there.any():
        return []
    k = shot.shape[1] / (square[2] - square[0])
    smooth = strokes.blur(there.astype(float), SMOOTH) > 0.5  # without the stairs of an enlarged drawing
    out = [
        ("outline", 1.0, strokes.even(np.vstack([q, q[:1]]).astype(float), 1.5))
        for q in pixels.outlines(smooth)
        if len(q) > 12
    ]
    inner = pixels.shrunk(there, RIM / 3)
    if inner.any():
        size, deep = max(np.ptp(np.nonzero(there), 1)), pixels.shrunk(there, RIM)
        for s, q in strokes.drawn(photo.on_paper(shot), inner, fine, size):
            x, y = np.clip(q.astype(int), 0, np.array(there.shape[::-1]) - 1).T
            if deep[y, x].mean() > 0.4:
                out.append(("inner", s, q))
    rows = []
    for kind, dark, line in out:
        line = pixels.simple(np.asarray(line, float), 0.6, closed=False)
        spot = line / k + square[:2]
        placed = [parcel.placed([x, y, x, y], at)[:2] for x, y in spot]
        rows.append({"kind": kind, "dark": round(min(1.0, dark), 2), "pixels": spot.round(2).tolist()})
        rows[-1]["points"] = placed
    return rows


def laid(out, line, value, k=1.0, move=(0, 0), wide=1.0, where=None):
    """Lays a line on the plane `out`, `value` strong and `wide` pixels wide; only `where` that is true."""
    q = (np.asarray(line, float) - move) * k
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    s = np.arange(0, d[-1] + 0.4, 0.4)
    x, y = (np.interp(s, d, q[:, i]) for i in (0, 1))
    r = int(np.ceil(wide / 2 + 1))
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            a, b = np.floor(x).astype(int) + i, np.floor(y).astype(int) + j
            full = np.clip(wide / 2 + 0.5 - np.hypot(a + 0.5 - x, b + 0.5 - y), 0, 1) * value
            good = (a >= 0) & (b >= 0) & (a < out.shape[1]) & (b < out.shape[0]) & (full > 0)
            if where is not None:
                good[good] = where[b[good], a[good]]
            np.maximum.at(out, (b[good], a[good]), full[good])
    return out


def strength(row):
    """Outlines are 1; lines within a part stay below, by how dark they are drawn."""
    return 1.0 if row["kind"] == "outline" else 0.35 + 0.45 * row["dark"]


def view(lines, order, top, ids, k=3):
    """What shows of all lines, `k` times the size of the picture. `lines` {part: rows}, `top` the number of
    the part on top at each pixel, `ids` {part: number}."""
    ink = np.zeros([k * q for q in top.shape])
    for name in order:
        shows = pixels.grown(top == ids[name], 1).repeat(k, 0).repeat(k, 1)
        for q in lines.get(name, ()):
            wide = 2.6 if q["kind"] == "outline" else 1.8
            laid(ink, q["pixels"], strength(q), k, (0, 0), wide, shows)
    return np.repeat(1 - ink[..., None], 3, 2)


def picture(rows, square, size):
    """The lines of one part on white, `size` pixels along each side of `square`."""
    ink = np.zeros((size, size))
    k = size / (square[2] - square[0])
    for q in rows:
        laid(ink, q["pixels"], strength(q), k, square[:2], 3 if q["kind"] == "outline" else 2)
    return np.repeat(1 - ink[..., None], 3, 2)
