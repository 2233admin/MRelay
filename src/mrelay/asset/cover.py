# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The first step of a figure: every part as one closed, plain body that has the outline of the part in front
and from the side. It stands where the part belongs, so the whole figure is there from the start, and each
later step takes some of these covers away for the real thing.

A point lies in a part where both outlines cover it. Between them the drawing says nothing, so every run of
the outline is rounded: a sleeve along its length, everything else along its height."""

from __future__ import annotations

import numpy as np

from ..vision import pixels, strokes

STEPS = 56  # cells along the longest side of a part
ROUND = 2.4  # 2 is an ellipse, more is squarer
SMOOTH = 8  # how often the steps of the cells are evened out
LYING = 1.5  # wider than high by this: rounded along its width, as a sleeve in a T-pose


def plain(mask, part=0.05):
    """The outline without its small ends and gaps, as hair is blocked in: what is smaller than that share of
    the part goes, holes are closed."""
    high, wide = (np.ptp(q) + 1 for q in np.nonzero(mask))
    reach = max(1.0, part * max(high, wide) / 2)
    room = int(3 * reach) + 2
    soft = strokes.blur(np.pad(pixels.solid(mask), room).astype(float), reach)
    return (soft > 0.42)[room:-room, room:-room]


def _runs(line):
    """First and one past the last index of every unbroken run."""
    edge = np.flatnonzero(np.diff(np.r_[0, line.astype(int), 0]))
    return edge.reshape(-1, 2)


def _on_grid(mask, across, down, a, z):
    """The mask, sampled at the places `a` along its width and `z` along its height."""
    i = np.abs(across[None] - a[:, None]).argmin(1)
    j = np.abs(down[None] - z[:, None]).argmin(1)
    return mask[np.ix_(j, i)]


def _rounded(front, side, x, y):
    """For one row: which cells of x by y lie in it."""
    out = np.zeros((len(x), len(y)), bool)
    step = x[1] - x[0]
    for a, b in _runs(front):
        for c, d in _runs(side):
            hx, hy = (b - a) * step / 2, (d - c) * step / 2
            mx, my = (x[a] + x[b - 1]) / 2, (y[c] + y[d - 1]) / 2
            far = np.abs((x - mx) / hx)[:, None] ** ROUND + np.abs((y - my) / hy)[None] ** ROUND
            out |= far <= 1
    return out


def body(front, side, steps=STEPS):
    """(corners, quads) of a part in heights of the figure, Blender's axes. `front` and `side` are
    (mask, places of its columns, heights of its rows); the drawings of two views never agree to the pixel,
    so the side is moved and stretched to the heights of the front."""
    spans = []
    for mask, across, down in (front, side):
        z, a = down[mask.any(1)], across[mask.any(0)]
        spans.append((a.min(), a.max(), z.min(), z.max()))
    (x0, x1, z0, z1), (y0, y1, s0, s1) = spans
    lying = (x1 - x0) > LYING * (z1 - z0) and (x1 - x0) > LYING * (y1 - y0)
    sizes = x1 - x0, y1 - y0, z1 - z0
    step = max(min(max(sizes) / steps, min(sizes) / 14), max(sizes) / 130)  # a leg is long and thin
    x, y, z = (
        np.arange(low - 5 * step, high + 5.5 * step, step) for low, high in ((x0, x1), (y0, y1), (z0, z1))
    )
    seen = _on_grid(*front, x, z) & (z >= z0)[:, None] & (z <= z1)[:, None]
    seen &= (x >= x0) & (x <= x1)
    full = np.zeros((len(x), len(y), len(z)), bool)
    if lying:  # the side shows only its end: as deep as that, thinner where it is thinner from the front
        most = max(1, seen.sum(0).max())
        for i in range(len(x)):
            half = (y1 - y0) / 2 * seen[:, i].sum() / most
            deep = np.abs(y - (y0 + y1) / 2) <= max(half, step)
            full[i] = _rounded(seen[:, i], deep, z, y).T
    else:
        stretched = s0 + (z - z0) / max(z1 - z0, 1e-9) * (s1 - s0)
        flat = _on_grid(*side, y, stretched) & (y >= y0) & (y <= y1)
        for k in range(len(z)):
            full[:, :, k] = _rounded(seen[k], flat[k], x, y)
    if not full.any():
        raise ValueError("两个视图的外形对不上，罩不出体积")
    corners, quads = _skin(full, np.array([x[0], y[0], z[0]]), step)
    low, high = corners.min(0), corners.max(0)  # evening out rounds the ends off: back to what was measured
    least, most = np.array([[x0, y0, z0], [x1, y1, z1]])
    return least + (corners - low) / (high - low) * (most - least), quads


def _soft(v):
    for ax in range(3):
        q = np.moveaxis(v, ax, 0).copy()
        q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
        v = np.moveaxis(q, 0, ax)
    return v


def _skin(full, start, step):
    """Quads round the cells that are full, a corner for every cell the surface goes through."""
    v = full.astype(float)
    for _ in range(SMOOTH):
        v = _soft(v)
    level = float(np.sort(v, axis=None)[-int(full.sum())])  # evened out, but as large as before
    thin = np.maximum(_soft(full.astype(float)), 0.55 * full)  # what is thin would be gone or come apart
    v = v / (2 * level) if level > 0.3 else thin
    inside = v > 0.5
    n = np.array(full.shape) - 1
    count = np.zeros(n)
    place = np.zeros((*n, 3))
    corner = [np.array(q) for q in np.ndindex(2, 2, 2)]

    def at(m, c):
        return m[tuple(slice(c[i], c[i] + n[i]) for i in range(3))]

    for ax in range(3):
        for c in corner:
            if c[ax]:
                continue
            e = c.copy()
            e[ax] = 1
            a, b = at(v, c), at(v, e)
            cut = at(inside, c) != at(inside, e)
            t = np.where(cut, (0.5 - a) / np.where(cut, b - a, 1), 0)
            spot = np.broadcast_to(c.astype(float), (*n, 3)).copy()
            spot[..., ax] = t
            place += spot * cut[..., None]
            count += cut
    used = count > 0
    number = np.full(n, -1)
    number[used] = np.arange(used.sum())
    corners = start + (np.argwhere(used) + place[used] / count[used][:, None]) * step
    quads = []
    for ax in range(3):
        one, two = (ax + 1) % 3, (ax + 2) % 3
        low = [slice(None)] * 3
        high = [slice(None)] * 3
        low[ax], high[ax] = slice(0, -1), slice(1, None)
        a, b = inside[tuple(low)], inside[tuple(high)]
        for way in (a & ~b, b & ~a):
            cell = np.argwhere(way)
            ring = []
            for p, q in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
                w = cell.copy()
                w[:, one] += p
                w[:, two] += q
                ring.append(number[tuple(w.T)])
            ring = np.stack(ring, 1)
            quads.append(ring if len(quads) % 2 == 0 else ring[:, ::-1])
    return corners, np.concatenate(quads)
