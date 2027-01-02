# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Where the outline of a figure lies outside or inside the drawn one, in metres, and which part makes it there. Five
rounds of looking at pictures left the outline of a figure 15 mm off; one round with these numbers halved that.

numpy only."""

from __future__ import annotations

import numpy as np

from . import place

STEP = 0.03  # of the height between two places that are measured
THIN = 0.008  # of the height: what is narrower is a loose strand, and no outline
ASIDE = 0.1  # of the height a figure may stand beside its place


def _wide(mask, least):
    """`mask` without the stretches of a row that are shorter than `least` pixels."""
    line = np.pad(mask.astype(np.int8), ((0, 0), (1, 1)))
    turn = np.diff(line, axis=1)
    (r, a), (_, b) = np.nonzero(turn == 1), np.nonzero(turn == -1)
    out = np.zeros((mask.shape[0], mask.shape[1] + 1), np.int8)
    keep = b - a >= least
    np.add.at(out, (r[keep], a[keep]), 1)
    np.add.at(out, (r[keep], b[keep]), -1)
    return out.cumsum(1)[:, :-1] > 0


def _brought(mask, rows):
    """The figure in `mask`, cut out and brought to `rows` rows."""
    r, c = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(r):
        raise ValueError("画里这个视图是空的")
    mask = mask[r[0] : r[-1] + 1, c[0] : c[-1] + 1]
    scale = len(mask) / rows
    at = [np.minimum(((np.arange(int(n / scale)) + 0.5) * scale).astype(int), n - 1) for n in mask.shape]
    return mask[np.ix_(*at)]


def _beside(a, b, most):
    """How many columns `b` has to go to the right to lie on `a` best."""
    own, other = a.astype(float), b.astype(float)
    n = a.shape[1] * 2
    like = np.fft.irfft((np.fft.rfft(own, n) * np.conj(np.fft.rfft(other, n))).sum(0), n)
    far = np.arange(-most, most + 1)
    return int(far[np.argmax(like[far])])


def _laid(mask, parts, turn):
    """The drawn figure and the made one on top of each other, at one height and on one floor: (drawn pixels, part in
    front at every pixel or -1, made pixels, names, pixels a metre, metres at column 0)."""
    names, part, left, _, scale = place.looked(parts, turn)
    tall = place.TALL
    a = _brought(np.asarray(mask, bool), tall)
    most = int(ASIDE * tall)
    wide = max(a.shape[1], part.shape[1]) + 2 * most
    own = np.full((tall, wide), -1)
    own[:, most : most + part.shape[1]] = part[:tall]
    seen = np.zeros((tall, wide), bool)
    seen[: len(a), most : most + a.shape[1]] = a[:tall]
    thin = max(int(THIN * tall), 1)
    seen, solid = _wide(seen, thin), _wide(own >= 0, thin)
    aside = _beside(seen, solid, most + abs(a.shape[1] - part.shape[1]))
    return seen, np.roll(own, aside, 1), np.roll(solid, aside, 1), names, scale, left - (most + aside) / scale


def drawn_edges(mask, parts, turn):
    """[[height, left, right]] of the drawn outline at every row, in metres of the model: height over its floor, and
    across in the picture as `place` counts it."""
    seen, _, _, _, scale, left = _laid(mask, parts, turn)
    rows = [(r, np.flatnonzero(seen[r])) for r in range(len(seen))]
    return np.array(
        [[(len(seen) - r) / scale, left + p[0] / scale, left + p[-1] / scale] for r, p in rows if len(p)]
    )


def gaps(drawn, parts):
    """({turn: {"sides": [[height, left, right, part left, part right]], "top": [[across, up, part]]}}, {turn: mean}).

    `drawn` is {turn: mask of the figure in the drawing}, `parts` {part: (points, triangles)}. Metres; more than 0: the
    drawn outline lies further out there, less than 0: further in. Left and right are those of the picture, `across`
    is counted from the middle of the head. Both figures are brought to one height and stand on one floor."""
    out, mean = {}, {}
    for turn, mask in drawn.items():
        seen, own, solid, names, scale, _ = _laid(mask, parts, turn)
        tall = len(seen)
        sides, top, every = [], [], []
        step = max(int(STEP * tall), 1)
        for r in range(step, tall, step):
            p, q = np.flatnonzero(seen[r]), np.flatnonzero(solid[r])
            if len(p) and len(q):
                two = (q[0] - p[0]) / scale, (p[-1] - q[-1]) / scale
                sides.append([(tall - r) / scale, *two, names[own[r, q[0]]], names[own[r, q[-1]]]])
                every += two
        head = np.flatnonzero(seen[: tall // 3].any(0))
        middle = (head[0] + head[-1]) // 2
        for c in range(middle - (middle - head[0]) // step * step, head[-1], step):
            p, q = (np.flatnonzero(m[: tall // 3, c]) for m in (seen, solid))
            if len(p) and len(q):
                top.append([(c - middle) / scale, (q[0] - p[0]) / scale, names[own[q[0], c]]])
                every.append(top[-1][1])
        out[turn], mean[turn] = {"sides": sides, "top": top}, float(np.abs(every).mean())
    return out, mean
