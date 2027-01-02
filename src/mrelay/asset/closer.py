# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Where to look closer: the places of two pictures that differ most, each to be shown again at a higher resolution.

One picture of a whole head spends as many pixels on a cheek as on an eye, and whoever judges by it sees both equally
badly. Here the pixels go where they are needed, as an adaptive renderer sends its rays: a coarse look finds the
places, and only those are rendered again, sharp. A drawing has no more detail than it has, and is only enlarged."""

from __future__ import annotations

import numpy as np


def _mean(a, n):
    """Mean over n x n round every place; outside of the picture counts as nothing."""
    before = n // 2
    a = np.pad(a, ((before + 1, n - 1 - before), (before + 1, n - 1 - before), *[(0, 0)] * (a.ndim - 2)))
    s = a.cumsum(0).cumsum(1)
    return (s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]) / n**2


def unlike(one, other, soft):
    """How differently two pictures (h, w, 3) look at every place, blurred first: a line a hair aside is no matter."""
    return np.linalg.norm(_mean(one.astype(float), soft) - _mean(other.astype(float), soft), axis=2)


def spots(off, count, size, least=0.0):
    """Up to `count` squares [x0, y0, x1, y1] of `size` that hold most of `off`, worst first, none upon another."""
    h, w = off.shape
    size = min(size, h, w)
    s = np.pad(off, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    held = (s[size:, size:] - s[:-size, size:] - s[size:, :-size] + s[:-size, :-size]) / size**2
    out = []
    while len(out) < count and held.max() > least:
        y, x = (int(v) for v in np.unravel_index(held.argmax(), held.shape))
        out.append([x, y, x + size, y + size])
        held[max(0, y - size + 1) : y + size, max(0, x - size + 1) : x + size] = -np.inf
    return out
