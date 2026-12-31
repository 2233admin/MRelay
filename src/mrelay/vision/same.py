# SPDX-License-Identifier: GPL-3.0-only
"""The same thing drawn in two pictures at two sizes: how much larger is one, and where does it lie in the other?

A face drawn large and the whole figure drawn small only fit together when this is known. Read off by hand it was
wrong by a sixth, and the head came out that much too small."""

from __future__ import annotations

import numpy as np

SURE = 0.6  # of 1; drawings of one face by one hand give 0.8 and more


def _grey(a):
    a = np.asarray(a, float)
    return a if a.ndim == 2 else a[..., :3] @ [0.3, 0.59, 0.11]


def shrunk(a, k):
    """A picture `k` times smaller, every pixel the mean of what falls on it."""
    for axis in (0, 1):
        n = a.shape[axis]
        many = max(round(n / k), 1)
        cuts = np.linspace(0, n, many + 1)
        total = np.concatenate([np.zeros_like(a.take([0], axis)), np.cumsum(a, axis)], axis)
        low = np.minimum(cuts.astype(int), n - 1)
        part = (cuts - low).reshape([-1, 1] if axis == 0 else [1, -1])
        at = total.take(low, axis) * (1 - part) + total.take(low + 1, axis) * part
        a = np.diff(at, axis=axis) / (n / many)
    return a


def _score(patch, sheet):
    """How well the patch fits at every place it can lie, -1 to 1."""
    patch = patch - patch.mean()
    size = [-(-(a + b) // 48) * 48 for a, b in zip(sheet.shape, patch.shape, strict=True)]
    f = np.fft.rfft2(sheet, size)
    ones = np.conj(np.fft.rfft2(np.ones_like(patch), size))
    fits = np.fft.irfft2(f * np.conj(np.fft.rfft2(patch, size)), size)
    mean = np.fft.irfft2(f * ones, size)
    square = np.fft.irfft2(np.fft.rfft2(sheet**2, size) * ones, size)
    spread = np.maximum(square - mean**2 / patch.size, 1e-3 * patch.size * sheet.var() + 1e-9)
    out = fits / np.sqrt(spread * (patch**2).sum() + 1e-9)
    return out[: sheet.shape[0] - patch.shape[0] + 1, : sheet.shape[1] - patch.shape[1] + 1]


def _best(patch, sheet, ratios):
    found = []
    for k in ratios:
        small = shrunk(patch, k)
        if min(small.shape) >= 12 and all(a < b for a, b in zip(small.shape, sheet.shape, strict=True)):
            score = _score(small, sheet)
            row, column = np.unravel_index(score.argmax(), score.shape)
            found.append((float(score[row, column]), float(k), int(column), int(row)))
    return max(found, default=None)


def found(large, box, sheet, within, least=0.04, most=0.3):
    """The piece `box` (left, top, right, bottom) of the picture `large` looked for in the box `within` of `sheet`.
    `least`, `most`: how tall it may be there, of the height of `within`.
    Gives (how many times smaller it is there, column and row where the left top of `large` would lie, score)."""
    x0, y0, x1, y1 = (round(float(q)) for q in box)
    a, b, c, d = (round(float(q)) for q in within)
    patch = _grey(large)[max(y0, 0) : y1, max(x0, 0) : x1]
    sheet = _grey(sheet)[max(b, 0) : d, max(a, 0) : c]
    if min(patch.shape, default=0) < 12 or min(sheet.shape, default=0) < 24:
        raise ValueError("要对的那一块太小，或在图外面")
    tall = patch.shape[0] / sheet.shape[0]
    coarse = max(sheet.shape[0] / 420, 1.0)
    best = _best(patch, shrunk(sheet, coarse), coarse * np.geomspace(tall / most, tall / least, 28))
    if best is not None:  # then finely, only where it was found
        k = best[1] / coarse
        column, row = best[2] * coarse, best[3] * coarse
        room = 0.3 * patch.shape[0] / k + 2 * coarse
        x, y = (max(int(q - room), 0) for q in (column, row))
        near = sheet[y : int(row + patch.shape[0] / k + room), x : int(column + patch.shape[1] / k + room)]
        best = _best(patch, near, k * np.linspace(0.93, 1.07, 15)) or (0.0, k, 0, 0)
        best = (best[0], best[1], best[2] + x, best[3] + y)
    if best is None or best[0] < SURE:
        raise ValueError(
            f"两张图里没找到同一张脸（像 {best[0] if best else 0:.2f}，至少 {SURE}）；看看圈的范围对不对"
        )
    score, k, column, row = best
    return k, max(a, 0) + column - max(x0, 0) / k, max(b, 0) + row - max(y0, 0) / k, score
