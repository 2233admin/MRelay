# SPDX-License-Identifier: GPL-3.0-only
"""Transparent layers of a character, as picture models give them today, made fit to work with.

A model asked to keep one part and remove the rest gives a real alpha channel, but three things are wrong with
every such layer. The empty part carries a thin veil. The part comes back a little larger or shifted. And what
was seen in the drawing has been drawn anew. So the veil is cleared, the layer is laid back where it was, and
wherever nothing lies in front of it the drawing itself is put back: only what was hidden stays invented.

The order of work follows live2d-forge (pengx17, MIT) and what LangCore (Misakago) found out about shifts; the
code is ours. numpy only."""

from __future__ import annotations

import numpy as np

from .same import shrunk

VEIL = 0.16  # an empty part of a layer is never quite empty
FULL = 0.94
NEAR = 0.17  # colours this close are the same paint, of 1


def clear(rgba):
    """The layer with its veil gone, colours 0 to 1 and unspoilt at soft edges."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("没有透明通道。让出图模型给真的透明底，别用画上去的棋盘格")
    a = rgba[..., 3]
    if (a > VEIL).mean() > 0.97:
        raise ValueError("整张都不透明，不是拆出来的层")
    if not (a > 0.5).any():
        raise ValueError("整张都是空的")
    out = rgba.copy()
    out[..., 3] = np.clip((a - VEIL) / (FULL - VEIL), 0, 1)
    return out


def _edges(v):
    y, x = np.gradient(v)
    return np.hypot(y, x)


def _drift(line, there, sheet):
    """How well the lines of a layer meet those of the drawing for every shift, and the best shift."""
    size = sheet.shape
    f = np.fft.rfft2(sheet, size)
    hit = np.fft.irfft2(f * np.conj(np.fft.rfft2(line, size)), size)
    under = np.fft.irfft2(np.fft.rfft2(sheet**2, size) * np.conj(np.fft.rfft2(there, size)), size)
    score = hit / np.sqrt(np.maximum(under, 1e-3 * under.max()) * (line**2).sum() + 1e-12)
    room = max(size) // 8
    score[room : size[0] - room] = -1
    score[:, room : size[1] - room] = -1
    row, column = np.unravel_index(score.argmax(), size)
    return (
        float(score[row, column]),
        int((row + size[0] // 2) % size[0] - size[0] // 2),
        int((column + size[1] // 2) % size[1] - size[1] // 2),
    )


def moved(rgba, k, down, right, shape):
    """The layer made `k` times as large about the middle and shifted, on a canvas of `shape`."""
    tall, wide = rgba.shape[:2]
    y = (np.arange(shape[0]) - down - shape[0] / 2 + 0.5) / k + tall / 2 - 0.5
    x = (np.arange(shape[1]) - right - shape[1] / 2 + 0.5) / k + wide / 2 - 0.5
    inside = ((y > -0.5) & (y < tall - 0.5))[:, None] & ((x > -0.5) & (x < wide - 0.5))[None]
    y, x = np.clip(y, 0, tall - 1), np.clip(x, 0, wide - 1)
    i, j = np.minimum(y.astype(int), tall - 2), np.minimum(x.astype(int), wide - 2)
    v, u = (y - i)[:, None, None], (x - j)[None, :, None]
    q = np.dstack([rgba[..., :3] * rgba[..., 3:], rgba[..., 3]])
    q = (q[i][:, j] * (1 - v) + q[i + 1][:, j] * v) * (1 - u) + (
        q[i][:, j + 1] * (1 - v) + q[i + 1][:, j + 1] * v
    ) * u
    q = q * inside[..., None]
    return np.dstack([q[..., :3] / np.maximum(q[..., 3:], 1e-4), q[..., 3]])


def laid(rgba, sheet):
    """The layer laid back over the drawing: (layer, times larger, down, right, how well its lines meet)."""
    tall, wide = sheet.shape[:2]
    whole = tall / rgba.shape[0]
    if abs(wide / rgba.shape[1] / whole - 1) > 0.02:
        raise ValueError("这一层和原图的长宽比不一样，没法放回原位")
    small = max(tall / 360, 1.0)
    grey = _edges(shrunk(sheet.mean(2), small))
    shape = grey.shape

    def at(k, sheet_, shape_):
        q = moved(rgba, k, 0, 0, shape_)
        solid = q[..., 3] > 0.9
        line = _edges(q[..., :3].mean(2) * q[..., 3] + 1 - q[..., 3]) * solid
        return (*_drift(line, solid.astype(float), sheet_), k)

    def paper(k):
        return max(at(q * whole / small, grey, shape) for q in k)

    best = paper(np.linspace(0.9, 1.1, 21))
    best = paper(best[3] * small / whole + np.linspace(-0.008, 0.008, 9))
    fine = max(tall / 900, 1.0)
    large = _edges(shrunk(sheet.mean(2), fine))
    k = best[3] * small / fine
    best = max(at(k * q, large, large.shape) for q in (0.997, 1.0, 1.003))
    score, down, right, k = best
    k, down, right = k * fine, round(down * fine), round(right * fine)
    return moved(rgba, k, down, right, (tall, wide)), k / whole, down, right, score


def stacked(layers, sheet):
    """`layers`: name -> layer laid in place, the one in front first. Puts the drawing back where it is seen.
    Gives (name -> layer, name -> {"seen", "wrong"}, the drawing put together again, what no layer has)."""
    open_ = np.ones(sheet.shape[:2])  # how much is seen past the layers so far
    out, told = {}, {}
    for name, q in layers.items():
        a = q[..., 3]
        seen = a * open_
        clear_ = (seen > 0.9) & (a > 0.9)
        # how far from the drawing round here, asking only pixels that are this layer's alone
        off = _soft(np.abs(q[..., :3] - sheet).max(2) * clear_) / np.maximum(_soft(clear_ * 1.0), 1e-6)
        wrong = clear_ & (off > NEAR)
        back = np.clip((_soft(seen) - 0.8) / 0.18, 0, 1) * np.clip(1.6 - off / NEAR, 0, 1)
        rgb = q[..., :3] * (1 - back[..., None]) + sheet * back[..., None]
        out[name] = np.dstack([rgb, a])
        told[name] = {
            "seen": float(clear_.sum() / max((a > 0.9).sum(), 1)),
            "wrong": float(wrong.sum() / max(clear_.sum(), 1)),
            "where": wrong,
        }
        open_ = open_ * (1 - a)
    ground = np.median(np.concatenate([sheet[0], sheet[-1], sheet[:, 0], sheet[:, -1]]), 0)
    whole = np.broadcast_to(ground, sheet.shape)
    for name in reversed(out):
        a = out[name][..., 3:]
        whole = whole * (1 - a) + out[name][..., :3] * a
    left = (np.abs(sheet - whole).max(2) > 0.12) & (open_ > 0.5)
    return out, told, whole, left


def _soft(m, r=2):
    q = np.pad(m, r, mode="edge").cumsum(0).cumsum(1)
    q = np.pad(q, ((1, 0), (1, 0)))
    n = 2 * r + 1
    return (q[n:, n:] - q[:-n, n:] - q[n:, :-n] + q[:-n, :-n]) / n**2
