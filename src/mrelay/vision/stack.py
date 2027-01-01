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

from . import pixels, see
from .same import shrunk

VEIL = 0.16  # an empty part of a layer is never quite empty
FULL = 0.94
STAY = 2.0  # what a move over the whole picture costs; a place that suits a layer perfectly is worth 2
NEAR = 0.17  # colours this close are the same paint, of 1
STIRS = 0.015  # of the picture: as far as a layer that was left in its place still strays
FURTHEST = 0.11  # of the picture: no model puts a part further off than this
GAIN = 0.03  # a place further off has to meet the drawn lines so much better, 1 being all of them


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


def empty(sheet):
    """Where the drawing is bare ground: outside of everything, and of the colour of the ground as well, for
    pale skin on a pale ground is easily taken for it."""
    ground = np.median(np.concatenate([sheet[0], sheet[-1], sheet[:, 0], sheet[:, -1]]), 0)
    return ~see.thing(sheet)[0] & (abs(sheet - ground).max(2) < 0.04)


def _edges(v):
    y, x = np.gradient(v)
    return np.hypot(y, x)


def _paints(rgb, solid, many=10):
    """The colours a layer is made of."""
    q = rgb[solid]
    q = q[:: max(len(q) // 3000, 1)]
    out = [np.median(q, 0)]
    far = np.linalg.norm(q - out[0], axis=1)
    while len(out) < many and far.max() > 0.1:
        out.append(q[far.argmax()])
        far = np.minimum(far, np.linalg.norm(q - out[-1], axis=1))
    return np.array(out)


def _like(rgb, paints):
    """How much every pixel has each of the colours."""
    return [np.exp(-(((rgb - c) / 0.12) ** 2).sum(2)) for c in paints]


def _smooth(n):
    for q in (2, 3, 5):
        while n % q == 0:
            n //= q
    return n == 1


class _Sheet:
    """A drawing that layers are laid over at one size."""

    def __init__(self, rgb, paper, paints):
        rows, columns = (next(m for m in range(n, 2 * n + 9) if _smooth(m)) for n in rgb.shape[:2])
        more = (0, rows - rgb.shape[0]), (0, columns - rgb.shape[1])
        rgb, paper = np.pad(rgb, (*more, (0, 0)), "edge"), np.pad(paper, more, "edge")
        self.shape = rgb.shape[:2]  # a little larger than the drawing: sizes the transform is quick with
        line = _edges(rgb.mean(2))
        self.line, self.power = np.fft.rfft2(line), np.fft.rfft2(line**2)
        self.paint = [np.fft.rfft2(q * (1 - paper) - paper) for q in _like(rgb, paints)]
        self.paints = paints
        y, x = (np.abs(np.fft.fftfreq(n)) * n for n in self.shape)
        self.far = STAY * np.hypot(y[:, None], x[None]) / max(self.shape)
        self.shut = (y[:, None] > FURTHEST * self.shape[0]) | (x[None] > FURTHEST * self.shape[1])
        few = max(STIRS * max(self.shape), 1)
        self.stirs = (y[:, None] > few) | (x[None] > few)

    def best(self, layer, near=False):
        """(score, down, right, how well the lines meet) of the shift that suits the layer best: its lines on
        drawn lines, its colours on the same colours. Much of it may be covered, so what does not fit is not
        held against it, but bare paper covers nothing. A layer that fits as well where it was stays there."""
        solid = layer[..., 3] > 0.9
        if solid.sum() < 12:
            return -1.0, 0, 0, 0.0
        turned = [np.conj(np.fft.rfft2(q * solid)) for q in _nearest(layer[..., :3], self.paints)]
        same = np.fft.irfft2(sum(a * b for a, b in zip(self.paint, turned, strict=True)), self.shape)
        line = _edges(layer[..., :3].mean(2) * layer[..., 3] + 1 - layer[..., 3]) * solid
        hit = np.fft.irfft2(self.line * np.conj(np.fft.rfft2(line)), self.shape)
        under = np.fft.irfft2(self.power * np.conj(np.fft.rfft2(solid * 1.0)), self.shape)
        meets = hit / np.sqrt(np.maximum(under, 1e-3 * under.max()) * (line**2).sum() + 1e-12)
        score = same / solid.sum() + meets - self.far
        score[self.stirs if near else self.shut] = -1
        row, column = np.unravel_index(score.argmax(), self.shape)
        down, right = ((q + n // 2) % n - n // 2 for q, n in zip((row, column), self.shape, strict=True))
        return float(score[row, column]), int(down), int(right), float(meets[row, column])


def _nearest(rgb, paints):
    near = np.stack([((rgb - c) ** 2).sum(2) for c in paints]).argmin(0)
    return [(near == k) * 1.0 for k in range(len(paints))]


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


def laid(rgba, sheet, paper=None, known=None):
    """The layer laid back over the drawing: (layer, times larger, down, right, how well its lines meet).
    `paper`: where the drawing is empty. `known`: the last four, when they were found before."""
    tall, wide = sheet.shape[:2]
    whole = tall / rgba.shape[0]
    if abs(wide / rgba.shape[1] / whole - 1) > 0.02:
        raise ValueError("这一层和原图的长宽比不一样，没法放回原位")
    if known:
        k, down, right, meets = known
        return moved(rgba, k * whole, down, right, (tall, wide)), k, down, right, meets
    paints = _paints(rgba[..., :3], rgba[..., 3] > 0.9)
    bare = empty(sheet) * 1.0 if paper is None else paper * 1.0

    def tried(small, sizes, near=False):
        """The best of these sizes, looked for in a drawing that many times smaller."""
        less = np.dstack([shrunk(sheet[..., c], small) for c in range(3)])
        drawn = _Sheet(less, shrunk(bare, small), paints)
        size = round(tall / small), round(wide / small)
        q = np.dstack([rgba[..., :3] * rgba[..., 3:], rgba[..., 3]])
        less = max(small / whole, 1.0)
        q = np.dstack([shrunk(q[..., c], less) for c in range(4)])
        q[..., :3] /= np.maximum(q[..., 3:], 1e-4)
        found = []
        for k in sizes:
            layer = moved(q, k * size[0] / q.shape[0], 0, 0, size)
            layer = np.pad(layer, ((0, drawn.shape[0] - size[0]), (0, drawn.shape[1] - size[1]), (0, 0)))
            score, down, right, meets = drawn.best(layer, near)
            found.append((score - 0.5 * abs(np.log(k)), k, down * small, right * small, meets))
        return max(found)

    # picture models of today mostly leave a part where it was; what is small or plain would suit many places
    stays = tried(max(tall / 900, 1.0), np.linspace(1 - STIRS, 1 + STIRS, 5), near=True)
    k = tried(max(tall / 320, 1.0), np.linspace(0.76, 1.16, 21))[1]
    k = tried(max(tall / 480, 1.0), k + np.linspace(-0.015, 0.015, 7))[1]
    goes = tried(max(tall / 900, 1.0), (k - 0.0025, k, k + 0.0025))
    lost = stays[0] < goes[0] / 2  # where it was, neither its lines nor its colours are in the drawing
    _, k, down, right, meets = goes if lost or goes[4] > stays[4] + GAIN else stays
    down, right = round(down), round(right)
    return moved(rgba, k * whole, down, right, (tall, wide)), k, down, right, meets


def window(picture, box, long):
    """What a box shows, beyond the border the paper goes on, so large that its longest side has `long`
    pixels."""
    left, top, right, low = box
    size = low - top, right - left
    tall, wide = picture.shape[:2]
    ground = np.median(np.concatenate([picture[0], picture[-1], picture[:, 0], picture[:, -1]]), 0)
    out = np.empty((*size, picture.shape[2]))
    out[:] = ground
    y0, x0, y1, x1 = max(top, 0), max(left, 0), min(low, tall), min(right, wide)
    if y0 >= y1 or x0 >= x1:
        raise ValueError(f"框 {list(box)} 在图外面")
    out[y0 - top : y1 - top, x0 - left : x1 - left] = picture[y0:y1, x0:x1]
    k = long / max(size)
    solid = np.dstack([out[..., :3], np.ones(size)])
    return moved(solid, k, 0, 0, tuple(round(k * n) for n in size))[..., :3]


def out_of(rgba, box, shape):
    """A layer that fills a box, on a canvas of the whole picture."""
    left, top, right, low = box
    tall, wide = low - top, right - left
    q = np.dstack([rgba[..., :3] * rgba[..., 3:], rgba[..., 3]])
    q = np.dstack([shrunk(q[..., c], rgba.shape[0] / tall) for c in range(4)])
    q[..., :3] /= np.maximum(q[..., 3:], 1e-4)
    q = q[:tall, :wide]
    out = np.zeros((*shape, 4))
    y0, x0 = max(top, 0), max(left, 0)
    y1, x1 = min(top + q.shape[0], shape[0]), min(left + q.shape[1], shape[1])
    out[y0:y1, x0:x1] = q[y0 - top : y1 - top, x0 - left : x1 - left]
    return out


def within(layer, shape):
    """The layer as far as another one reaches."""
    return np.dstack([layer[..., :3], layer[..., 3] * shape[..., 3]])


def stacked(layers, sheet, paper=None, inside=None):
    """`layers`: name -> layer laid in place, the one in front first. Puts the drawing back where it is seen.
    `inside`: name -> the layer it shows in and nowhere else, as an iris does in the white of its eye.
    Gives (name -> layer, name -> {"seen", "wrong"}, the drawing put together again, what no layer has)."""
    bare = empty(sheet) if paper is None else paper
    open_ = np.ones(sheet.shape[:2])  # how much is seen past the layers so far
    out, told, first = {}, {}, next(iter(layers), None)
    for name, q in layers.items():
        full = q[..., 3]
        a = full * layers[frame][..., 3] if (frame := (inside or {}).get(name)) else full
        seen = a * open_
        clear_ = (seen > 0.9) & (a > 0.9)
        core = pixels.shrunk(clear_, max(max(sheet.shape) // 600, 1))  # a rim is never drawn twice the same
        # how far from the drawing round here, asking only pixels that are this layer's alone
        off = _soft(np.abs(q[..., :3] - sheet).max(2) * clear_) / np.maximum(_soft(clear_ * 1.0), 1e-6)
        wrong = clear_ & ((off > NEAR) | bare)
        # the outline of what lies in front is never met to the pixel: beside it the drawing is not believed
        free = pixels.shrunk(open_ > 0.9, max(sheet.shape) // 350) if name != first else open_
        back = np.clip((_soft(a * free) - 0.8) / 0.18, 0, 1) * np.clip(1.6 - off / NEAR, 0, 1)
        # what is hidden was painted in, often a shade off: beside the drawing it takes on the drawing's shade
        few = max(max(sheet.shape) // 200, 1)
        less = np.dstack(
            [shrunk(q_, few) for q_ in (*np.moveaxis((sheet - q[..., :3]) * back[..., None], 2, 0), back)]
        )
        less = np.dstack([_soft(less[..., c], 4) for c in range(4)])
        less = less[..., :3] / np.maximum(less[..., 3:], 1e-3) * np.clip(less[..., 3:] * 4, 0, 1)
        less = np.dstack([np.pad(less, ((1, 1), (1, 1), (0, 0)), "edge"), np.ones(np.add(less.shape[:2], 2))])
        shade = moved(less, few, 0, 0, sheet.shape[:2])[..., :3]
        rgb = np.clip(q[..., :3] + shade, 0, 1) * (1 - back[..., None]) + sheet * back[..., None]
        out[name] = np.dstack([rgb, full])
        told[name] = {
            "seen": float(clear_.sum() / max((a > 0.9).sum(), 1)),
            "wrong": float((wrong & core).sum() / max(core.sum(), 1)),
            "where": wrong,
        }
        open_ = open_ * (1 - a)
    ground = np.median(np.concatenate([sheet[0], sheet[-1], sheet[:, 0], sheet[:, -1]]), 0)
    whole = np.broadcast_to(ground, sheet.shape)
    for name in reversed(out):
        a = out[name][..., 3:]
        if frame := (inside or {}).get(name):
            a = a * out[frame][..., 3:]
        whole = whole * (1 - a) + out[name][..., :3] * a
    left = (np.abs(sheet - whole).max(2) > 0.12) & (open_ > 0.5)
    return out, told, whole, left


def _soft(m, r=2):
    q = np.pad(m, r, mode="edge").cumsum(0).cumsum(1)
    q = np.pad(q, ((1, 0), (1, 0)))
    n = 2 * r + 1
    return (q[n:, n:] - q[:-n, n:] - q[n:, :-n] + q[:-n, :-n]) / n**2
