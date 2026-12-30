# SPDX-License-Identifier: GPL-3.0-only
"""Any picture taken apart: what is paper and what is the thing, and which pieces the thing is made of. No
bpy, no model to download: it goes by colour and by the lines somebody drew. Pictures are (rows, columns, 3)
from 0 to 1 as shown."""

from __future__ import annotations

import numpy as np

from . import pixels

NEAR = 0.045  # two colours nearer than this in OKLab look like one paper
_CONE = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)


def oklab(rgb):
    """Colours in a space where the same step looks equally large everywhere: (light, green to red, blue to
    yellow)."""
    c = np.clip(np.asarray(rgb, float), 0, 1)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.cbrt(c @ _CONE.T) @ _LAB.T


def _border(a, wide=2):
    return np.concatenate(
        [
            a[:wide].reshape(-1, *a.shape[2:]),
            a[-wide:].reshape(-1, *a.shape[2:]),
            a[:, :wide].reshape(-1, *a.shape[2:]),
            a[:, -wide:].reshape(-1, *a.shape[2:]),
        ]
    )


def _cells(lab, size):
    """(which cell of the colour space every pixel lies in, how many lie in each)."""
    cell = np.floor(lab / size).astype(np.int64) + 512
    _, which, many = np.unique(
        (cell[:, 0] << 20) + (cell[:, 1] << 10) + cell[:, 2], return_inverse=True, return_counts=True
    )
    return which, many


def _middle(lab):
    """The colour most of these pixels have, not their mean: a hand that reaches the border must not count."""
    which, many = _cells(lab, 0.03)
    first = lab[which == many.argmax()].mean(0)
    return lab[np.linalg.norm(lab - first, axis=1) < 0.05].mean(0)


def thing(rgb, alpha=None, paper=None, near=NEAR):
    """(where the thing is, [places of paper colour that it encloses, the largest first]).

    With transparency that says it all. Else the paper is what has the colour of the border, or `paper`, and
    hangs together with the border. What has that colour but is shut in may be a hole or the white of an eye:
    that is for whoever looks at it, so these places come back as masks of their own and still count as the
    thing."""
    if alpha is not None and alpha.min() < 0.5:
        there = np.asarray(alpha) >= 0.5
        outside = _reached(~there)
        return ~outside, [m for m in _masks(~there & ~outside)]
    lab = oklab(rgb)
    want = _middle(_border(lab)) if paper is None else oklab(np.asarray(paper, float))
    like = np.linalg.norm(lab - want, axis=2) < near
    outside = _reached(like)
    return ~outside, _masks(pixels.solid(like & ~outside))


def own_colour(rgb, share, reach=12):
    """The picture with the colour of what is behind taken out of the soft edge: a pixel that is only partly
    the thing takes the colour of the whole ones beside it, up to `reach` pixels far."""
    done = np.pad(share > 0.95, 1)
    width, done = done.shape[1], done.ravel()
    colour = np.pad(np.asarray(rgb, float), ((1, 1), (1, 1), (0, 0))).reshape(-1, 3)
    steps = np.array([-1, 1, -width, width, -width - 1, -width + 1, width - 1, width + 1])
    at = np.flatnonzero(np.pad(share > 0, 1).ravel() & ~done)
    for _ in range(reach):
        near = at[:, None] + steps
        on = done[near]
        ready = on.any(1)
        if not ready.any():
            break
        on, near = on[ready], near[ready]
        colour[at[ready]] = (colour[near] * on[..., None]).sum(1) / on.sum(1)[:, None]
        done[at[ready]] = True
        at = at[~ready]
    return colour.reshape(-1, width, 3)[1:-1, 1:-1]


def _reached(mask):
    """What of the mask hangs together with the border of the picture."""
    number, _ = pixels.labels(mask, False)
    touch = np.unique(_border(number, 1))
    return np.isin(number, touch[touch > 0])


def _masks(mask, least=16):
    out = []
    for y, x in pixels.parts(mask, least, False):
        one = np.zeros(mask.shape, bool)
        one[y, x] = True
        out.append(one)
    return out


# ---------------------------------------------------------------- pieces
def _colours(lab, apart, most):
    """The colours a picture is painted with. Light counts half: the shadow side of a thing is still that
    thing."""
    which, many = _cells(lab, apart / 2)
    mean = np.stack([np.bincount(which, lab[:, k]) for k in range(3)], 1) / many[:, None]
    left, out = many.astype(float), []
    while len(out) < most and left.max() > 0.002 * len(lab):
        near = np.linalg.norm(mean - mean[left.argmax()], axis=1) < apart
        out.append((mean[near] * many[near, None]).sum(0) / many[near].sum())
        left[near] = 0
    return np.array(out)


def pieces(rgb, there, apart=0.07, least=0.002, most=24):
    """A number for every pixel of the thing, 0 elsewhere: 1 is the largest piece. A piece hangs together and
    has one colour. Thin lines and specks belong to the piece they lie against. `apart`: how different two
    colours have to be; smaller cuts finer. `least`: the smallest piece as a share of the thing."""
    out = np.zeros(there.shape, int)
    if not there.any():
        return out
    lab = oklab(rgb) * [0.5, 1, 1]
    ink = lab[..., 0] < 0.5 * 0.35
    body = there & ~(ink & ~pixels.solid(pixels.shrunk(ink, 1)))  # drawn lines part the pieces and are none
    if not body.any():
        body = there
    colours = _colours(lab[body], apart, 40)
    flat, near = lab[there], np.zeros(there.sum(), int)
    far = np.full(len(flat), np.inf)
    for k, c in enumerate(colours):
        d = ((flat - c) ** 2).sum(1)
        near[d < far], far = k, np.minimum(far, d)
    kind = np.full(there.shape, -1)
    kind[there] = near
    kind[there & ~body] = -1
    smallest = max(least * there.sum(), 12)
    found = []
    for k in range(len(colours)):
        found += pixels.parts(pixels.solid(kind == k), smallest, False)
    found.sort(key=lambda p: -len(p[0]))
    for n, (y, x) in enumerate(found[:most], 1):
        out[y, x] = n
    if not found:
        out[there] = 1
        return out
    return _spread(out, there, lab)


def _spread(number, there, lab):
    """Pixels without a piece go to a neighbour, step by step from outside, the one whose colour is nearer
    first."""
    out = number.copy()
    mean = np.zeros((out.max() + 1, 3))
    on = out > 0
    for k in range(3):
        mean[:, k] = np.bincount(out[on], lab[on][:, k], len(mean)) / np.maximum(
            np.bincount(out[on], minlength=len(mean)), 1
        )
    wide, open_ = np.pad(out, 1), np.pad(there & ~on, 1).ravel()
    width = wide.shape[1]
    flat, colour = wide.ravel(), np.pad(lab, ((1, 1), (1, 1), (0, 0))).reshape(-1, 3)
    steps = np.array([-1, 1, -width, width])
    at = np.flatnonzero(open_)
    at = at[(flat[at[:, None] + steps] > 0).any(1)]
    while len(at):  # only the pixels along the front, not all that are left
        near = flat[at[:, None] + steps]
        off = np.where(near > 0, ((mean[near] - colour[at][:, None]) ** 2).sum(2), np.inf)
        flat[at] = near[np.arange(len(at)), off.argmin(1)]
        open_[at] = False
        beyond = (at[:, None] + steps).ravel()
        at = np.unique(beyond[open_[beyond]])
    return wide[1:-1, 1:-1]


def told(rgb, number):
    """[{"part", "share", "box": [left, top, right, bottom], "at": a point well inside, "colour",
    "beside"}]."""
    out, total = [], max((number > 0).sum(), 1)
    beside = _beside(number)
    for n in range(1, number.max() + 1):
        y, x = np.nonzero(number == n)
        if not len(y):
            continue
        top, left = y.min(), x.min()
        mine = np.pad(number[top : y.max() + 1, left : x.max() + 1] == n, 1)
        deep = pixels.distance(mine)[1:-1, 1:-1]
        r, c = np.unravel_index(deep.argmax(), deep.shape)
        colour = np.median(rgb[y, x], 0)
        out.append(
            {
                "part": n,
                "share": round(float(len(y) / total), 4),
                "box": [int(left), int(top), int(x.max()) + 1, int(y.max()) + 1],
                "at": [int(c + left), int(r + top)],
                "colour": "#" + "".join(f"{round(float(v) * 255):02x}" for v in colour),
                "beside": sorted(beside.get(n, ())),
            }
        )
    return out


def _beside(number):
    pairs = set()
    for a, b in ((number[:, :-1], number[:, 1:]), (number[:-1], number[1:])):
        on = (a != b) & (a > 0) & (b > 0)
        pairs |= set(map(tuple, np.unique(np.stack([a[on], b[on]], 1), axis=0).tolist()))
    out: dict[int, set[int]] = {}
    for a, b in pairs:
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


# ---------------------------------------------------------------- numbers
def widths(mask, many=12):
    """How wide the shape is at even heights, as a pair of callipers has it: [{"at": 0 top .. 1 bottom, "y",
    "spans": [[left, right], ..]}] in pixels. Two spans in one row are two arms, legs or the two sides of a
    handle."""
    y = np.flatnonzero(mask.any(1))
    top, tall = y[0], y[-1] + 1 - y[0]
    out = []
    for k in range(many):
        at = (k + 0.5) / many
        row = mask[min(int(top + at * tall), y[-1])]
        turn = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        out.append({"at": round(at, 3), "y": int(top + at * tall), "spans": turn.reshape(-1, 2).tolist()})
    return out


def even(mask):
    """0..1: how much the shape is its own mirror image left to right, round the best upright line, and that
    line's x."""
    y, x = np.nonzero(mask)
    left, right = x.min(), x.max() + 1
    m = mask[y.min() : y.max() + 1]
    best = (0.0, (left + right) / 2)
    middle = left + right
    for twice in range(int(middle - 0.1 * (right - left)), int(middle + 0.1 * (right - left)) + 1):
        mirrored = twice - 1 - np.arange(m.shape[1])
        ok = (mirrored >= 0) & (mirrored < m.shape[1])
        other = np.zeros_like(m)
        other[:, ok] = m[:, mirrored[ok]]
        share = (m & other).sum() / (m | other).sum()
        best = max(best, (float(share), twice / 2), key=lambda b: (round(b[0], 6), -abs(b[1] * 2 - middle)))
    return best
