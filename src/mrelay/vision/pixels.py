# SPDX-License-Identifier: GPL-3.0-only
"""What is done to masks everywhere: connected parts, growing, distances, outlines. One copy for the whole
add-on.

Every function works with numpy alone. Where OpenCV is there it does the same work faster, and the tests hold
both against each other, so nobody has to ask which one ran."""

from __future__ import annotations

import math

import numpy as np

_cv = False  # not looked for yet


def cv():
    """OpenCV, or None. It is not shipped: `vision.kit` fetches it, or the Python this runs in has it."""
    global _cv
    if _cv is False:
        try:
            import cv2 as _cv
        except ImportError:
            _cv = None
    return _cv


# ---------------------------------------------------------------- connected parts
def labels(mask, corners=False):
    """(a number for every pixel, 0 where the mask is not; how many parts). `corners`: pixels that only touch
    at a corner hang together too."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        return np.zeros(mask.shape, np.int32), 0
    if cv2 := cv():
        count, out = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8 if corners else 4)
        return out, count - 1
    height, width = mask.shape
    wide = width + 1  # a closed column at the end keeps the rows apart in one long line
    line = np.zeros((height, wide), np.int8)
    line[:, :width] = mask
    turn = np.diff(line.ravel(), prepend=0)
    start, end = np.flatnonzero(turn == 1), np.flatnonzero(turn == -1)
    reach = 1 if corners else 0
    first = np.searchsorted(
        end, start + wide - reach, side="right"
    )  # the runs of the next row that touch this one
    many = np.maximum(np.searchsorted(start, end + wide + reach, side="left") - first, 0)
    above = np.repeat(np.arange(len(start)), many)
    below = first[above] + np.arange(len(above)) - np.repeat(np.cumsum(many) - many, many)
    root = np.arange(len(start))
    while True:
        a, b = root[above], root[below]
        if (a == b).all():
            break
        np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
        while not np.array_equal(up := root[root], root):
            root = up
    known, number = np.unique(root, return_inverse=True)
    out = np.zeros(height * wide, np.int32)
    size = end - start
    at = np.repeat(start - (np.cumsum(size) - size), size) + np.arange(size.sum())
    out[at] = np.repeat(number + 1, size)
    return out.reshape(height, wide)[:, :width], len(known)


def parts(mask, least=1, corners=False):
    """The connected parts of a mask with at least that many pixels, the largest first, each as (rows,
    columns)."""
    number, count = labels(mask, corners)
    at = np.flatnonzero(number)
    order = np.argsort(number.ravel()[at], kind="stable")
    each = np.split(at[order], np.cumsum(np.bincount(number.ravel()[at], minlength=count + 1)[1:])[:-1])
    each = [e for e in each if len(e) >= max(least, 1)]
    return [np.divmod(e, number.shape[1]) for e in sorted(each, key=lambda e: -len(e))]


# ---------------------------------------------------------------- growing and shrinking
def grown(mask, reach):
    """The mask and all within `reach` pixels of it, measured round, not square."""
    mask = np.asarray(mask, bool)
    far = math.floor(reach)
    if far < 1 or not mask.any():
        return mask.copy()
    if cv2 := cv():
        y, x = np.mgrid[-far : far + 1, -far : far + 1]
        disc = (y * y + x * x <= reach * reach).astype(np.uint8)
        return cv2.dilate(mask.astype(np.uint8), disc, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    height, width = mask.shape
    out, row, half = np.zeros_like(mask), mask.copy(), 0
    for dy in range(far, -1, -1):  # the disc row by row, from its short ends to its middle
        while half < min(math.floor(math.sqrt(reach * reach - dy * dy)), width - 1):
            half += 1
            row[:, half:] |= mask[:, :-half]
            row[:, :-half] |= mask[:, half:]
        if dy < height:
            out[dy:] |= row[: height - dy]
            out[: height - dy] |= row[dy:]
    return out


def shrunk(mask, reach):
    """What is left of the mask when `reach` pixels are taken off its edge. The border of the picture takes
    nothing."""
    return ~grown(~np.asarray(mask, bool), reach)


def solid(mask):
    """The mask without what is only two pixels wide: outlines are never drawn exactly where the edge is."""
    m = np.pad(np.asarray(mask, bool), 1)
    return grown(shrunk(m, 1), 1)[1:-1, 1:-1]


def distance(mask, most=None):
    """How far every pixel of the mask is from the nearest one outside it, in pixels; 0 outside. Without
    anything outside it is infinite. Whoever does not care about what is farther than `most` says so: it is
    cut there, and without OpenCV that is many times faster."""
    mask = np.asarray(mask, bool)
    if mask.all():
        return np.full(mask.shape, np.inf if most is None else float(most))
    if cv2 := cv():
        out = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).astype(float)
        return out if most is None else np.minimum(out, most)
    height, width = mask.shape
    row = np.arange(height)[:, None]
    none = height + width
    end = none if most is None else min(int(np.ceil(most)), none)
    last = np.maximum.accumulate(np.where(mask, -none, row), 0)
    following = np.minimum.accumulate(np.where(mask, height + none, row)[::-1], 0)[::-1]
    up = np.minimum(np.minimum(row - last, following - row), end).astype(np.int64) ** 2
    out = up.copy()
    for dx in range(1, min(width, end + 1)):
        rows = np.flatnonzero(out.max(1) > dx * dx)  # the rest cannot get any nearer
        if not len(rows):
            break
        some, high = out[rows], up[rows] + dx * dx
        np.minimum(some[:, dx:], high[:, :-dx], out=some[:, dx:])
        np.minimum(some[:, :-dx], high[:, dx:], out=some[:, :-dx])
        out[rows] = some
    return np.sqrt(out) if most is None else np.minimum(np.sqrt(out), most)


# ---------------------------------------------------------------- outlines
def outlines(mask):
    """Every closed edge of the mask, the longest first, as points [x, y] on the corners of the pixels: the
    area inside is exactly the number of pixels. The outside runs with the mask on its right in a picture
    whose y points down (area > 0), holes the other way round (area < 0)."""
    m = np.pad(np.asarray(mask, bool), 1)
    wide = m.shape[1] + 1
    here = m[1:-1, 1:-1]
    follow: dict[int, list[int]] = {}
    # One step per side of a pixel that has nothing beyond it, from corner to corner, clockwise round the
    # pixel.
    for beyond, a, b in (
        (m[:-2, 1:-1], (0, 0), (0, 1)),
        (m[1:-1, 2:], (0, 1), (1, 1)),
        (m[2:, 1:-1], (1, 1), (1, 0)),
        (m[1:-1, :-2], (1, 0), (0, 0)),
    ):
        y, x = np.nonzero(here & ~beyond)
        for s, e in zip(
            ((y + a[0]) * wide + x + a[1]).tolist(), ((y + b[0]) * wide + x + b[1]).tolist(), strict=True
        ):
            follow.setdefault(s, []).append(e)
    right = {1: wide, wide: -1, -1: -wide, -wide: 1}
    out = []
    while follow:
        begin = at = next(iter(follow))
        way, loop = 0, []
        while at in follow:
            ends = follow[at]
            # Where two pixels touch at a corner the line turns right and stays on its own pixel.
            turn = at + right[way] if way else ends[0]
            if at == begin and way and turn not in ends:
                break
            to = ends.pop(ends.index(turn) if turn in ends else 0)
            if not ends:
                del follow[at]
            loop.append(at)
            way, at = to - at, to
        y, x = np.divmod(np.array(loop), wide)
        out.append(np.stack([x, y], 1).astype(float))
    return sorted(out, key=lambda p: -len(p))


def area(line):
    """The area inside a closed line of points, with its sign."""
    x, y = np.asarray(line, float).T
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


def simple(line, off, closed=True):
    """The line with as few of its own points as keep it within `off` (Douglas and Peucker)."""
    p = np.asarray(line, float)
    if len(p) < 3:
        return p
    if closed:  # begin where the shape is farthest out, so that the seam falls on a corner
        p = np.roll(p, -int(np.argmax(((p - p.mean(0)) ** 2).sum(1))), 0)
        p = np.concatenate([p, p[:1]])
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    todo = [(0, len(p) - 1)]
    if closed:
        middle = int(np.argmax(((p - p[0]) ** 2).sum(1)))
        keep[middle] = True
        todo = [(0, middle), (middle, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        way, q = p[b] - p[a], p[a + 1 : b] - p[a]
        size = way @ way
        share = np.clip(q @ way / size, 0, 1) if size > 0 else np.zeros(len(q))
        far = ((q - share[:, None] * way) ** 2).sum(1)
        k = int(far.argmax())
        if far[k] > off * off:
            keep[a + 1 + k] = True
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return p[keep][: -1 if closed else None]
