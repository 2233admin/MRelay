# SPDX-License-Identifier: GPL-3.0-only
"""Pictures for the pipeline, all without a GPU: a depth buffer in numpy, text through Blender's own font."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import blf
import bpy
import imbuf
import numpy as np

from ..character import ops as character
from ..character import trace

BATCH = 4_000_000  # pixel samples held at once


def triangles(polygons):
    """Fan out polygons: triangles, and the polygon each belongs to."""
    out, owner = [], []
    for k, f in enumerate(polygons):
        for i in range(1, len(f) - 1):
            out.append((f[0], f[i], f[i + 1]))
            owner.append(k)
    return np.array(out, int).reshape(-1, 3), np.array(owner, int)


def raster(flat, deep, tris, shape):
    """Nearest triangle and its depth per pixel. flat: points in pixels (column, row), deep: distance from the camera."""
    rows, columns = shape
    ids, near = np.full(rows * columns, -1), np.full(rows * columns, np.inf)
    p, d = flat[tris], deep[tris]
    low = np.clip(np.ceil(p.min(1) - 0.5), 0, [columns, rows]).astype(int)
    high = np.clip(np.floor(p.max(1) - 0.5) + 1, 0, [columns, rows]).astype(int)
    size = np.maximum(high - low, 0)
    many = size.prod(1)
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    use = np.flatnonzero((many > 0) & (np.abs(area) > 1e-9))
    start = 0
    total = np.cumsum(many[use])
    while start < len(use):
        base = total[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(total, base + BATCH)))
        t = use[start:stop]
        start = stop
        who = np.repeat(t, many[t])
        step = np.arange(len(who)) - np.repeat(np.cumsum(many[t]) - many[t], many[t])
        x, y = low[who, 0] + step % size[who, 0], low[who, 1] + step // size[who, 0]
        u, v = x + 0.5, y + 0.5
        w0 = ((b[who, 0] - u) * (c[who, 1] - v) - (b[who, 1] - v) * (c[who, 0] - u)) / area[who]
        w1 = ((c[who, 0] - u) * (a[who, 1] - v) - (c[who, 1] - v) * (a[who, 0] - u)) / area[who]
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        who, at = who[inside], (y * columns + x)[inside]
        far = w0[inside] * d[who, 0] + w1[inside] * d[who, 1] + w2[inside] * d[who, 2]
        order = np.lexsort((-far, at))  # the nearest one is written last
        at, who, far = at[order], who[order], far[order]
        last = np.append(at[1:] != at[:-1], True)
        at, who, far = at[last], who[last], far[last]
        closer = far < near[at]
        ids[at[closer]], near[at[closer]] = who[closer], far[closer]
    return ids.reshape(shape), np.where(np.isinf(near), 1e3, near).reshape(shape)


def view(points, polygons, camera, low, high, unit, wire):
    """One orthographic look at a box of the scene. camera: across, its sign, up, depth, looking along it."""
    across, sign, up, depth, looking = camera
    rows, columns = max(1, int((high - low)[up] / unit)), max(1, int((high - low)[across] / unit))
    middle = (low + high)[across] / 2
    flat = np.stack(
        [(points[:, across] - middle) * sign / unit + columns / 2, (high[up] - points[:, up]) / unit], 1
    )
    deep = points[:, depth] * looking / unit
    tris, owner = triangles(polygons)
    if not len(tris):
        return np.ones((rows, columns, 3))
    ids, near = raster(flat, deep - deep.min(), tris, (rows, columns))
    seen = ids >= 0
    if wire:
        face = np.where(seen, owner[ids], -1)
        pane = np.where(np.repeat(seen[..., None], 3, axis=2), 0.82, 1.0)
        line = np.zeros(ids.shape, bool)
        line[:, 1:] |= face[:, 1:] != face[:, :-1]
        line[1:] |= face[1:] != face[:-1]
        pane[line] = 0.12
        return pane
    a, b, c = points[tris].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    n *= np.where(n[:, depth] * looking > 0, -1, 1)[:, None]
    n = np.stack([n[:, across] * sign, n[:, depth] * looking, n[:, up]], 1)  # as seen from the front
    normal = np.where(seen[..., None], n[ids], 0.0)
    return trace.model_lines(np.where(seen, 0, -1), near, normal)[1]


def fit(pane, height, width=None):
    """White round a picture until it has this size."""
    rows, columns = pane.shape[:2]
    width = columns if width is None else width
    top, left = max(height - rows, 0) // 2, max(width - columns, 0) // 2
    out = np.ones((max(height, rows), max(width, columns), 3))
    out[top : top + rows, left : left + columns] = pane
    return out


def write(canvas, items):
    """Text on a picture. items: (column, row of the baseline, size, rgb, text). Changes the picture."""
    rows, columns = canvas.shape[:2]
    sheet = imbuf.new((columns, rows))
    colors = {}
    for x, y, size, rgb, text in items:
        colors.setdefault(tuple(rgb), []).append((x, y, size, text))
    with TemporaryDirectory() as folder:
        for k, (rgb, group) in enumerate(colors.items()):
            sheet = imbuf.new((columns, rows))
            with blf.bind_imbuf(0, sheet):
                blf.color(0, 1, 1, 1, 1)
                for x, y, size, text in group:
                    blf.size(0, size)
                    blf.position(0, x, rows - y, 0)
                    blf.draw_buffer(0, text)
            path = Path(folder) / f"{k}.png"
            imbuf.write(sheet, filepath=str(path))
            image = bpy.data.images.load(str(path), check_existing=False)
            try:
                cover = character._pixels(image)[..., 3:4].astype(float)
            finally:
                bpy.data.images.remove(image)
            canvas[:] = canvas * (1 - cover) + np.array(rgb) * cover
    return canvas


def load(path):
    """Rows of rgb, top first, on white."""
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        rgba = character._pixels(image).astype(float)
    finally:
        bpy.data.images.remove(image)
    return rgba[..., :3] * rgba[..., 3:4] + 1 - rgba[..., 3:4] if rgba.shape[2] > 3 else rgba[..., :3]


def crop(rgb, box):
    """Part of a picture; what lies outside is white. box: left, top, right, bottom in pixels."""
    x0, y0, x1, y1 = (int(v) for v in box)
    out = np.ones((max(y1 - y0, 1), max(x1 - x0, 1), 3))
    a, b, c, d = max(x0, 0), max(y0, 0), min(x1, rgb.shape[1]), min(y1, rgb.shape[0])
    if a < c and b < d:
        out[b - y0 : d - y0, a - x0 : c - x0] = rgb[b:d, a:c]
    return out


def scaled(rgb, rows):
    """The picture at another height, bilinear."""
    k = rows / rgb.shape[0]
    shape = max(1, round(rows)), max(1, round(rgb.shape[1] * k))
    out = rgb
    for axis in (0, 1):
        n = out.shape[axis]
        at = np.clip((np.arange(shape[axis]) + 0.5) / k - 0.5, 0, n - 1)
        lo = np.minimum(at.astype(int), max(n - 2, 0))
        t = (at - lo).reshape([-1 if i == axis else 1 for i in range(3)])
        out = np.take(out, lo, axis) * (1 - t) + np.take(out, np.minimum(lo + 1, n - 1), axis) * t
    return out


def gridded(rgb, box, longest, lines=()):
    """An enlarged piece with a pixel grid and rulers, to read coordinates off. lines: (points, closed) in pixels."""
    x0, y0, x1, y1 = box
    piece = crop(rgb, box)
    zoom = max(1.0, longest / max(piece.shape[:2]))
    big = scaled(piece, piece.shape[0] * zoom)
    zoom = big.shape[0] / piece.shape[0]
    span = max(x1 - x0, y1 - y0)
    step = next(s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if span / s <= 24)
    items = []
    for axis, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
        for v in range(-(-lo // step) * step, hi, step):
            at = min(int((v - lo) * zoom), big.shape[1 - axis] - 1)
            strong = v % (5 * step) == 0
            where = (slice(None), at) if axis == 0 else (at, slice(None))
            big[where] = big[where] * (0.45 if strong else 0.72) + np.array([0.05, 0.25, 0.6]) * (
                0.55 if strong else 0.28
            )
            if v % (2 * step) == 0:
                items.append(
                    (at + 2, 13, 12, (0.7, 0, 0), str(v))
                    if axis == 0
                    else (2, at + 12, 12, (0.7, 0, 0), str(v))
                )
    for points, closed in lines:
        spots = ((trace.dense(points, closed, 0.25 / zoom) - [x0, y0] + 0.5) * zoom).astype(int)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            x, y = spots[:, 0] + dx, spots[:, 1] + dy
            ok = (x >= 0) & (y >= 0) & (x < big.shape[1]) & (y < big.shape[0])
            big[y[ok], x[ok]] = (0.0, 0.65, 0.2)
    return write(big, items), step
