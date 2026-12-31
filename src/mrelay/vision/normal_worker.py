# SPDX-License-Identifier: GPL-3.0-only
"""Runs the normal model in a Python of its own, on the graphics card where there is one:

    python normal_worker.py model.onnx in.npz out.npz

`in.npz` holds pictures (rows, columns, 3) from 0 to 1, `out.npz` gets under the same names which way every
pixel faces: right, up, towards the viewer. Needs nothing but numpy and onnxruntime."""

import sys

import numpy as np
from depth_worker import resized, work

SIDE = 512  # the only size it takes


def _whole(run, rgb):
    """A square picture seen once; it wants blue first."""
    x = resized(rgb, SIDE, SIDE)[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32)
    out = run.run(None, {run.get_inputs()[0].name: np.ascontiguousarray(x)})[0]
    return resized(out[0].transpose(1, 2, 0).astype(float), *rgb.shape[:2])


def _starts(size, tile):
    return (
        np.unique(np.linspace(0, size - tile, int(np.ceil(size / tile * 1.4))).astype(int))
        if size > tile
        else [0]
    )


def face(run, rgb):
    """Once from afar for the lie of the whole and once from near for what is small; near counts more, and
    most in the middle of every tile."""
    tall, wide = rgb.shape[:2]
    side = max(tall, wide)
    top, left = (side - tall) // 2, (side - wide) // 2
    square = np.ones((side, side, 3))
    square[top : top + tall, left : left + wide] = rgb
    total = 0.15 * _whole(run, square)
    count = np.full((side, side, 1), 0.15)
    tile = max(int(side * 0.6), min(side, SIDE))
    if tile < side:
        edge = np.hanning(tile + 2)[1:-1]
        soft = (edge[:, None] * edge)[..., None] + 1e-3
        for y in _starts(side, tile):
            for x in _starts(side, tile):
                part = square[y : y + tile, x : x + tile]
                if (part.min(2) < 0.93).mean() < 0.03:
                    continue
                total[y : y + tile, x : x + tile] += _whole(run, part) * soft
                count[y : y + tile, x : x + tile] += soft
    n = (total / count)[top : top + tall, left : left + wide]
    return n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-9)


if __name__ == "__main__":
    sys.stderr = sys.stdout  # whoever started this reads one of them only
    work(face, *sys.argv[1:4])
