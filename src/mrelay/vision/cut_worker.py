# SPDX-License-Identifier: GPL-3.0-only
"""The main thing of a picture cut out by BiRefNet Lite (MIT), in a process of its own without a window:

    python cut_worker.py model.onnx in.npz out.npz

`in.npz` holds pictures (rows, columns, 3) from 0 to 1, `out.npz` gets under the same names how much every
pixel belongs to the thing, 0 to 1. Needs nothing but numpy and onnxruntime."""

import sys

import numpy as np
from depth_worker import MEAN, SPREAD, resized, work

SIDE = 1024  # the only size it takes


def cut(run, rgb):
    tall, wide = rgb.shape[:2]
    x = (resized(rgb, SIDE, SIDE) - MEAN) / SPREAD
    out = run.run(None, {run.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0]
    share = 1 / (1 + np.exp(-np.clip(out.reshape(SIDE, SIDE, 1).astype(float), -50, 50)))
    return resized(share, tall, wide)[..., 0]


if __name__ == "__main__":
    sys.stderr = sys.stdout  # whoever started this reads one of them only
    work(cut, *sys.argv[1:4])
