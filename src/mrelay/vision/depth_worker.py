# SPDX-License-Identifier: GPL-3.0-only
"""Depth out of single pictures by Depth Anything V2 (Apache-2.0), in a process of its own without a window:

    python depth_worker.py model.onnx in.npz out.npz

`in.npz` holds pictures (rows, columns, 3) from 0 to 1, `out.npz` gets under the same names how near every
pixel is; larger is nearer, each picture in a scale of its own. Needs nothing but numpy and onnxruntime."""

import os
import sys

import numpy as np

SIZES = (392, 518, 686)  # several sizes and both ways round: their mean is steadier than one look
MEAN, SPREAD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def _axis(have, want):
    """Weights (want, have) that bring a line of pixels to another length; making it smaller takes the
    mean."""
    wide = max(have / want, 1.0)
    at = (np.arange(want) + 0.5) * have / want - 0.5
    w = np.maximum(1 - np.abs(np.arange(have)[None] - at[:, None]) / wide, 0)
    return w / w.sum(1, keepdims=True)


def resized(p, tall, wide):
    p = np.tensordot(_axis(p.shape[0], tall), p, (1, 0))
    return np.moveaxis(np.tensordot(_axis(p.shape[1], wide), p, (1, 1)), 0, 1)


def guess(run, rgb):
    tall, wide = rgb.shape[:2]
    out = []
    for side in SIZES:
        k = side / min(tall, wide)
        a, b = (max(14, round(v * k / 14) * 14) for v in (tall, wide))
        x = ((resized(rgb, a, b) - MEAN) / SPREAD).transpose(2, 0, 1)[None].astype(np.float32)
        ways = np.concatenate([x, x[..., ::-1]])
        both = run.run(None, {run.get_inputs()[0].name: ways})[0].reshape(2, *x.shape[2:])
        for way, y in zip((1, -1), both, strict=True):
            y = resized(y[:, ::way, None].astype(float), tall, wide)[..., 0]
            middle = np.median(y)
            out.append((y - middle) / (np.abs(y - middle).mean() + 1e-9))
    return np.mean(out, 0)


def main(model, given, made):
    import onnxruntime

    told = onnxruntime.SessionOptions()
    told.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 4) // 2))  # Blender goes on beside it
    have = onnxruntime.get_available_providers()
    use = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in have]
    run = onnxruntime.InferenceSession(model, told, providers=use)
    with np.load(given) as pictures:
        np.savez(made, **{k: guess(run, pictures[k]).astype(np.float32) for k in pictures.files})


if __name__ == "__main__":
    sys.stderr = sys.stdout  # whoever started this reads one of them only
    main(*sys.argv[1:4])
