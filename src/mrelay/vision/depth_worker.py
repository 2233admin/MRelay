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


def sessions(model):
    """The model on the graphics card, and then on the processor: a card that is missing, full or too old
    says so only when it is asked."""
    import onnxruntime

    have, cpu = onnxruntime.get_available_providers(), "CPUExecutionProvider"
    for card in ("CUDAExecutionProvider", "DmlExecutionProvider", cpu):
        if card not in have:
            continue
        told = onnxruntime.SessionOptions()
        told.log_severity_level = 3  # errors only
        told.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 4) // 2))  # Blender goes on beside it
        if card == "DmlExecutionProvider":  # it takes neither of the usual ones
            told.enable_mem_pattern = False
            told.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        # the last step of tuning costs more time than it saves on a few pictures
        told.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        try:
            yield onnxruntime.InferenceSession(model, told, providers=list(dict.fromkeys([card, cpu])))
        except Exception as error:
            if card == cpu:
                raise
            print(card, "failed:", repr(error)[:300])


def work(look, model, given, made):
    """`look(session, picture)` for every picture, on the first device that gets through all of them."""
    with np.load(given) as told:
        pictures = {k: told[k] for k in told.files}
    last = None
    for run in sessions(model):
        try:
            out = {k: look(run, p).astype(np.float32) for k, p in pictures.items()}
        except Exception as error:
            last = error
            print(run.get_providers()[0], "failed:", repr(error)[:300])
            continue
        if all(np.isfinite(a).all() for a in out.values()):
            np.savez(made, **out)
            return
        last = ValueError("the model gave numbers that are none")
    raise last


if __name__ == "__main__":
    sys.stderr = sys.stdout  # whoever started this reads one of them only
    work(guess, *sys.argv[1:4])
