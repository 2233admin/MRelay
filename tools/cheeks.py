# SPDX-License-Identifier: GPL-3.0-only
"""Makes src/mrelay/asset/cheeks.npz, what `asset.fill` knows of good cheeks, out of the eight
standard heads that ship here. Run with a Python that has bpy: python tools/cheeks.py"""

import sys
from pathlib import Path

import bpy
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from mrelay.asset import fill  # noqa: E402

# how high the eyes stand above the chin, in parts of 2.6 to the top of the face, read off pictures of each
EYES = {
    "boy": 1.29,
    "girl": 1.1,
    "kid": 0.88,
    "lad": 1.40,
    "lady": 1.29,
    "maid": 1.175,
    "male": 1.45,
    "miss": 1.22,
}


def head(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    file = SRC / "mrelay/character/assets/figures" / f"{name}.blend"
    with bpy.data.libraries.load(str(file)) as (source, target):
        target.objects = [n for n in source.objects if n.endswith(".Face")]
    obj = target.objects[0]
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    obj.data.calc_loop_triangles()
    p = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    tris = np.array([t.vertices for t in obj.data.loop_triangles])
    low, high = p[:, 2].min(), p[:, 2].max()
    p = (p - [0, 0, low]) / (EYES[name] * (high - low) / 2.6)
    ear = p[np.argmax(np.abs(p[:, 0]) * (p[:, 2] > 0.5)), 1]
    return (p - [0, ear, 0])[tris]


if __name__ == "__main__":
    charts = np.array([fill.chart(head(name)) for name in EYES], np.float32)
    np.savez_compressed(fill.SAMPLES, cheeks=charts)
    print(fill.SAMPLES, charts.shape, fill.SAMPLES.stat().st_size)
