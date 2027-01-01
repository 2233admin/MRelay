# SPDX-License-Identifier: GPL-3.0-only
"""What a user of the head tools meets besides the numbers: eyes from before are known by their place."""

import bpy
import numpy as np

from mrelay.asset import eyes_ops, walk

AT = {"chin": 1.40, "eye": [0.035, -0.08, 1.48], "ear": [0.08, 0.0, 1.47]}


def lump(name, centre, size, part):
    mesh = bpy.data.meshes.new(name)
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    mesh.from_pydata((np.c_[np.cos(a), 0 * a, np.sin(a)] * size + centre).tolist(), [], [list(range(12))])
    obj = bpy.data.objects.new(name, mesh)
    obj[walk.PART] = part
    bpy.context.scene.collection.objects.link(obj)
    return obj


def test_an_old_eyeball_reported_as_head_is_known_by_its_place():
    made = {
        "ball": lump("ball", (0.035, -0.08, 1.48), 0.014, "head"),
        "brow": lump("brow", (0.035, -0.09, 1.515), 0.004, "head"),
        "teeth": lump("teeth", (0.0, -0.07, 1.43), 0.01, "head"),
        "face": lump("face", (0.0, -0.05, 1.48), 0.1, "head"),
    }
    try:
        bpy.context.view_layer.update()
        assert [n for n, o in made.items() if eyes_ops._old_eye(o, AT)] == ["ball"]
    finally:
        for obj in made.values():
            walk._drop(obj)
