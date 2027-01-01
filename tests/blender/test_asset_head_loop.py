# SPDX-License-Identifier: GPL-3.0-only
"""What a user of the head tools meets besides the numbers: eyes from before are known by their place."""

import bpy
import numpy as np
import pytest

from mrelay.asset import around_ops, eyes_ops, walk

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


def test_a_cheek_hurt_on_one_side_is_made_from_the_other_and_twice_is_refused(monkeypatch, tmp_path):
    n, m = 32, 16
    a, b = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.linspace(-1.35, 1.35, m), indexing="ij")
    good = np.stack([np.cos(b) * np.sin(a), -1.1 * np.cos(b) * np.cos(a), 1.2 * np.sin(b) + 1.2], -1)
    good = good.reshape(-1, 3) * 0.08 + [0, 0, 1.40]
    faces = [
        (i * m + j, (i + 1) % n * m + j, (i + 1) % n * m + j + 1, i * m + j + 1)
        for i in range(n)
        for j in range(m - 1)
    ]
    x, z = good[:, 0] / 0.08, (good[:, 2] - 1.40) / 0.08
    hurt = good.copy()
    hurt[:, 0] -= 0.01 * np.exp(-(((x - 0.7) / 0.3) ** 2) - ((z - 0.8) / 0.3) ** 2)
    mesh = bpy.data.meshes.new("hurt")
    mesh.from_pydata(hurt.tolist(), [], faces)
    obj = bpy.data.objects.new("hurt", mesh)
    obj.location = (0, 0, 0.5)
    mesh.vertices.foreach_set("co", (hurt - [0, 0, 0.5]).astype(np.float32).ravel())
    bpy.context.scene.collection.objects.link(obj)
    monkeypatch.setattr(around_ops, "_head", lambda name: (tmp_path, [obj], obj.name, AT))
    monkeypatch.setattr(around_ops.wires_ops, "views_of", lambda home: (None, {}))
    try:
        bpy.context.view_layer.update()
        done = around_ops._mend(bpy.context, {"name": "x", "bad": "看数"})
        assert done.outputs["bad"] == "左"
        made = np.array([obj.matrix_world @ v.co for v in mesh.vertices])
        assert np.abs(made - good).max() < 0.0006  # the dent was 0.01 deep
        with pytest.raises(ValueError, match="本来就一样"):
            around_ops._mend(bpy.context, {"name": "x", "bad": "看数"})
        obj.modifiers.new("Mirror", "MIRROR")
        with pytest.raises(ValueError, match="镜像修改器"):
            around_ops._mend(bpy.context, {"name": "x", "bad": "看数"})
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
