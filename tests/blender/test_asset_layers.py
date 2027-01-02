# SPDX-License-Identifier: GPL-3.0-only
import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402


def points(obj):
    got = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    return np.array([v.co[:] for v in got.vertices])


def test_an_edit_in_the_middle_is_changed_and_the_part_comes_back(tmp_path, monkeypatch):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=32, size=0.4)
    obj = bpy.context.object
    obj.name = "lock"
    obj.location, obj.rotation_euler = (0.1, 0.2, 0.3), (1.2, 0, 0.4)
    bpy.context.view_layer.update()
    monkeypatch.setattr(prefs, "project_file", lambda name: tmp_path / name)
    run = REGISTRY.get("asset.timeline").run
    was = points(obj)

    def play(edits):
        (tmp_path / "t.json").write_text(json.dumps(edits), encoding="utf-8")
        return run(bpy.context, {"part": "lock", "layer": 0, "turn": 0.0, "path": "t.json"})

    edits = [
        {"layer": 0, "turn": 0, "move": {"0": [0.02, 0, 0]}, "why": "wrong"},
        {"layer": 1, "move": {"3": [0, 0, 0.01]}, "why": "fine"},
    ]
    got = play(edits)
    assert got.outputs["edits"][0]["farthest"] == pytest.approx(0.02, rel=0.05)
    assert [k.name[:5] for k in obj.data.shape_keys.key_blocks[1:]] == ["时间线 1", "时间线 2"]
    both = points(obj)
    assert np.abs(both - was).max() > 0.01

    play([dict(edits[0], off=True), edits[1]])
    assert np.linalg.norm(points(obj) - was, axis=1).max() == pytest.approx(0.01, rel=0.1)
    play([])
    assert points(obj) == pytest.approx(was, abs=1e-6)
