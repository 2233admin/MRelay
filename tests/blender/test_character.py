import json
import sys
from pathlib import Path

import bpy
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "research" / "q-face"))
import hair as guides


@pytest.fixture
def run(tmp_path):
    from mrelay.core.ops import REGISTRY

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    return lambda op, **args: REGISTRY.invoke(op, args, bpy.context, actor="human", log_path=tmp_path / "log")


def test_doll_base_subdivides(run):
    assert run("character.base", height=1.0).ok
    body = bpy.data.objects["Doll.Body"]
    assert body.dimensions.z == pytest.approx(4.72 / 6.84, abs=0.01)
    result = run("model.subdiv_check", names='["Doll.Body"]')
    assert result.outputs["reports"][0]["passed"]


def test_hair_lines_then_one_mesh(run):
    middle = json.dumps(guides.pieces()["Hair.Middle"])
    common = {"name": "Hair.Middle", "piece": middle, "center": json.dumps(guides.CENTER)}
    assert run("character.hair", stage="lines", **common).ok
    assert "Hair.Middle" not in bpy.data.objects
    result = run("character.hair", **common)
    assert result.ok, result.message
    assert result.outputs["line_error"]["mean"] < 0.01
    report = run("model.subdiv_check", names='["Hair.Middle"]').outputs["reports"][0]
    assert report["passed"] and report["quads"] == 1.0


def test_builtin_find_and_run(run):
    assert run("builtin.find", query="bevel").ok
    steps = [
        {"op": "mesh.primitive_cube_add", "args": {"size": 1}},
        {"modifier": "BEVEL", "on": "Cube", "set": {"width": 0.1}},
    ]
    result = run("builtin.run", steps=json.dumps(steps))
    assert result.ok, result.message
