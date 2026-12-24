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


def test_recipe_variants_differ_and_keep_the_scene(run):
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.name = "Base"
    result = run("recipe.variants", name="desk_lamp", count=3, seed=2)
    assert result.ok, result.message
    sizes = {tuple(v["size"]) for v in result.outputs["variants"]}
    assert len(sizes) == 3
    assert "Base" in bpy.data.objects and "desk_lamp_2_01.Base" in bpy.data.objects


def test_dressed_character_rigs_and_moves(run):
    assert run("recipe.build", name="doll_dress").ok
    bound = run("character.rig", label="doll_dress")
    assert bound.ok, bound.message
    sleeve = bpy.data.objects["doll_dress.Sleeve.Cuff.L"]

    def lowest():
        evaluated = sleeve.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return min((evaluated.matrix_world @ v.co).z for v in evaluated.to_mesh().vertices)

    before = lowest()
    assert run("character.pose", label="doll_dress", turns='{"upper_arm.L": [0, 45, 0]}').ok
    assert lowest() < before - 0.05
    names = [o.name for o in bpy.data.objects if o.name.startswith("doll_dress.Skirt")]
    checked = run("model.subdiv_check", names=json.dumps(names))
    assert all(r["passed"] for r in checked.outputs["reports"]), checked.outputs


def test_trace_a_drawing_and_match_it(run, tmp_path, monkeypatch):
    import json

    import bpy
    import numpy as np

    from mrelay.blender import prefs

    monkeypatch.setattr(prefs, "session_root", tmp_path)
    # A disc drawn as an ink outline, 30 px in radius; the model is a sphere of that size, then a smaller one.
    y, x = np.mgrid[:100, :100]
    ring = np.exp(-((np.hypot(x - 50, y - 50) - 30) ** 2) / 2)
    rgba = np.ones((100, 100, 4), np.float32)
    rgba[..., :3] -= ring[..., None]
    image = bpy.data.images.new("sheet", 100, 100)
    image.pixels.foreach_set(rgba[::-1].ravel())
    image.filepath_raw, image.file_format = str(tmp_path / "sheet.png"), "PNG"
    image.save()
    around = [[50 + 32 * np.cos(a), 50 + 32 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 9)[:-1]]
    disc = {"view": "front", "at": around, "closed": True}
    lines = {"unit": 0.01, "ground": 90, "views": {"front": 50}, "lines": {"disc": disc}}
    result = run("character.trace", path="sheet.png", lines=json.dumps(lines))
    assert result.outputs["weak"] == []
    points = np.array(json.loads((tmp_path / "lines.json").read_text())["lines"]["disc"]["points"])
    assert abs(np.hypot(*(points - 50).T) - 30).max() < 1
    for radius, low, high in ((0.3, 0, 1), (0.25, 4, 6)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=(0, 0, 0.4))
        name = bpy.context.object.name
        got = run("character.match", names=json.dumps([name])).outputs
        assert low <= got["mean"] <= high
        assert (tmp_path / got["picture"]).is_file()


def test_pipeline_checks_publishes_and_loads(run, tmp_path, monkeypatch):
    import bpy

    from mrelay.blender import prefs

    monkeypatch.setattr(prefs, "session_root", tmp_path)
    (tmp_path / "lines.json").write_text("{}")
    run("asset.start", name="doll")
    run("asset.publish", name="doll", step="plan", file="lines.json")
    run("character.base", height=1.0)
    head = bpy.data.objects["Doll.Head"]
    head.scale.x = 2
    refused = run("asset.publish", name="doll", step="base")
    assert any("缩放" in w for w in refused.outputs["wrong"])
    assert not (tmp_path / "assets/doll/base").exists()
    head.scale.x = 1
    for step in ("base", "face"):
        result = run("asset.publish", name="doll", step=step)
        assert result.ok, result
        assert (tmp_path / result.outputs["picture"]).is_file()
    assert result.outputs["next"]["step"] == "hair"
    head.data.vertices[0].co.x += 0.01
    second = run("asset.publish", name="doll", step="base")
    assert second.outputs["compares"] and second.outputs["next"]["state"] == "recheck"
    run("asset.load", name="doll", steps='["base"]', version=1)
    assert bpy.data.objects["Doll.Head"].data.vertices[0].co.x < 0.005
    bpy.data.objects.remove(bpy.data.objects["Doll.Head"])
    assert run("asset.load", name="doll").outputs["loaded"] == {"base": 2, "face": 1}
    assert "Doll.Head" in bpy.context.view_layer.objects
