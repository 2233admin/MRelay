import json
import sys
from itertools import pairwise
from pathlib import Path

import bpy
import pytest
from mathutils import Matrix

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


def test_hair_form_then_cut_then_subdivision(run):
    middle = json.dumps(guides.pieces()["Hair.Middle"])
    common = {"name": "Hair.Middle", "piece": middle, "center": json.dumps(guides.CENTER)}
    assert run("character.hair", stage="lines", **common).ok
    assert "Hair.Middle" not in bpy.data.objects
    faces = {}
    for stage in ("form", "cut", "mesh"):
        result = run("character.hair", stage=stage, **common)
        assert result.ok, result.message
        faces[stage] = result.outputs["faces"]
        piece = bpy.data.objects["Hair.Middle"]
        assert bool(piece.modifiers) == (stage == "mesh")  # the form is judged without subdivision
    assert faces["form"] < faces["cut"] == faces["mesh"]
    assert result.outputs["line_error"]["mean"] < 0.01
    report = run("model.subdiv_check", names='["Hair.Middle"]').outputs["reports"][0]
    assert report["passed"] and report["quads"] == 1.0


def test_the_form_can_be_shown_before_it_is_subdivided(run):
    from mrelay.asset import logic
    from mrelay.asset import ops as asset

    pieces = guides.pieces()
    common = {"center": json.dumps(guides.CENTER), "stage": "form"}
    assert run("character.hair", name="Hair.Back", piece=json.dumps(pieces["Hair.Back"]), **common).ok
    made, step = [bpy.data.objects["Hair.Back"]], logic.step("character", "hair")
    wrong, look = asset.check(step, made, [], final=False)
    assert wrong == [] and any("细分" in x for x in look)
    assert any("细分" in x for x in asset.check(step, made, [])[0])
    refused = run("character.hair", name="Hair.Loose", piece=json.dumps(pieces["Hair.Loose"]), **common)
    assert not refused.ok and "panels" in refused.message


def test_hairstyle_builds_every_piece_closed_and_light(run):
    result = run("character.hairstyle", length=0.8, curl=0.2, uneven=0.5, seed=3)
    assert result.ok, result.message
    pieces = [bpy.data.objects[n] for n in result.outputs["objects"]]
    assert {p.name for p in pieces} == set(guides.pieces())
    assert sum(2 * len(p.data.polygons) for p in pieces) < 30_000
    for piece in pieces:
        sides = {}
        for face in piece.data.polygons:
            assert len(face.vertices) == 4
            for key in face.edge_keys:
                sides[key] = sides.get(key, 0) + 1
        assert set(sides.values()) == {2}, piece.name


def test_hair_check_lays_the_hair_over_the_sheet(run):
    import shutil

    from mrelay.blender import prefs

    source = Path(guides.__file__).parent
    for name in ("Q.png", "lines.json"):
        shutil.copy(source / name, prefs.project_root() / name)
    assert run("character.base", height=6.84).ok
    for name, piece in guides.pieces().items():
        args = {"name": name, "piece": json.dumps(piece), "center": json.dumps(guides.CENTER)}
        assert run("character.hair", stage="cut", **args).ok
    head = bpy.data.objects["Doll.Head"]  # an unapplied transform must not change what is measured
    half = Matrix.Scale(0.5, 4)
    head.data.transform(half.inverted(), shape_keys=True)
    head.matrix_world = half
    found = {}
    for left_out in ("", "Hair.Back"):
        if left_out:
            bpy.data.objects.remove(bpy.data.objects["Hair.Back"])
            bpy.data.objects["Hair.Scalp"].hide_render = True  # hidden hair covers nothing
        result = run("character.hair_check", sheet="Q.png", view="right", box="[640,100,800,300]", zoom=1)
        assert result.ok, result.message
        assert (prefs.project_root() / result.outputs["picture"]).is_file()
        found[left_out] = result.outputs
    assert found[""]["wrong"] == [] and found[""]["bare"] == 0
    assert max(found[""]["inside"].values()) < 0.05
    assert found["Hair.Back"]["bare"] > 0.1  # without the back pieces the scalp shows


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
    path = tmp_path / "assets/doll/asset.json"
    sheet = json.loads(path.read_text())
    del sheet["parts"]  # as before the split into parts
    path.write_text(json.dumps(sheet))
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
        result = run("asset.approve", name="doll", step=step, words="可以")
    assert result.outputs["next"]["step"] == "hair"
    head.data.vertices[0].co.x += 0.01
    second = run("asset.publish", name="doll", step="base")
    assert second.outputs["compares"] and second.outputs["next"]["state"] == "review"
    run("asset.load", name="doll", steps='["base"]', version=1)
    assert bpy.data.objects["Doll.Head"].data.vertices[0].co.x < 0.005
    bpy.data.objects.remove(bpy.data.objects["Doll.Head"])
    assert run("asset.load", name="doll").outputs["loaded"] == {"base": 2, "face": 1}
    assert "Doll.Head" in bpy.context.view_layer.objects


def test_base_is_worked_part_by_part(run, tmp_path, monkeypatch):
    from mrelay.blender import prefs

    monkeypatch.setattr(prefs, "session_root", tmp_path)
    (tmp_path / "lines.json").write_text("{}")
    run("asset.start", name="doll")
    run("asset.publish", name="doll", step="plan", file="lines.json")
    run("character.base", height=1.0)
    base = {"name": "doll", "step": "base"}
    assert "大形" in run("asset.publish", **base).message
    first = run("asset.part", **base)
    assert first.outputs["part"] == "skull" and (tmp_path / first.outputs["picture"]).is_file()
    for ident in first.outputs["left"]:
        assert run("asset.part", part=ident, **base).ok
        assert run("asset.part", part=ident, seen="对过正视图", **base).ok
    assert run("asset.publish", **base).outputs["next"]["state"] == "review"
    assert run("asset.approve", words="可以", **base).outputs["next"]["step"] == "base"
    body = bpy.data.objects["Doll.Body"]
    for v in body.data.vertices:
        if v.co.x > 0.32:
            v.co.x += 0.05  # one hand grows: only the hand is looked at again, and it is lopsided
    again = run("asset.part", part="fingers", **base)
    assert again.outputs["pass"] == "form" and any("对称" in w for w in again.outputs["wrong"])
    assert not run("asset.part", part="fingers", seen="好了", **base).ok
    assert again.outputs["parts"]["knee"]["passed"] == ["form"]
    assert set(again.outputs["left"]) <= {"fingers", "palm", "thumb"}


ODD = '{"heads": 4, "waist": 0.42, "head_height": 1.2}'


@pytest.mark.parametrize(
    "want",
    [
        {"preset": "boy"},
        {"preset": "kid"},
        {"preset": "anime_teen_girl"},
        {"preset": "anime_adult_man"},
        {"ratios": ODD},
    ],
)
def test_one_base_reaches_other_proportions(run, want):
    run("character.base", height=1.0)
    body, head = bpy.data.objects["Doll.Body"], bpy.data.objects["Doll.Head"]
    faces = [tuple(p.vertices) for p in body.data.polygons]
    result = run("character.proportion", **want)
    assert result.ok, result.message
    assert max(abs(r["off"]) for r in result.outputs["compare"]) < 0.01
    assert [tuple(p.vertices) for p in body.data.polygons] == faces
    top = max(v.co.z for v in head.data.vertices)
    assert top == pytest.approx(1.0, abs=0.01)
    assert {k.name for k in head.data.shape_keys.key_blocks} >= {"eyeBlink", "jawOpen"}
    assert run("model.subdiv_check", names='["Doll.Body"]').outputs["reports"][0]["passed"]
    assert run("character.measure", **want).message == "都在 4% 以内"


def _pieces(mesh, keep):
    """Connected groups among the points that pass `keep`."""
    left = {v.index for v in mesh.vertices if keep(v.co)}
    beside = {i: [] for i in left}
    for a, b in (e.vertices for e in mesh.edges):
        if a in left and b in left:
            beside[a].append(b)
            beside[b].append(a)
    out = []
    while left:
        todo, piece = [left.pop()], []
        while todo:
            i = todo.pop()
            piece.append(mesh.vertices[i].co.copy())
            new = [j for j in beside[i] if j in left]
            left.difference_update(new)
            todo += new
        out.append(piece)
    return out


def test_hands_have_five_separate_fingers(run):
    run("character.base", height=6.84)
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = (
        bpy.data.objects["Doll.Body"].evaluated_get(graph).data
    )  # the skin itself: the cage stands outside it
    for side in (1, -1):
        fingers = _pieces(mesh, lambda p, side=side: p.x * side > 2.24)
        thumb = _pieces(mesh, lambda p, side=side: 2.0 < p.x * side < 2.22 and p.y < -0.19)
        assert len(fingers) == 4 and len(thumb) == 1
        fingers.sort(key=lambda f: sum(p.y for p in f) / len(f))
        assert all(min((p - q).length for p in a for q in b) > 0.005 for a, b in pairwise(fingers))


def test_feet_have_five_toes_and_stand_on_the_floor(run):
    run("character.base", height=6.84)
    body = bpy.data.objects["Doll.Body"]
    mesh = body.data
    skin = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert abs(min(v.co.z for v in skin.vertices)) < 0.004
    for side in (1, -1):
        foot = [v.co for v in mesh.vertices if v.co.x * side > 0 and v.co.z < 0.3]
        front = sorted(p.y for p in foot)[0]
        tips = [f for f in mesh.polygons if f.normal.y < -0.9 and f.center.z < 0.08 and f.center.x * side > 0]
        assert len(tips) == 5 and front < -0.6


def test_the_base_passes_the_standard(run):
    run("character.base", height=6.84)
    assert run("character.standard", level="game").outputs["short"] == []
    # the hand is summed up for a cel look, so it stays below the point count of the film level
    assert run("character.standard", level="film").outputs["short"] == ["手"]


def test_lids_shut_and_the_light_sits_over_a_small_pupil(run):
    run("character.base", height=6.84)
    size = {n: bpy.data.objects[f"Doll.{n}.L"].dimensions for n in ("Iris", "Pupil", "Spark")}
    assert size["Pupil"].x < size["Iris"].x / 4 and size["Spark"].x < size["Pupil"].z
    head = bpy.data.objects["Doll.Head"]
    ring = list(head["parts"]["eye0"])
    shut = [head.data.shape_keys.key_blocks["eyeBlink"].data[i].co for i in ring]
    spots = {round(p.x, 2): [] for p in shut}
    for p in shut:
        spots[round(p.x, 2)].append(p.z)
    assert all(max(z) - min(z) < 0.03 for z in spots.values())
