import json
import sys
from itertools import pairwise
from pathlib import Path

import bpy
import pytest
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).parents[2] / "research" / "q-face"))
import hair as guides

# The drawings some tests measure against are somebody's work and stay on the machine they were made on.
PRIVATE = "research/q-face/{} 不在公开的仓库里，有这个文件才能跑"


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


def test_side_by_side_and_the_fringe_that_stands_off(run):
    import shutil

    from mrelay.blender import prefs

    source = Path(guides.__file__).parent
    for name in ("Q.png", "lines.json"):
        shutil.copy(source / name, prefs.project_root() / name)
    assert run("character.base", height=6.84).ok
    front = guides.pieces()["Hair.Front"]
    for panel in front["panels"]:  # the same fringe, a hand's breadth off the forehead
        panel["guides"] = [[[x, y - 0.4, z] for x, y, z in g] for g in panel["guides"]]
    common = {"name": "Hair.Front", "center": json.dumps(guides.CENTER), "stage": "cut"}
    check = {"sheet": "Q.png", "view": "right", "box": "[640,100,700,160]", "zoom": 1}
    off = []
    for hug in (None, [0.04, 0.1]):
        for panel in front["panels"]:
            panel |= {"hug": hug} if hug else {}
        result = run("character.hair", piece=json.dumps(front), **common)
        assert result.ok, result.message
        result = run("character.hair_check", **check)
        off.append(any("悬空" in x for x in result.outputs["wrong"]))
    assert off == [True, False]
    missing = run("character.hair", piece=json.dumps(front), head="Nobody", **common)
    assert not missing.ok and "Nobody" in missing.message
    views = {"sheet": "Q.png", "frame": "[-60,5,60,105]", "middle": '{"back":1262}'}
    result = run("character.side_by_side", **views)
    assert result.ok, result.message
    assert result.outputs["drawn"] == ["front", "right", "back"]
    assert (prefs.project_root() / result.outputs["picture"]).is_file()
    for look in ("normal", "toon"):
        assert run("character.side_by_side", **views, views="front,oblique", look=look).ok
    assert not run("character.side_by_side", **views, views="front,nowhere").ok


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


def test_a_head_of_hair_cut_from_sheets_and_seen_by_color(run):
    import shutil

    import whole

    from mrelay.blender import prefs

    source = Path(guides.__file__).parent
    for name in ("Q.png", "lines.json"):
        shutil.copy(source / name, prefs.project_root() / name)
    assert run("character.base", height=6.84).ok
    made = whole.pieces()
    common = {"center": json.dumps(whole.CENTER)}
    for name, piece in made.items():
        result = run("character.hair", name=name, piece=json.dumps(piece), **common)
        assert result.ok, result.message
    report = run("model.subdiv_check", names='["Hair.Whole", "Hair.Front", "Hair.Inner"]').outputs["reports"]
    assert all(r["passed"] for r in report), report
    check = run("character.hair_check", sheet="Q.png", view="right", box="[640,100,700,160]", zoom=1)
    assert check.outputs["wrong"] == []
    look = {"sheet": "Q.png", "frame": "[-60,5,60,105]", "middle": '{"back":1262}'}
    result = run("character.hair_groups", **look)
    assert result.ok, result.message
    assert {s["name"] for s in made["Hair.Whole"]["shell"]["sections"]} < set(result.outputs["groups"])
    assert (prefs.project_root() / result.outputs["picture"]).is_file()
    assert not run("character.hair_groups", **look, views="top").ok
    assert run(
        "character.hair", name="Hair.Whole", piece=json.dumps(made["Hair.Whole"]), stage="form", **common
    ).ok
    broken = {"shell": {"guides": made["Hair.Whole"]["shell"]["guides"]}}
    refused = run("character.hair", name="Hair.Whole", piece=json.dumps(broken), **common)
    assert not refused.ok and "shell" in refused.message


def test_a_fringe_out_of_low_cages(run):
    import bangs
    import whole

    assert run("character.base", height=6.84).ok
    common, made = {"center": json.dumps(whole.CENTER)}, bangs.pieces()
    for name, piece in made.items():
        result = run("character.hair", name=name, piece=json.dumps(piece), **common)
        assert result.ok, result.message
        assert "没散开" not in result.message
        (measured,) = result.outputs["pieces"]
        assert measured["wiring"]["jump"] < 1.3 and measured["wiring"]["long"] < 2.2
        assert not measured["edges"]["smeared"]
        for fold in (f for f in measured["folds"].values() if f["wanted"] is not None):
            assert abs(fold["angle"] - fold["wanted"]) < 1
        # More loops, not a modifier, and a modifier on top would change next to nothing.
        assert not bpy.data.objects[name].modifiers and result.outputs["hold"]["share"] <= 0.15
        assert result.outputs["normals"]["after"] < 1 and bpy.data.objects[name].data.has_custom_normals
    groups = [*bpy.data.objects["Hair.Front"]["groups"]]
    assert groups[0] == "右侧.3" and groups[5:9] == ["刘海.2", "刘海.3", "刘海.4", "刘海.5"]
    # All roots in one point leave a fan of triangles there; nothing else may be wrong.
    for told in run("model.subdiv_check", names=json.dumps([*made])).outputs["reports"]:
        assert {i["code"] for i in told["issues"]} <= {"triangle", "pole"}, told
        mesh = bpy.data.objects[told["object"]].data
        fans = [set(p.vertices) for p in mesh.polygons if len(p.vertices) == 3]
        tops = {
            max(
                set.union(*fans),
                key=lambda i: sum(i in f for f in fans if (max(f) < len(mesh.vertices) // 2) == side),
            )
            for side in (True, False)
        }
        assert all(f & tops for f in fans)

    middle = bangs.piece(bangs.MID)  # one piece alone, without a whorl
    assert run("character.hair", name="Hair.Bangs.M", piece=json.dumps(middle), stage="form", **common).ok
    for wrong, said in (
        ({"view": "top"}, "view"),
        ({"pixels": [9999, 731, 0.01]}, "太远了"),
        ({"locks": [{}] * 4}, "cage"),
    ):
        refused = run(
            "character.hair", name="X", piece=json.dumps({"cage": middle["cage"] | wrong}), **common
        )
        assert not refused.ok and said in refused.message


def test_one_step_changes_measures_and_holds_back_what_is_not_ready(run):
    import shutil

    import bangs
    import whole

    from mrelay.blender import prefs

    assert run("character.base", height=6.84).ok
    root, source = prefs.project_root(), Path(bangs.__file__).parent
    for name in ("Q.png", "lines.json"):
        shutil.copy(source / name, root / name)
    pieces = json.loads(json.dumps(bangs.pieces()))
    both = pieces["Hair.Front"]["cage"]["parts"][0]
    pieces["Hair.Front"]["cage"]["parts"][0] = {"mirror": 5, "rename": ["左侧", "右侧"]}
    file = root / "front.json"
    file.write_text(json.dumps({"center": whole.CENTER, "pieces": pieces}), encoding="utf-8")
    step = {"recipe": "front.json", "sheet": "Q.png", "zoom": 1}

    first = run("character.hair_step", **step)
    assert first.ok and not first.outputs["passed"], first.message
    assert (root / first.outputs["picture"]).is_file()
    locks = {w["lock"] for f in first.outputs["faces"].values() for w in f["wrong"]}
    assert any(n.startswith("左侧") for n in locks) and any(n.startswith("右侧") for n in locks)
    # The other side by itself is the side that was written out by hand.
    from mrelay.character import ops

    turned = ops._unfolded(pieces["Hair.Front"])["cage"]["parts"][0]
    assert [x["name"] for x in turned["locks"]] == [x["name"] for x in both["locks"]]
    assert [x["to"] for x in turned["locks"]] == [x["to"] for x in both["locks"]]
    assert turned["top"] == both["top"] and turned["view"] == both["view"] == "left"

    # Of several the best stays, in the file and in the scene; one that cannot be built is only told.
    tries = [{}, {"tip": {"hook": 0}}, {"locks": {"左侧.1": {"to": [5000, 252]}}}]
    done = run("character.hair_step", change=json.dumps(tries), **step)
    assert done.ok and "都不如原来，保持原样" in done.message and len(done.outputs["tries"]) == 3
    assert "error" in done.outputs["tries"][2] and done.outputs["tries"][1]["faults"] > 0
    assert done.outputs["faces"] == first.outputs["faces"]
    assert json.loads(file.read_text(encoding="utf-8"))["pieces"] == pieces

    before = file.read_bytes()
    for wrong in ({"locks": {"没有": {}}}, {"lock": {}}, {"parts": {"9": {}}}):
        assert not run("character.hair_step", change=json.dumps(wrong), **step).ok
    assert file.read_bytes() == before

    # The last step waits for the one before it, unless the user says so.
    held = run("character.hair_step", stage="mesh", **step)
    assert held.outputs["stage"] == "cut" and "还不能加线" in held.message
    faces = len(bpy.data.objects["Hair.Front"].data.polygons)
    assert run("character.hair_step", stage="mesh", anyway=True, **step).outputs["stage"] == "mesh"
    mesh = bpy.data.objects["Hair.Front"].data
    assert len(mesh.polygons) > faces

    # Every lock has its own strip, with the roots of all at the same height.
    uv = [tuple(x.uv) for x in mesh.uv_layers["UVMap"].data]
    assert all(0 <= q <= 1 for p in uv for q in p)
    number, spans, tops = mesh.attributes["lock"].data, {}, {}
    for p in mesh.polygons[: len(mesh.polygons) * 2 // 5]:  # outer skins only
        for i in p.loop_indices:
            k = number[p.index].value
            low, high = spans.get(k, (1, 0))
            spans[k] = min(low, uv[i][0]), max(high, uv[i][0])
            tops[k] = max(tops.get(k, 0), uv[i][1])
    strips = sorted(spans.values())
    assert len(strips) == 14 and all(a[1] < b[0] for a, b in pairwise(strips))
    assert max(tops.values()) - min(tops.values()) < 0.05


def test_the_hair_improves_by_itself_and_what_paid_is_kept(run):
    import shutil

    import bangs
    import whole

    from mrelay.blender import prefs

    assert run("character.base", height=6.84).ok
    root, source = prefs.project_root(), Path(bangs.__file__).parent
    for name in ("Q.png", "lines.json"):
        shutil.copy(source / name, root / name)
    file = root / "front.json"
    file.write_text(json.dumps({"center": whole.CENTER, "pieces": bangs.pieces()}), encoding="utf-8")
    same = {"recipe": "front.json", "sheet": "Q.png", "zoom": 1}
    before = run("character.hair_step", **same).outputs
    done = run("character.hair_fit", seconds=20, memory="notes/hair.json", **same)
    assert done.ok and done.outputs["state"] == "more" and done.outputs["kept"], done.message
    assert done.outputs["score"] > before["score"]
    assert not any(done.outputs["reports"].values())
    # The side view of this sheet is turned toward the face. That is found once and kept; what still
    # contradicts the front after that gives way there.
    assert 12 <= done.outputs["turn"]["right"] <= 24
    assert json.loads(file.read_text(encoding="utf-8"))["turn"] == done.outputs["turn"]
    contested = {n: f["contested"] for n, f in done.outputs["faces"].items()}
    assert 0 < contested["right"] < 0.08 and contested["front"] == 0
    # The file holds what the scene shows, and the next run goes on from there with what was learned.
    again = run("character.hair_step", **same).outputs
    held = [{n: (f["same"], f["contested"]) for n, f in x["faces"].items()} for x in (done.outputs, again)]
    assert held[0] == held[1]
    # One yardstick for all runs: the colours were read once.
    assert len(json.loads(file.read_text(encoding="utf-8"))["colours"]) == 2
    assert again["score"] == pytest.approx(done.outputs["score"], abs=1e-4)
    memory = json.loads((root / "notes" / "hair.json").read_text(encoding="utf-8"))
    assert (
        any(k["kept"] for k in memory["kinds"].values())
        and memory["runs"][0]["to"] > memory["runs"][0]["from"]
    )
    assert not run("character.hair_fit", focus='{"back": 1}', **same).ok


def test_one_command_ends_all_hair_and_the_review_names_what_is_wrong(run):
    import bangs
    import whole

    assert run("character.base", height=6.84).ok
    assert not run("character.hair_review").ok  # nothing to review yet
    common, made = {"center": json.dumps(whole.CENTER)}, bangs.pieces()
    for name, piece in made.items():
        assert run("character.hair", name=name, piece=json.dumps(piece), stage="cut", **common).ok
    straight = run("character.hair_tips", tip='{"hook": 0}')
    assert straight.ok and not straight.outputs["passed"] and len(straight.outputs["low"]) == len(made)
    assert any(w["step"] == "发尖" for x in straight.outputs["reports"].values() for w in x)

    done = run("character.hair_tips", tip='{"hook": 14}', stage="mesh")
    assert done.ok and done.outputs["passed"], done.message
    assert run("character.hair_review").outputs == done.outputs

    # One mesh from side to side, one point where all of it starts.
    front = bpy.data.objects["Hair.Front"]
    told = json.loads(front["report"])
    assert told["roots"] == 0 and not told["sunk"] and len(told["groups"]) == 14
    seen, todo = set(), [0]
    beside = {}
    for edge in front.data.edges:
        a, b = edge.vertices
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    while todo:
        if (at := todo.pop()) not in seen:
            seen.add(at)
            todo += beside[at]
    assert len(seen) == len(front.data.vertices)

    # One lock alone, by name: the other piece stays, and the number of points shows it.
    before = len(bpy.data.objects["Hair.Bangs.Over"].data.polygons)
    alone = run(
        "character.hair_tips",
        names='["Hair.Front"]',
        locks='{"右侧.3": {"split": 1, "hook": 20}, "刘海.3": {"split": 1}}',
    )
    assert alone.ok, alone.message
    front = bpy.data.objects["Hair.Front"]  # made anew
    assert len(json.loads(front["report"])["ends"]) == len(told["ends"]) - 2
    assert len(bpy.data.objects["Hair.Bangs.Over"].data.polygons) == before

    recipe = front["recipe"]
    for wrong in ({"tip": '{"hok": 1}'}, {"locks": '{"nobody": {}}'}, {"names": '["Nobody"]'}, {"tip": "[]"}):
        assert not run("character.hair_tips", **wrong).ok
    assert front["recipe"] == recipe


def test_hair_layers_swing_together(run):
    assert run("character.base", height=6.84).ok
    for name, piece in guides.pieces().items():
        common = {"name": name, "piece": json.dumps(piece), "center": json.dumps(guides.CENTER)}
        assert run("character.hair", **common).ok
    assert not run("character.hair_rig").ok  # the chains hang on the head bone
    assert run("character.rig").ok
    back = bpy.data.objects["Hair.Back"]
    locks = {x.value for x in back.data.attributes["lock"].data}
    assert len(locks) == sum(len(p["tips"]) for p in guides.pieces()["Hair.Back"]["panels"])

    def world(obj):
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return [evaluated.matrix_world @ x.co for x in evaluated.data.vertices]

    before = world(back)
    together = run("character.hair_rig")
    assert together.ok, together.message
    assert together.outputs["wrong"] == [] and together.outputs["still"] == ["Hair.Scalp"]
    assert (
        max((a - b).length for a, b in zip(before, world(back), strict=True)) < 1e-4
    )  # nothing moved at rest
    rig = bpy.data.objects["Doll.Rig"]
    bones = [b.name for b in rig.data.bones if b.name.startswith("hair_")]
    assert len(bones) == together.outputs["bones"]
    ends = [b for b in bones if b.startswith("hair_hang_") and "_1" in b]
    assert run("character.pose", turns=json.dumps({b: [0, 15, 0] for b in ends})).ok
    assert max((a - b).length for a, b in zip(before, world(back), strict=True)) > 0.2
    apart = [
        {"name": "back", "pieces": ["Hair.Back"]},
        {"name": "under", "pieces": ["Hair.Under"], "chains": 3, "bones": 2, "from": 0.1},
    ]
    apart = run("character.hair_rig", groups=json.dumps(apart))
    assert apart.ok and any("穿进" in x for x in apart.outputs["wrong"])
    assert len([b for b in rig.data.bones if b.name.startswith("hair_")]) == apart.outputs["bones"]
    for bad in ('[{"name": "x", "pieces": ["Hair.Nobody"]}]', "{", '[{"pieces": ["Hair.Back"], "bone": 2}]'):
        assert not run("character.hair_rig", groups=bad).ok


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


def test_a_drawing_is_taken_apart_into_its_locks(run):
    import shutil

    import numpy as np

    marks_truth = pytest.importorskip("marks_truth", reason=PRIVATE.format("marks_truth.py"))
    import sheet_parts

    from mrelay.blender import prefs

    root = prefs.project_root()
    shutil.copy(Path(sheet_parts.__file__).parent / "Q.png", root / "Q.png")
    how = sheet_parts.VIEWS["right"]
    same = {k: json.dumps(x) for k, x in how.items()} | {"sheet": "Q.png", "view": "right"}
    done = run("character.sheet_parts", **same)
    assert done.ok, done.message
    # The lock a person traced by hand is one part, with its spine from the whorl to its point.
    low, high = np.min(marks_truth.A3, 0), np.max(marks_truth.A3, 0)
    name, part = min(
        done.outputs["parts"].items(), key=lambda kv: np.abs(np.array(kv[1]["box"]) - [*low, *high]).max()
    )
    assert np.abs(np.array(part["box"]) - [*low, *high]).max() < 8, part
    assert part["spine"][0]["middle"][1] < 90 and part["spine"][-1]["middle"][1] > 190
    assert max(q["wide"] for q in part["spine"]) > 25
    assert (root / part["file"]).is_file() and (root / done.outputs["data"]).is_file()
    named = run("character.sheet_parts", names=json.dumps({name: "A3"}), **same)
    assert named.outputs["parts"]["A3"]["area"] == part["area"]
    # Eye and ear are parts of their own; no lock lies inside the eye, however orange the iris.
    parts, eye = done.outputs["parts"], how["features"]["左眼"]
    assert {"左眼", "左耳", "skin"} <= set(parts) and "spine" not in parts["左眼"]
    boxes = [p["box"] for p in parts.values() if "spine" in p]
    assert not any(b[0] >= eye[0] and b[1] >= eye[1] and b[2] <= eye[2] and b[3] <= eye[3] for b in boxes)
    assert not run("character.sheet_parts", names='{"999": "x"}', **same).ok


def test_a_piece_on_top_must_not_be_pierced(run):
    import shutil

    import compare

    from mrelay.blender import prefs

    if not (compare.HERE / "front.json").is_file():
        pytest.skip(PRIVATE.format("front.json"))
    assert run("character.base", height=6.84).ok
    root = prefs.project_root()
    for name in ("Q.png", "lines.json", "front.json"):
        shutil.copy(compare.HERE / name, root / name)
    file = root / "front.json"
    style = json.loads(file.read_text(encoding="utf-8"))
    same = {"recipe": "front.json", "sheet": "Q.png", "zoom": 1}
    steps = lambda told: {w["step"] for wrong in told.outputs["reports"].values() for w in wrong}  # noqa: E731
    fine = run("character.hair_step", **same)
    assert fine.ok and "压住" not in steps(fine), fine.message
    assert fine.outputs["strands"]["front"]["share"] > 0.85
    for row in style["pieces"]["Hair.Side.L"]["cage"]["parts"][0]["top"]:
        row["off"] = [0.02] * len(row["off"])
    file.write_text(json.dumps(style), encoding="utf-8")
    assert "压住" in steps(run("character.hair_step", **same))


def _shape_of(run, *steps):
    """What shows after these proportion calls: the visible parts and the body's points."""
    bpy.data.batch_remove([*bpy.data.objects, *bpy.data.meshes])  # or new meshes get .001 names
    assert run("character.base", height=1.0).ok
    for step in steps:
        result = run("character.proportion", **step)
        assert result.ok, result.message
    shown = sorted(o.name for o in bpy.data.objects if not o.hide_render)
    return shown, [c for v in bpy.data.objects["Doll.Body"].data.vertices for c in v.co]


@pytest.mark.parametrize("last", [{"preset": "girl"}, {"preset": "anime_adult_woman"}])
def test_a_preset_gives_the_same_figure_whatever_came_before(run, last):
    shown, points = _shape_of(run, last)
    again, after = _shape_of(run, {"preset": "anime_adult_woman"}, last)
    assert again == shown
    assert after == pytest.approx(points, abs=1e-5)


def test_ratios_on_an_adult_keep_the_adult_head(run):
    shown, _ = _shape_of(run, {"preset": "anime_adult_woman"})
    again, _ = _shape_of(run, {"preset": "anime_adult_woman"}, {"ratios": '{"waist": 0.65}'})
    assert again == shown and "Doll.New.Head" in again
    assert run("character.measure", ratios='{"waist": 0.65}').message == "都在 4% 以内"


def test_a_shape_key_of_your_own_stays_put_across_presets(run):
    bpy.data.batch_remove([*bpy.data.objects, *bpy.data.meshes])
    assert run("character.base", height=1.0).ok
    assert run("character.proportion", preset="anime_adult_woman").ok
    head = bpy.data.objects["Doll.Head"]
    head.shape_key_add(name="mine", from_mix=False)  # no different from Basis
    assert run("character.proportion", preset="girl").ok
    keys = head.data.shape_keys.key_blocks
    moved = max((a.co - b.co).length for a, b in zip(keys["mine"].data, keys["Basis"].data, strict=True))
    assert moved < 1e-5


def test_the_model_matches_a_sheet_drawn_from_itself(run, tmp_path):
    """Silhouettes of the base itself, front, side and back, must come out nearly the same."""
    import numpy as np

    from mrelay.character import ops
    from mrelay.vision import raster

    assert run("character.base", height=1.0).ok
    bpy.context.view_layer.update()
    corners = ops._triangles([o for o in bpy.context.view_layer.objects if o.type == "MESH"])
    low, high = corners[..., 2].min(), corners[..., 2].max()
    scale = (high - low) / 600
    sheet = np.ones((660, 1500, 3), np.float32)
    for column, view in enumerate(("front", "left", "back")):
        axis, sign, *_ = ops.SEEN[view]
        x = corners[..., axis] * sign / scale + 250 + 500 * column
        flat = np.stack([x, 630 - (corners[..., 2] - low) / scale], axis=-1)
        sheet[raster.covered(flat - 0.5, 660, 1500)] = 0.2
    ops._picture(sheet, ops.prefs.project_root() / "self.png")
    assert run("character.reference", path="self.png", views="front,left,back", height=float(high - low)).ok
    doll = json.dumps([o.name for o in bpy.context.view_layer.objects if o.type == "MESH"])
    bpy.ops.mesh.primitive_cube_add(
        size=0.2, location=(0.0, 0.5, 0.1)
    )  # something else standing on the floor
    views = run("character.compare", names=doll).outputs["views"]
    assert {name: view["iou"] > 0.97 for name, view in views.items()} == dict.fromkeys(views, True), views
