# SPDX-License-Identifier: GPL-3.0-only
"""The general eyes and ruler as an agent calls them, on two things that have nothing in common: a mug and a
chair, both made here and painted by the shared rasteriser."""

import json
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from test_vision_touch import ball, tube  # noqa: E402

from mrelay.vision import eye, kit, photo, view  # noqa: E402


def call(ident, **params):
    from mrelay.blender import prefs
    from mrelay.core.ops import REGISTRY

    return REGISTRY.invoke(ident, params, bpy.context, actor="test", project_root=prefs.project_root())


def ok(ident, **params):
    result = call(ident, **params)
    assert result.ok, result.message
    json.dumps(result.outputs, allow_nan=False)  # it goes out as JSON
    return result


def block(low, high):
    p = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    q = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
    return p * (np.array(high) - low) + low, np.array([f for a, b, c, d in q for f in ((a, b, c), (a, c, d))])


def mug():
    """A cup with a band round it and a handle to the right."""
    ring = [block((0.42, -0.05, z), (0.85, 0.05, z + 0.12)) for z in (0.25, 0.68)]
    return {
        "Cup": (tube(0.5, 0, 1), (0.85, 0.3, 0.25)),
        "Band": (tube(0.52, 0.4, 0.55), (0.95, 0.85, 0.3)),
        "Handle": (joined(*ring, block((0.75, -0.05, 0.25), (0.87, 0.05, 0.8))), (0.25, 0.45, 0.8)),
    }


def chair():
    legs = [block((x, y, 0), (x + 0.1, y + 0.1, 0.9)) for x in (-0.5, 0.4) for y in (-0.5, 0.4)]
    return {
        "Legs": (joined(*legs), (0.35, 0.2, 0.12)),
        "Seat": (block((-0.55, -0.55, 0.9), (0.55, 0.55, 1.02)), (0.3, 0.65, 0.4)),
        "Back": (block((-0.5, 0.42, 1.02), (0.5, 0.52, 2.1)), (0.8, 0.6, 0.25)),
    }


THINGS = {"mug": mug, "chair": chair}


def joined(*many):
    points, triangles, n = [], [], 0
    for p, t in many:
        points.append(p)
        triangles.append(t + n)
        n += len(p)
    return np.concatenate(points), np.concatenate(triangles)


def put(name, points, triangles):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(points).tolist(), [], np.asarray(triangles).tolist())
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def painted(thing, turn, path, size=420, paper=(1, 1, 1), light=None):
    """The thing as a drawing: flat colours on paper, or with light from one side. (mask, view)."""
    every = np.concatenate([p[t] for (p, t), _ in thing.values()])
    colour = np.concatenate([[c] * len(t) for (_, t), c in thing.values()])
    if light is not None:
        out = np.cross(every[:, 1] - every[:, 0], every[:, 2] - every[:, 0])
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        colour = colour * (0.35 + 0.65 * np.abs(out @ light))[:, None]
    at, (tall, wide) = view.framed(every, turn, size=size)
    front, _ = view.shown(at, every, tall, wide)
    picture = np.where((front >= 0)[..., None], colour[front], np.array(paper, float))
    path.write_bytes(photo.encode_png(picture, color=True))
    return front >= 0, at


@pytest.fixture
def folder():
    from mrelay.blender import prefs

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    return prefs.project_root()


@pytest.fixture(params=list(THINGS))
def thing(request, folder):
    return request.param, THINGS[request.param](), folder / f"{request.param}.png"


def test_a_picture_comes_apart_into_what_it_was_painted_with(thing):
    name, made, path = thing
    mask, _ = painted(made, 0, path, paper=(0.93, 0.9, 0.84))
    out = ok("vision.parts", picture=str(path)).outputs
    want = {"#" + "".join(f"{round(v * 255):02x}" for v in c) for _, c in made.values()}
    assert {p["colour"] for p in out["parts"]} == want
    assert sum(p["share"] for p in out["parts"]) == pytest.approx(1, abs=0.01)
    y, x = np.nonzero(mask)
    assert out["box"] == [x.min(), y.min(), x.max() + 1, y.max() + 1]
    assert len(out["holes"]) == (name == "mug")  # through the handle; between the legs it is open below
    whole = ok("vision.parts", picture=str(path), holes=False)
    assert sum(p["share"] for p in whole.outputs["parts"]) == pytest.approx(1, abs=0.01)
    assert photo.load(out["picture"]).shape[1] > mask.shape[1]


def test_a_measured_outline_goes_straight_into_a_model(thing):
    name, made, path = thing
    mask, at = painted(made, 0, path, size=900)
    tall = np.ptp(np.concatenate([p for (p, _), _ in made.values()])[:, 2])
    out = ok("vision.measure", picture=str(path), height=float(tall)).outputs
    assert out["view"]["pixels_per_unit"] == pytest.approx(at.scale, rel=0.01)
    assert len(out["view"]["outline"]) <= 512
    assert (out["even"]["share"] > 0.99) == (name == "chair")
    for row in out["widths"]:
        assert row["width"] == mask[row["y"]].sum() and row["units"] == pytest.approx(
            row["width"] / at.scale, rel=0.01
        )
    bpy.data.images.load(str(path))
    from mrelay.infheart.native.automation import reference_blockout

    contours, _ = reference_blockout.calibrate({"front": out["view"]})
    p = np.array(contours["front"]["outline"])
    assert np.ptp(p[:, 1]) == pytest.approx(tall, rel=0.01) and p[:, 1].min() == pytest.approx(0, abs=0.01)
    one = ok("vision.parts", picture=str(path)).outputs["parts"][1]
    part = ok("vision.measure", picture=str(path), part=one["part"]).outputs
    assert part["box"] == one["box"]
    assert not call("vision.measure", picture=str(path), part=60).ok


def test_a_model_is_laid_over_a_picture_whatever_the_angle(thing):
    name, made, path = thing
    painted(made, 35, path)
    for n, ((p, t), _) in made.items():
        put(n, p * 1.7 + [4, -2, 9], t)  # neither where it was painted nor as large
    names = json.dumps(list(made))
    out = ok("vision.match", picture=str(path), objects=names).outputs
    found = [out["turn"], *(t for t, s in out["other_turns"] if s > out["overlap"] - 0.02)]
    # what cannot be told from an outline: from behind for both, and every quarter turn mirrored for the chair
    assert any(abs((t - 35 + 180) % 360 - 180) < 3 for t in found), out
    known = ok("vision.match", picture=str(path), objects=names, turn="35").outputs
    assert known["overlap"] > 0.985 and known["pixels"]["mean"] < 1
    # a part that is missing is found where it is missing
    gone = {"mug": "Handle", "chair": "Back"}[name]
    left = json.dumps([n for n in made if n != gone])
    lacking = ok("vision.match", picture=str(path), objects=left, turn="35")
    assert lacking.outputs["overlap"] < 0.95 and lacking.outputs["pixels"]["most"] > 10
    # with the camera of the whole thing what is there fits, and all that is wrong is what is not there
    same = ok("vision.match", picture=str(path), objects=left, view=json.dumps(known["view"])).outputs
    assert same["view"] == known["view"] and all(d < 0 for *_, d in same["spots"] if abs(d) > 2)
    assert not call("vision.match", picture=str(path), objects=left, view="{}x").ok


def test_a_round_thing_has_no_angle_and_that_is_said(folder):
    path = folder / "vase.png"
    painted({"Vase": (tube(0.5, 0, 1), (0.2, 0.5, 0.7))}, 0, path)
    put("Vase", *tube(0.5, 0, 1))
    assert "只当参考" in ok("vision.match", picture=str(path), objects="Vase").message


def test_what_goes_through_is_found_pushed_out_and_gone(folder):
    put("Body", *ball(1.0, squash=(1.2, 0.9, 1.5)))
    put("Sleeve", *tube(1.1, -1, 1))
    put("Far", *ball(0.3, (5, 0, 0)))
    every = json.dumps(["Body", "Sleeve", "Far"])
    out = ok("vision.cross", objects=every).outputs
    assert not out["passed"] and out["checked"] == 3 and len(out["wrong"]) == 1
    assert {out["wrong"][0]["a"], out["wrong"][0]["b"]} == {"Body", "Sleeve"}
    assert out["wrong"][0]["deep"] == pytest.approx(0.1, abs=0.02)
    before = [tuple(v.co) for v in bpy.data.objects["Body"].data.vertices]
    done = ok("vision.push", name="Sleeve", out_of="Body", gap=0.01)
    assert done.outputs["passed"] and 0.05 < done.outputs["farthest"] < 0.3
    assert ok("vision.cross", objects=every).outputs["passed"]
    assert before == [tuple(v.co) for v in bpy.data.objects["Body"].data.vertices]


def test_scaled_mirrored_and_shared_meshes(folder):
    body = put("Body", *ball())
    body.scale = (-2, 2, 2)  # mirrored: its inside must stay its inside
    put("Small", *ball(0.2, (0.5, 0, 0)))
    bpy.context.view_layer.update()
    wrong = ok("vision.cross", objects="Small", others="Body").outputs["wrong"]
    assert wrong[0]["whole"] == 1 and wrong[0]["faces"] == 0
    result = call("vision.push", name="Small", out_of="Body")
    assert not result.ok and "移开" in result.message
    lid = put("Lid", *tube(0.99, -0.6, 0.6))
    lid.scale = (2, 2, -2)
    bpy.context.view_layer.update()
    assert not ok("vision.cross", objects='["Lid", "Body"]').outputs["passed"]
    assert ok("vision.push", name="Lid", out_of="Body").outputs["passed"]
    assert ok("vision.cross", objects='["Lid", "Body"]').outputs["passed"]
    twin = bpy.data.objects.new("Twin", lid.data)
    bpy.context.scene.collection.objects.link(twin)
    result = call("vision.push", name="Lid", out_of="Body")
    assert not result.ok and "共用" in result.message


def test_what_cannot_be_done_is_said_in_words(folder):
    path = folder / "empty.png"
    path.write_bytes(photo.encode_png(np.ones((40, 50, 3))))
    result = call("vision.parts", picture=str(path))
    assert not result.ok and "底色" in result.message
    assert "没有这个网格" in call("vision.cross", objects="Nobody").message
    assert "两个以上" in (put("One", *ball()) and call("vision.cross", objects="One").message)
    assert "#rrggbb" in call("vision.parts", picture=str(path), paper="white").message


def wild(tall, wide):
    """A background without one quiet place. Nothing in it has the outline of a thing: that would count."""
    y, x = np.mgrid[:tall, :wide]
    out = np.stack([0.5 + 0.3 * np.sin(x / 90 + y / 130 + k) for k in range(3)], 2)
    out += 0.12 * np.sin((x + 2 * y) / 9)[..., None] + 0.1 * np.sin((3 * x - y) / 31)[..., None]
    return np.clip(out + np.random.default_rng(2).normal(0, 0.06, out.shape), 0, 1)


def before(thing, path, light=None):
    """The thing in front of all that: where it is."""
    there, _ = painted(thing, 25, path, size=500, light=light)
    there = np.pad(there, 90)
    full = np.pad(photo.load(path)[..., :3], ((90, 90), (90, 90), (0, 0)))
    path.write_bytes(photo.encode_png(np.where(there[..., None], full, wild(*there.shape)), color=True))
    return there


def test_what_is_cut_out_goes_on_to_the_other_commands(folder, monkeypatch):
    path = folder / "busy.png"
    there = before(mug(), path)
    monkeypatch.setattr(eye, "cut", lambda picture: there * 1.0)
    result = ok("vision.cut", picture=str(path))
    got = photo.load(result.outputs["cut"])
    assert ((got[..., 3] > 0.5) == there).all() and result.outputs["share"] == pytest.approx(
        there.mean(), abs=1e-3
    )
    y, x = np.nonzero(there)
    assert result.outputs["box"] == [x.min(), y.min(), x.max() + 1, y.max() + 1]
    parts = ok("vision.parts", picture=result.outputs["cut"]).outputs["parts"]
    found = np.array([[int(p["colour"][k : k + 2], 16) for k in (1, 3, 5)] for p in parts])
    want = np.array([colour for _, colour in mug().values()]) * 255
    off = np.abs(found[:, None] - want).max(2)
    assert (off.min(0) <= 1).all() and (off.min(1) <= 1).all()  # what is behind has not come along
    asked = []
    monkeypatch.setattr(eye, "cut", lambda picture: asked.append(picture.shape) or np.ones(picture.shape[:2]))
    result = ok("vision.cut", picture=str(path), box="[20, 30, 120, 90]")
    assert asked == [(60, 100, 3)] and result.outputs["box"] == [20, 30, 120, 90]
    for box in ("[20, 30, 120]", "20", "[0, 0, 5, 5]", "[-3, 0, 100, 100]", "[0, 0, 99999, 100]"):
        result = call("vision.cut", picture=str(path), box=box)
        assert not result.ok and "box" in result.message
    monkeypatch.setattr(eye, "cut", lambda picture: there * 0.0)
    result = call("vision.cut", picture=str(path))
    assert not result.ok and "没认出" in result.message


def test_the_real_model_cuts_a_mug_out(folder):
    if kit.folder_of("抠图") is None:
        pytest.skip("the model is not on this computer")
    path = folder / "real.png"
    there = before(mug(), path, light=np.array([0.4, -0.7, 0.6]) / 1.005)
    got = photo.load(ok("vision.cut", picture=str(path)).outputs["cut"])[..., 3] > 0.5
    assert (got & there).sum() / (got | there).sum() > 0.95


def test_a_path_is_taken_from_the_project_folder(folder, monkeypatch, tmp_path):
    """An agent names files by their place in the project, wherever Blender itself was started."""
    picture = np.ones((64, 64, 3))
    picture[16:48, 20:44] = 0.2
    (folder / "shape.png").write_bytes(photo.encode_png(picture))
    monkeypatch.chdir(tmp_path)
    for op, args in (("vision.parts", {"picture": "shape.png"}), ("sheet.new", {"image": "shape.png"})):
        ok(op, **args)


def sheets(tall=300, wide=320):
    """Two sheets of one colour, the right one lying over the left; a hem and one fine line drawn on each.
    How near they are falls off to both sides, as on a head."""
    y, x = np.indices((tall, wide)).astype(float)
    rgb = np.ones((tall, wide, 3)) * [0.3, 0.45, 0.8]
    hem = 150 + 25 * np.sin(y / 60)
    for at, deep in ((hem, 0.75), (70 + y / 20, 0.35), (240 - y / 20, 0.35)):
        rgb *= 1 - deep * np.exp(-(((x - at) / 1.2) ** 2))[..., None]
    near = -(((x - 160) / 60) ** 2) + np.where(x > hem, 0.5, 0)
    ring = [[float(hem[r, 0]), float(r)] for r in range(5, 296, 10)]
    left = {"line": [*ring, [5, 295], [5, 5]], "layer": "中"}
    return rgb, near, {"左": left, "右": {"line": [*ring, [315, 295], [315, 5]], "layer": "前"}}


def test_lines_come_off_a_picture_without_a_fill_and_fall_into_layers(folder, monkeypatch):
    from mrelay.vision import strokes

    rgb, near, parts = sheets()
    path = folder / "sheets.png"
    path.write_bytes(photo.encode_png(rgb, color=True))
    monkeypatch.setattr(
        eye, "ask", lambda p: {n: strokes.larger(near, len(q) // len(near)) for n, q in p.items()}
    )
    out = ok("vision.lines", picture=str(path), parts=json.dumps(parts)).outputs
    drawn = Path(out["svg"]).read_text("utf-8")
    assert 'fill="none"' in drawn and drawn.count("<polyline") == out["count"] == 3
    assert drawn.index('id="前"') < drawn.index('id="右"') < drawn.index('id="中"') < drawn.index('id="左"')
    assert out["parts"]["右"] == {"layer": "前", "border": 1, "strands": 2}  # the hem goes to the one on top
    assert out["parts"]["左"]["strands"] == 2
    assert out["order"] == [{"over": "右", "under": "左", "share": out["order"][0]["share"], "sure": True}]
    hem = next(q for q in json.loads(Path(out["lines"]).read_text("utf-8")) if not q["inner"])
    x, y = np.array(hem["line"]).T
    assert (
        np.ptp(y) > 270 and np.abs(x - 150 - 25 * np.sin(y / 60)).max() < 1.5
    )  # where it was painted, not neater

    parts["左"]["layer"], parts["右"]["layer"] = "前", "中"
    wrong = call("vision.lines", picture=str(path), parts=json.dumps(parts))
    assert not wrong.ok and "右 看着在 左 上面" in wrong.message
    assert ok("vision.lines", picture=str(path), depth=False).outputs["count"] >= 3
    assert "parts 写成" in call("vision.lines", picture=str(path), parts='{"a": [[1, 2]]}').message


def test_a_picture_becomes_a_surface_in_numbers_that_are_not_rounded(folder, monkeypatch):
    """Two halves of a ball, one lying before the other, with a white patch on them and a hole through them:
    both have the colour of the paper."""
    from mrelay.vision import exr

    y, x = np.indices((320, 300)).astype(float)
    r = np.hypot(x - 150, y - 160) / 120
    hole, patch = np.hypot(x - 95, y - 160) < 14, np.hypot(x - 200, y - 160) < 14
    there = (r < 1) & ~hole
    z = 100 * np.sqrt(np.clip(1.1 - r**2, 0, None)) + np.where(x > 150, 20, 0)
    slope = [np.clip((x - 150) / 120, -1, 1), np.clip(-(y - 160) / 120, -1, 1)]
    n = np.dstack([*slope, np.sqrt(np.clip(1.1 - r**2, 0.05, None))])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    rgb = np.where((there & ~patch)[..., None], [0.3, 0.4, 0.8], 1.0)
    rgb[there & (np.abs(x - 150) < 1.5)] = 0.05
    path = folder / "ball.png"
    path.write_bytes(photo.encode_png(rgb, color=True))

    def as_large(p, like):
        k = len(like) // len(p)
        return np.repeat(np.repeat(p, k, 0), k, 1)

    near = np.where(there, z, -40) / 200
    monkeypatch.setattr(eye, "ask", lambda p: {name: as_large(near, q) for name, q in p.items()})
    monkeypatch.setattr(eye, "face", lambda p: as_large(n, p))
    ring = [[10, 20], [290, 20], [290, 300], [10, 300]]
    out = ok("vision.relief", picture=str(path), parts=json.dumps({"ball": {"line": ring}})).outputs
    got = exr.decode(Path(out["exr"]).read_bytes())
    assert got["Z"].dtype == np.float32 and got["normal.X"].dtype == np.float16
    k = got["Z"].shape[0] / 320
    at = lambda name, u, v: float(got[name][int(v * k), int(u * k)])  # noqa: E731
    assert at("A", 95, 160) == 0 and at("A", 200, 160) == 1 and at("A", 5, 5) == 0
    assert at("Z", 165, 160) - at("Z", 135, 160) > 10  # in pixels of the picture
    told = json.loads(Path(out["table"]).read_text("utf-8"))["curves"]
    middle = [c for c in told if not c["border"] and abs(c["controls"][0][0] - 150) < 3]
    assert len(middle) == 1 and middle[0]["part"] == "ball" and middle[0]["long"] > 180


def test_eyes_are_measured_from_where_they_are_pointed_at(folder):
    from mrelay.vision import exr

    y, x = np.indices((160, 220)).astype(float)
    rgb = np.ones((160, 220, 3)) * [0.99, 0.88, 0.82]
    for middle in (65, 155):
        u, v = x - middle, y - 80
        rgb[(np.abs(u) < 26) & (np.abs(v) < 12)] = 0.98
        rgb[(np.hypot(u, v / 1.1) < 12.5) & (v > -11)] = [0.8, 0.5, 0.1]
        rgb[np.hypot(u, v) < 3] = [0.2, 0.1, 0.02]
        rgb[(np.abs(u) < 28) & (v < -10) & (v > -16)] = 0.08
        rgb[(np.abs(u) < 20) & (np.abs(v + 38) < 2)] = 0.3
    path = folder / "eyes.png"
    path.write_bytes(photo.encode_png(rgb, color=True))
    out = ok("vision.eyes", picture=str(path), eyes="[[153, 81], [66, 78]]").outputs
    assert [one["eye"] for one in out["eyes"]] == ["左", "右"] and abs(out["turn"]) < 5
    for one, middle in zip(out["eyes"], (65, 155), strict=True):
        assert abs(one["iris"]["centre"][0] - middle) < 1 and abs(one["iris"]["wide"] - 25) < 2
        assert np.hypot(one["pupil"]["centre"][0] - middle, one["pupil"]["centre"][1] - 80) < 1
        assert abs(one["brow"]["from"][1] - 42) < 1 and one["lash"]["thick"] > 3 and one["crease"] is None
    assert "双眼皮" in ok("vision.eyes", picture=str(path), eyes="[[153, 81], [66, 78]]").message
    assert len(json.loads(Path(out["table"]).read_text("utf-8"))["eyes"][0]["brow"]["line"]) == 12
    both = json.loads(Path(out["table"]).read_text("utf-8"))["both"]
    assert both["off"]["lash"] < 0.05 and abs(both["narrower"] - 1) < 0.05 and len(both["brow"]["line"]) == 16
    assert "left.iris" in exr.decode(Path(out["exr"]).read_bytes())
    assert "eyes" in call("vision.eyes", picture=str(path), eyes="65, 80").message
    assert "wide" in call("vision.eyes", picture=str(path), eyes="[[65, 80]]").message
    assert ok("vision.eyes", picture=str(path), eyes="[[65, 80]]", wide=25).outputs["eyes"][0]["eye"] == "眼"


def test_layers_are_laid_back_and_what_is_missing_is_named(folder):
    tall, wide = 200, 160
    y, x = np.mgrid[:tall, :wide]
    grain = 1 - 0.4 * (np.sin(x / 4 + y / 23) > 0.9)[..., None]

    def piece(at, colour):
        return np.dstack([np.array(colour)[None, None] * grain, at.astype(float)])

    front = piece(np.hypot(x - 80, y - 70) < 35, (0.2, 0.4, 0.8))
    back = piece(np.hypot(x - 80, y - 100) < 62, (0.8, 0.5, 0.2))
    hat = piece(np.hypot(x - 80, y - 20) < 12, (0.1, 0.6, 0.2))
    sheet = np.ones((tall, wide, 3))
    for q in (back, front, hat):
        sheet = sheet * (1 - q[..., 3:]) + q[..., :3] * q[..., 3:]
    files = {}
    for name, q in {"sheet": sheet, "front": front, "back": back, "hat": hat}.items():
        path = folder / f"{name}.png"
        path.write_bytes(photo.encode_png(q, color=True))
        files[name] = str(path)
    three = json.dumps({"帽子": files["hat"], "前": files["front"], "后": files["back"]})
    out = ok("vision.layers", picture=files["sheet"], layers=three).outputs
    assert out["passed"], out
    assert set(out["layers"]) == {"帽子", "前", "后"} and Path(out["exr"]).exists()
    assert photo.load(out["layers"]["前"]["file"]).shape == (tall, wide, 4)
    near = ok("vision.window", picture=files["sheet"], box="[60, 0, 100, 40]").outputs
    assert near["box"] == [60, 0, 100, 40]
    shown = photo.load(near["picture"])[..., :3]
    v, u = np.mgrid[: shown.shape[0], : shown.shape[1]] * 40 / shown.shape[0]
    shown = np.dstack([shown, (np.hypot(u + 60 - 80, v - 20) < 12).astype(float)])
    path = folder / "near.png"
    path.write_bytes(photo.encode_png(shown, color=True))
    four = {"帽子": {"file": str(path), "box": near["box"]}, "前": files["front"], "后": files["back"]}
    small = ok("vision.layers", picture=files["sheet"], layers=json.dumps(four)).outputs
    assert small["passed"], small
    assert photo.load(small["layers"]["帽子"]["large"]).shape[0] == shown.shape[0]
    two = json.dumps({"前": files["front"], "后": files["back"]})
    out = ok("vision.layers", picture=files["sheet"], layers=two).outputs
    assert not out["passed"]
    left, top, right, low = out["missing_at"]
    assert left < 80 < right and top < 20 < low
    assert (
        "透明"
        in call(
            "vision.layers", picture=files["sheet"], layers=f'{{"a": "{Path(files["sheet"]).as_posix()}"}}'
        ).message
    )


def test_a_layer_of_hair_falls_into_locks_with_their_order(folder):
    tall, wide = 240, 200
    y, x = np.mgrid[:tall, :wide]
    lock = np.digitize(x + 8 * np.sin(y / 40), [80, 120])
    there = (abs(x - 100) < 70) & (abs(y - 120) < 90)
    line = np.zeros(lock.shape, bool)
    line[:, 1:] = lock[:, 1:] != lock[:, :-1]
    rgb = np.where(line[..., None], 0.1, np.array([0.3, 0.4, 0.8]))
    path = folder / "fringe.png"
    path.write_bytes(photo.encode_png(np.dstack([rgb, there.astype(float)])))
    first = ok("vision.locks", layer=str(path)).outputs
    assert max(photo.load(first["cut"]).shape) == 1152
    left, top, right, low = first["box"]
    maps = {"colours": np.array([[0.9, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.9]])[lock]}
    maps["depth"] = np.repeat(np.array([0.4, 0.8, 0.5])[lock][..., None], 3, 2)
    for name, m in maps.items():
        m = np.where(there[..., None], m, 1.0 if name == "colours" else 0.0)[top:low, left:right]
        (folder / f"{name}.png").write_bytes(photo.encode_png(m))
    given = {name: str(folder / f"{name}.png") for name in maps}
    out = ok("vision.locks", layer=str(path), **given).outputs
    assert out["passed"] and len(out["locks"]) == 3 and len(out["borders"]) == 2
    front = min(out["locks"], key=lambda q: abs(q["at"][0] - 100))
    assert all(b["over"] == front["lock"] for b in out["borders"])
    assert front["at"][1] == pytest.approx(120, abs=4)
    assert Path(out["exr"]).exists() and photo.load(out["picture"]).shape[1] > wide
    (folder / "odd.png").write_bytes(photo.encode_png(np.ones((50, 90, 3))))
    wrong = call("vision.locks", layer=str(path), colours=given["colours"], depth=str(folder / "odd.png"))
    assert not wrong.ok and "长宽比" in wrong.message


def test_a_character_is_packed_and_says_what_keeps_it_from_being_modelled(folder):
    tall, wide = 240, 200
    y, x = np.mgrid[:tall, :wide]
    lock = np.digitize(x + 8 * np.sin(y / 40), [80, 120])
    hair, face = (abs(x - 100) < 70) & (abs(y - 80) < 60), (abs(x - 100) < 40) & (abs(y - 150) < 60)
    line = np.zeros(lock.shape, bool)
    line[:, 1:] = lock[:, 1:] != lock[:, :-1]
    blue = np.where(line[..., None], 0.1, np.array([0.3, 0.4, 0.8]))
    skin = np.where((abs(y - 165) < 2)[..., None], 0.2, np.array([0.95, 0.8, 0.7]))
    sheet = np.where(hair[..., None], blue, np.where(face[..., None], skin, 1.0))
    maps = {"colours": np.eye(3)[lock] * 0.8 + 0.1, "depth": np.repeat([[0.4], [0.8], [0.5]], 3, 1)[lock]}

    def file(name, picture):
        (folder / f"{name}.png").write_bytes(photo.encode_png(picture))
        return str(folder / f"{name}.png")

    layers = {"前发": file("hair", np.dstack([blue, hair])), "head": file("head", np.dstack([skin, face]))}
    left, top, right, low = ok("vision.locks", layer=layers["前发"]).outputs["box"]
    given = {
        n: file(n, np.where(hair[..., None], m, float(n == "colours"))[top:low, left:right])
        for n, m in maps.items()
    }
    cut = {"picture": "whole.png", "at": [40, 10], "larger": 2}
    front = {"picture": file("sheet", sheet), "by": "原画", "layers": layers, "hair": {"前发": given}}
    front["cut_from"] = cut
    told = {"id": "test", "name": "试", "source": "自己画的", "views": {"正面": front}}
    told["views"]["右侧"] = {"picture": file("turned", sheet[:, ::-1]), "by": "补画", "mirror_of": "正面"}
    table = folder / "table.json"

    def pack():
        table.write_text(json.dumps(told), "utf-8")
        return ok("vision.pack", table=str(table)).outputs

    good = pack()
    assert good["ready"] and not good["redo"], good
    assert "缺背面" in good["look"] and "右侧是补画的，要拿原画核对" in good["look"]
    root = Path(good["folder"])
    facts = json.loads((root / "manifest.json").read_text("utf-8"))
    view_ = facts["views"]["front"]
    assert view_["locks"]["hair_front"]["count"] == 3 and view_["put_back"] < 0.02
    assert facts["views"]["right"]["put_back"] < 0.02
    row = view_["parts"]["hair_front"]
    assert row["file"] == "test_front_hair_front.png" and row["in_front"] == 0
    left, top, right, low = row["box_in_picture"]
    assert row["box_in_picture"] == pytest.approx([31, 21, 170, 140], abs=1)
    assert row["box_in_sheet"] == [left / 2 + 40, top / 2 + 10, right / 2 + 40, low / 2 + 10]
    assert row["box_in_figure"] == pytest.approx([-0.366, 0.37, 0.366, 1], abs=0.02)
    part = photo.load(root / "front/parts" / row["file"])
    assert part.shape[0] / facts["high"] == pytest.approx((low - top) / view_["frame"]["high"], abs=0.002)
    near = photo.load(root / row["close"])
    assert near.shape[:2] == (1024, 1024) and row["larger"] == pytest.approx(
        1024 * 0.94 / (right - left), abs=0.01
    )
    for name in (
        "check.png",
        "front/picture.png",
        "盒子.png",
        "front/locks/test_front_hair_front/locks.exr",
    ):
        assert (root / name).exists()

    eyes = (abs(abs(x - 100) - 20) < 8) & (abs(y - 140) < 4)
    near = np.where(eyes[..., None], [0.2, 0.2, 0.7], sheet * face[..., None] + ~face[..., None])
    bare = file("bare", np.dstack([skin, face]))
    parts = {"虹膜": file("iris", np.dstack([np.full((tall, wide, 3), [0.2, 0.2, 0.7]), eyes])), "脸底": bare}
    told["views"]["脸正面"] = {"picture": file("near", near), "by": "补画", "layers": parts}
    small = {"picture": front["picture"], "by": "原画", "layers": {"扣环": layers["前发"]}}
    told["views"]["道具"] = small
    more = pack()
    facts = json.loads((Path(more["folder"]) / "manifest.json").read_text("utf-8"))["views"]
    assert {"iris_L", "iris_R", "face"} == set(facts["face"]["parts"]) and set(facts["detail"]["parts"]) == {
        "buckle"
    }
    told_ = (Path(more["folder"]) / "建模清单.md").read_text("utf-8")
    assert "| 前发 | hair_front | 正面、右侧 |" in told_ and "一束一个" in told_
    assert "## 色表" in told_ and Path(more["colours"]).exists()
    first = Path(good["folder"])
    said = ok("vision.ask", exr=str(first / view_["exr"]), points="60,80", parts="head", rows=4).outputs
    assert said["points"][0]["top"] == "hair_front" and said["points"][0]["through"][0]["lock"] >= 1
    edges = ok("vision.ask", exr=str(first / view_["exr"]), parts="hair_front").outputs["locks"]["hair_front"]
    plan = json.dumps({n: q["edges"] for n, q in edges.items()})
    assert ok("vision.draft", exr=str(first / view_["exr"]), part="hair_front", shapes=plan).outputs["good"]
    assert len(said["outlines"]["head"]) == 4
    assert any(q["kind"] == "outline" for q in said["lines"]["head"])
    assert (
        (first / view_["line"]).exists()
        and (first / view_["parts"]["head"]["line"]).exists()
        and (first / view_["at_once"]).exists()
    )
    assert (Path(more["folder"]) / "三视/五官/test_iris_L.png").exists()
    assert more["box"] == {"五官": 3, "头发": 1, "身体": 1, "道具": 1}
    assert (Path(more["folder"]) / "盒子/五官/test_face_iris_L.png").exists()
    assert facts["face"]["frame"]["high"] == pytest.approx(119, abs=3) and not any(
        "缺脸" in q for q in more["look"]
    )
    assert any("缺脸正面" in q for q in good["look"])

    front["hair"]["前发"] = {}
    front["layers"]["head"] = file("wrong", np.dstack([1 - skin, face]))
    told["views"]["背面"] = {"picture": front["picture"], "by": "补画"}
    bad = pack()
    assert not bad["ready"] and bad["folder"] != good["folder"] and root.exists()
    assert any("头" in q and "重出" in q for q in bad["redo"]) and any("还没分束" in q for q in bad["redo"])
    assert "背面还没拆件" in bad["redo"]
    told["id"] = "../out"
    table.write_text(json.dumps(told), "utf-8")
    assert not call("vision.pack", table=str(table)).ok


def test_the_list_for_modelling_names_only_operations_there_are():
    from mrelay.core.ops import REGISTRY
    from mrelay.vision import cards

    for text in (*cards.WITH.values(), *cards.WITH_GROUP.values()):
        for name in text.split(", "):
            assert REGISTRY.get(name).id == name
