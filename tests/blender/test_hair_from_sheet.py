"""A haircut whose numbers are known is drawn as a sheet, front and turned side, and read back from it."""

import json
import re
import struct
import zlib
from types import SimpleNamespace

import bpy
import numpy as np
import pytest
from PIL import Image

from mrelay.character import blade, ops, reading, solve, trace

BLUE, SKIN, PAPER, INK = (0.30, 0.42, 0.86), (1.0, 0.88, 0.82), (1.0, 1.0, 1.0), (0.12, 0.10, 0.2)
PAINT = {"Hair": BLUE, "Lash": INK, "Pupil": INK, "Lip": INK, "Iris": (0.55, 0.35, 0.7), "Sclera": PAPER}
HAIR = {"dark": (0.2, 0.13, 0.1), "brown": (0.4, 0.25, 0.17), "silver": (0.8, 0.82, 0.86)}
UNIT, GROUND, MIDDLE = 0.0125, 580, {"front": 160, "right": 480}
BOXES = {"front": [10, 10, 310, 330], "right": [330, 10, 640, 330]}
TURN = 10.0


@pytest.fixture
def run(tmp_path):
    from mrelay.core.ops import REGISTRY

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    return lambda op, **args: REGISTRY.invoke(op, args, bpy.context, actor="human", log_path=tmp_path / "log")


def haircut():
    """Another cut than that of `research/q-face`: a fringe of five, a pair of long locks beside it."""
    root = [0.0, -0.45, 6.49]
    tips = [
        (-0.72, -0.62, 5.45),
        (-0.38, -0.83, 5.3),
        (0.02, -0.9, 5.2),
        (0.38, -0.83, 5.32),
        (0.72, -0.62, 5.45),
    ]
    bend = [80, 30, 12, 10, 10, 8, 8]
    fringe = [
        {
            "name": str(k),
            "tip": list(p),
            "bend": bend,
            "roll": roll,
            "wide": 0.42,
            "peak": 0.55,
            "taper": 0.62,
        }
        for k, (p, roll) in enumerate(zip(tips, (10, 8, 0, -8, -10), strict=True))
    ]
    side = {
        "name": "左侧",
        "tip": [0.95, -0.12, 4.35],
        "bend": [85, 45, 25, 12, 8, 10, 14],
        "roll": 78.0,
        "wide": 0.42,
        "peak": 0.5,
        "taper": 0.62,
    }
    return {
        "Hair.Side.L": {"blades": {"root": root, "blades": [side], "notches": []}},
        "Hair.Side.R": {"blades": {"of": "Hair.Side.L", "rename": ["左", "右"]}},
        "Hair.Front": {"blades": {"root": root, "blades": fringe, "notches": [1.0, 1.1, 1.1, 1.0]}},
    }


def draw(path, zoom=3, hair=BLUE):
    """The scene as a flat drawing with ink lines."""
    paint = PAINT | {"Hair": hair}
    shown = [o for o in bpy.context.view_layer.objects if o.type == "MESH" and not o.hide_render]
    out = np.ones((GROUND + 20, 660, 3))
    for view, (x0, y0, x1, y1) in BOXES.items():
        sheet = {"unit": UNIT / zoom, "ground": GROUND * zoom, "views": {view: MIDDLE[view] * zoom}}
        spin = ops._spin(view, {view: TURN}) if view != "front" else None
        ids, deep, normal = ops._seen(shown, view, sheet, [q * zoom for q in (x0, y0, x1, y1)], spin, True)
        colours = np.array(
            [next((c for n, c in paint.items() if n in o.name), SKIN) for o in shown] + [PAPER]
        )
        flat = colours[ids]
        kind = np.array([1 if o.name.startswith("Hair") else 0 for o in shown] + [-1])[ids]
        clay = trace.model_lines(np.where(ids < 0, -1, 0), deep / sheet["unit"], normal)[1]
        line = np.asarray(clay).reshape(*ids.shape, -1)[..., 0] < 0.2
        for axis in (0, 1):
            line |= np.diff(kind, axis=axis, append=np.take(kind, [-1], axis)) != 0
        thick = line | np.roll(line, 1, 0) | np.roll(line, 1, 1)
        flat[thick] = INK
        out[y0:y1, x0:x1] = flat.reshape(y1 - y0, zoom, x1 - x0, zoom, 3).mean((1, 3))
    Image.fromarray((out.clip(0, 1) * 255).astype(np.uint8)).save(path)


def told(center):
    """One stroke per lock and view, as somebody would draw it: along the middle, a few points, roughly."""
    views = {
        v: solve.View(v, {"unit": UNIT, "ground": GROUND, "views": MIDDLE}, TURN if v == "right" else 0)
        for v in MIDDLE
    }
    lines, sheets = {v: {} for v in views}, {}
    for name, piece in haircut().items():
        root, blades, _, _ = blade.read(ops._unfolded(piece, haircut())["blades"])
        sheets[name] = {"locks": [b["name"] for b in blades], "off": 0.02}
        for b in blades:
            leaf = blade.Leaf(root, b, center)
            for v, view in views.items():
                if v == "right" and b["name"] in ("0", "1", "右侧"):
                    continue  # hidden behind the face
                lines[v][b["name"]] = np.round(view.to(leaf.line)[[9, 20, 30, 40, 48]], 0).tolist()
    spot = {v: np.round(view.to(np.array([0.0, -0.45, 6.52]))).tolist() for v, view in views.items()}
    x, y = lines["front"]["2"][1]
    eye = views["front"].to(np.array([0.0, -1.0, 4.9])).round().tolist()
    return {
        "views": BOXES, "colours": {"hair": [int(x), int(y)], "skin": [int(eye[0]), int(eye[1])]},
        "above": ["左侧", "右侧"], "whorl": spot, "sheets": sheets, "strokes": lines,
    }  # fmt: skip


def place(center, stage="mesh"):
    """The haircut on the doll."""
    from mrelay.core.ops import REGISTRY

    for name, piece in haircut().items():
        told = json.dumps(ops._unfolded(piece, haircut()))
        args = {"name": name, "piece": told, "center": json.dumps(center), "stage": stage}
        made = REGISTRY.invoke("character.hair", args, bpy.context, actor="human")
        assert made.ok, made.message
    bpy.context.view_layer.update()


@pytest.fixture
def sheet(run):
    """The haircut as a drawing, the strokes and lines that go with it, and a doll that has no hair yet."""
    from mrelay.blender import prefs

    assert run("character.base", height=6.84).ok
    root, center = prefs.project_root(), reading._center(reading.Head(bpy.context, "Doll.Head"))
    if not (root / "sheet.png").is_file():
        place(center)
        for name, colour in {"sheet": BLUE, **HAIR}.items():
            draw(root / f"{name}.png", hair=colour)
        for o in [o for o in bpy.data.objects if o.name.startswith("Hair")]:
            bpy.data.objects.remove(o)
    for left in ("face.json", "hair.json"):
        (root / left).unlink(missing_ok=True)
    file = told(center)
    write(root / "strokes.json", file)
    write(root / "lines.json", {"unit": UNIT, "ground": GROUND, "views": MIDDLE})
    rgb = np.asarray(Image.open(root / "sheet.png"))
    return SimpleNamespace(root=root, center=center, told=file, rgb=rgb)


def write(path, what):
    path.write_text(json.dumps(what, ensure_ascii=False), encoding="utf-8")


def fit(run, sheet, name="sheet.png", **more):
    views, colours = json.dumps(BOXES), json.dumps(sheet.told["colours"])
    return run(
        "character.face_fit", **{"sheet": name, "views": views, "colours": colours, "rounds": 1} | more
    )


def points():
    """Every point of the head and what lies on it."""
    head = reading.Head(bpy.context, "Doll.Head")
    return np.concatenate([ops._coords(o.data.vertices) for o in [head.head, *head.face]])


def test_another_haircut_is_read_back_from_its_drawing(run, sheet):
    root, center = sheet.root, sheet.center
    face = fit(run, sheet)
    assert face.ok, face.message
    turned = json.loads((root / "face.json").read_text(encoding="utf-8"))["turn"]
    assert turned["right"] == pytest.approx(TURN, abs=4)

    parts = run("character.hair_parts", sheet="sheet.png", strokes="strokes.json", board="parts.png")
    assert parts.ok, parts.message
    assert {frozenset(p) for p in parts.outputs["pairs"]} == {
        frozenset(p) for p in (("左侧", "右侧"), ("0", "4"), ("1", "3"))
    }

    read = run("character.hair_read", sheet="sheet.png", strokes="strokes.json")
    assert read.ok, read.message
    found = json.loads((root / "hair.json").read_text(encoding="utf-8"))
    for name in haircut():
        want, got = (blade.read(ops._unfolded(p[name], p)["blades"]) for p in (haircut(), found["pieces"]))
        for a, b in zip(want[1], got[1], strict=True):
            one, two = blade.Leaf(want[0], a, center), blade.Leaf(got[0], b, center)
            assert np.linalg.norm(one.line[-1] - two.line[-1]) < 0.08, a["name"]  # a head is 2.4 high
            assert np.linalg.norm(one.line[:, None] - two.line[None], axis=2).min(1).mean() < 0.08, a["name"]
    front = [m["tip"] for m in read.outputs["misses"] if m["view"] == "front"]
    assert max(front) < 3  # pixels
    assert not read.outputs["back"]  # no side of a lock turns back: no S to be seen


def sixteen(path, rgb):
    """The same picture with 16 bits a channel, which Pillow does not write in colour."""

    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    tall, wide, _ = rgb.shape
    rows = b"".join(b"\0" + r.tobytes() for r in (rgb.astype(np.uint16) * 257).astype(">u2"))
    head = struct.pack(">IIBBBBB", wide, tall, 16, 2, 0, 0, 0)
    data = chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + data)


def test_a_cut_out_and_a_picture_of_16_bits_are_read_like_the_sheet(run, sheet):
    clear = (sheet.rgb < 250).any(2)
    cut = np.dstack([sheet.rgb * clear[..., None], clear * 255]).astype(np.uint8)  # black where nothing is
    Image.fromarray(cut).save(sheet.root / "cut.png")
    sixteen(sheet.root / "deep.png", sheet.rgb)
    for name in ("cut.png", "deep.png"):
        assert np.abs(ops._drawing(name) - sheet.rgb / 255).max() < 0.021, name
    face = fit(run, sheet, "cut.png")
    assert face.ok, face.message
    parts = run("character.hair_parts", sheet="cut.png", strokes="strokes.json")
    assert parts.ok and len(parts.outputs["pairs"]) == 3, parts.message


def test_a_head_that_would_come_out_worse_stays_as_it_was(run, sheet, monkeypatch):
    before, right = points(), reading.landmarks.solve
    monkeypatch.setattr(
        reading.landmarks,
        "solve",
        lambda *a, **k: {n: 6 * np.abs(m) + 0.1 for n, m in right(*a, **k).items()},
    )
    face = fit(run, sheet)
    assert not face.ok and "已放回原样" in face.message and "头已挪好" not in face.message
    assert points() == pytest.approx(before, abs=1e-6)
    assert "fitted" not in bpy.data.objects["Doll.Head"] and not (sheet.root / "face.json").exists()
    monkeypatch.undo()
    assert fit(run, sheet).ok  # and it can be fitted after that


def test_a_fit_of_no_rounds_is_refused(run, sheet):
    assert not fit(run, sheet, rounds=0).ok
    assert "fitted" not in bpy.data.objects["Doll.Head"]


def test_a_call_that_fails_leaves_the_head_where_it_was(run, sheet, monkeypatch):
    assert fit(run, sheet).ok
    file = sheet.root / "face.json"
    face = json.loads(file.read_text(encoding="utf-8"))
    face["warps"] = [{"at": [[0, -0.9, 5]], "move": [[0, -0.1, 0]], "pinned": [[0, 0, 4.3]], "reach": 1.0}]
    write(file, face)
    write(
        sheet.root / "old.json",
        {"center": sheet.center, "pieces": haircut(), "head": {**face, "given": None}},
    )
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    assert run("character.base", height=6.84).ok
    before = points()

    def stop(*a, **k):
        raise ValueError("解不出来")

    monkeypatch.setattr(reading.solve.Problem, "solve", stop)
    read = run("character.hair_read", sheet="sheet.png", strokes="strokes.json")
    assert not read.ok and "解不出来" in read.message
    assert points() == pytest.approx(before, abs=1e-6)
    assert not run("character.hair_step", recipe="old.json", sheet="nothing.png").ok
    assert points() == pytest.approx(before, abs=1e-6)
    assert "fitted" not in bpy.data.objects["Doll.Head"]


@pytest.mark.parametrize("height, aside, said", [(1.0, 0, "6.84"), (6.84, 2, "原点")])
def test_a_doll_of_another_height_or_in_another_place_is_refused(run, sheet, height, aside, said):
    assert fit(run, sheet).ok
    head = {**json.loads((sheet.root / "face.json").read_text(encoding="utf-8")), "given": None}
    write(sheet.root / "old.json", {"center": sheet.center, "pieces": haircut(), "head": head})
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    assert run("character.base", height=height).ok
    for o in bpy.data.objects:
        o.location.x += aside * (o.parent is None)
    bpy.context.view_layer.update()
    read = run("character.hair_read", sheet="sheet.png", strokes="strokes.json")
    step = run("character.hair_step", recipe="old.json", sheet="sheet.png")
    for told in (fit(run, sheet), read, step):
        assert not told.ok and said in told.message, told.message


@pytest.mark.parametrize("name", HAIR)
def test_dark_and_silver_hair_is_taken_apart_like_blue(run, sheet, name):
    size = []
    for file in ("sheet.png", f"{name}.png"):
        parts = run("character.hair_parts", sheet=file, strokes="strokes.json")
        assert parts.ok, parts.message
        cut = reading.drawing.cut(ops._drawing(file), sheet.told, {})["front"]
        size.append([(cut["label"] == k).sum() for k in range(len(cut["names"]))])
    # The grey fringe of the ink passes for silver and not for blue: much on a lock 14 pixels wide.
    assert size[1] == pytest.approx(size[0], rel=0.25)


def test_locks_that_would_be_nothing_but_outlines_are_not_ok(run, sheet):
    assert fit(run, sheet).ok
    rgb = sheet.rgb.copy()
    half = rgb[:, : MIDDLE["front"]]
    half[np.abs(half / 255 - BLUE).max(2) < 0.2] = 255  # only the ink is left there
    Image.fromarray(rgb).save(sheet.root / "half.png")
    parts = run("character.hair_parts", sheet="half.png", strokes="strokes.json")
    assert not parts.ok and "右侧" in parts.message and ["front", "右侧"] in parts.outputs["empty"]
    read = run("character.hair_read", sheet="half.png", strokes="strokes.json")
    assert not read.ok and "右侧" in read.message and not (sheet.root / "hair.json").exists()


def test_colours_and_boxes_that_miss_the_drawing_are_refused(run, sheet):
    front, colours = {"view": "front", "box": json.dumps(BOXES["front"])}, sheet.told["colours"]
    good = run("character.sheet_parts", sheet="sheet.png", colours=json.dumps(colours), **front)
    assert good.ok and good.outputs["parts"], good.message
    for hair in ([9999, 5], [2, 300], colours["skin"]):
        wrong = {**colours, "hair": hair}
        for op, more in (("sheet_parts", front), ("face_fit", {"views": json.dumps(BOXES)})):
            assert not run(f"character.{op}", sheet="sheet.png", colours=json.dumps(wrong), **more).ok, wrong
    corner = {"view": "front", "box": "[0, 400, 60, 460]"}  # paper and nothing else
    bare = run("character.sheet_parts", sheet="sheet.png", colours=json.dumps(colours), **corner)
    assert not bare.ok and "一束头发也没有" in bare.message
    beside = {"front": [10, -400, 310, -80], "right": BOXES["right"]}
    face = run("character.face_fit", sheet="sheet.png", views=json.dumps(beside), colours=json.dumps(colours))
    assert not face.ok and "front" in face.message and "落在图里" in face.message


def test_sheets_of_blades_are_told_what_they_can_change(run, sheet):
    place(sheet.center, "cut")
    before = ops._coords(bpy.data.objects["Hair.Front"].data.vertices)
    told = run("character.hair_tips", tip='{"hook": 30}')
    assert not told.ok and "Hair.Front" in told.message and "bend" in told.message
    assert (ops._coords(bpy.data.objects["Hair.Front"].data.vertices) == before).all()
    ends, bent = {"2": {"hook": 1, "wavy": True}}, {"bend": 30, "jump": 1}
    wrong = {
        "stage": "mesh",
        "folds": {},
        "ends": ends,
        "sunk": ["1"],
        "together": [["0", "1"]],
        "wiring": bent,
    }
    wrong |= {"edges": {"steep": ["0"], "smeared": ["1"]}, "hold": {"share": 0}, "normals": {"after": 0}}
    known = set(re.findall(r"[a-z]+", str(blade.read(haircut()["Hair.Front"]["blades"])[1][0].keys()))) | {
        "step"
    }
    advice = [w["fix"] for w in ops._verdict(wrong, True)]
    assert len(advice) == 7 and {k for a in advice for k in re.findall("[a-z]+", a)} <= known
    review = run("character.hair_review")
    fixes = [w["fix"] for one in review.outputs["reports"].values() for w in one]
    assert {k for f in fixes for k in re.findall("[a-z]+", f)} <= known, fixes

    write(sheet.root / "blades.json", {"center": sheet.center, "pieces": haircut()})
    fitted = run("character.hair_fit", recipe="blades.json", sheet="sheet.png", seconds=5)
    assert not fitted.ok and "Hair.Front" in fitted.message and "hair_read" in fitted.message


def test_rebuilding_a_piece_leaves_nothing_behind(run, sheet):
    place(sheet.center)
    count = lambda: (len(bpy.data.meshes), len(bpy.data.curves))  # noqa: E731
    before = count()
    for _ in range(3):
        place(sheet.center)
    assert count() == before


def test_a_check_beside_the_picture_says_so(run, sheet):
    place(sheet.center)
    same = {"sheet": "sheet.png", "view": "front", "lines": "lines.json", "zoom": 1}
    above = run("character.hair_check", box="[10, -700, 310, -100]", **same)
    assert not above.ok and "落在图里" in above.message
    over = run("character.hair_check", box="[-30, -20, 310, 330]", **same)
    assert over.ok, over.message
    for o in bpy.data.objects:
        o.location.x += 20 * (o.parent is None)
    write(sheet.root / "blades.json", {"center": sheet.center, "pieces": haircut()})
    step = run("character.hair_step", recipe="blades.json", sheet="sheet.png")
    assert not step.ok and "落在图外" in step.message
