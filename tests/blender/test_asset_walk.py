# SPDX-License-Identifier: GPL-3.0-only
"""A whole figure: covered at once, then made real step by step."""

import json
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from mrelay.asset import walk  # noqa: E402
from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.vision import photo, sheaf  # noqa: E402

HIGH = 200
AT = {"middle": 100.0, "ground": 210.0, "high": float(HIGH), "top": 10.0}


def layer(there, colour):
    return np.dstack([np.broadcast_to(colour, (*there.shape, 3)), there.astype(float)])


@pytest.fixture
def pack(tmp_path, monkeypatch):
    monkeypatch.setattr(prefs, "project_root", lambda: tmp_path)
    monkeypatch.setattr(prefs, "project_file", lambda p: tmp_path / p)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    y, x = np.mgrid[:220, :200] + 0.5
    views = {}
    for side, wide in (("front", 1.0), ("left", 0.6)):
        parts = {
            "head": layer(np.hypot((x - 100) / wide, y - 40) < 30, (0.9, 0.7, 0.6)),
            "skirt": layer((abs(x - 100) < wide * (y - 60) * 0.4) & (y > 70) & (y < 210), (0.1, 0.1, 0.4)),
        }
        sheet = np.ones((220, 200, 3))
        for q in parts.values():
            sheet = np.where(q[..., 3:] > 0, q[..., :3], sheet)
        ids = {"head": 1, "skirt": 2}
        raw = sheaf.bound(sheet, sheet.min(2) < 1, parts, list(parts), ids, AT, side)
        (tmp_path / "pack" / side).mkdir(parents=True)
        (tmp_path / "pack" / side / f"{side}.exr").write_bytes(raw)
        (tmp_path / "pack" / side / "picture.png").write_bytes(photo.encode_png(sheet, color=True))
        views[side] = {
            "parts": {n: {} for n in parts},
            "frame": AT,
            "exr": f"{side}/{side}.exr",
            "picture": f"{side}/picture.png",
        }
    cards = {
        n: {"unit": "身高", "size": {"z": h}, "at": {"z": z}, "colours": {"paints": [{"base": c}]}}
        for n, h, z, c in (("head", 0.3, 0.85, "#E6B399"), ("skirt", 0.7, 0.35, "#1A1A66"))
    }
    told = {"views": views, "cards": cards, "ids": {"head": 1, "skirt": 2}}
    (tmp_path / "pack" / "manifest.json").write_text(json.dumps(told, ensure_ascii=False), "utf-8")
    return tmp_path


def run(ident, **values):
    return REGISTRY.invoke(ident, values, bpy.context, actor="test", project_root=prefs.project_root())


def test_a_figure_is_covered_and_then_made_real(pack):
    first = run("asset.cover", name="doll", pack="pack", height=2.0)
    assert first.ok and first.outputs["made"] == ["head", "skirt"], first.message
    skirt = bpy.data.objects["Cover.skirt"]
    assert skirt.dimensions.z == pytest.approx(1.4, abs=0.05)
    assert skirt.dimensions.y == pytest.approx(0.6 * skirt.dimensions.x, rel=0.08)

    early = run("asset.walk", name="doll", seen="比例和原画一致")
    assert not early.ok and "看新图" in early.message
    shown = run("asset.walk", name="doll")
    assert shown.ok and not shown.outputs["missing"], shown.message
    picture = photo.load(shown.outputs["picture"])[..., :3]
    assert picture.shape[:2] == (3 * walk.PANE[0], 4 * walk.PANE[1])
    tall, wide = walk.PANE
    drawn, made = (picture[k * tall : (k + 1) * tall, :wide].min(2) < 0.9 for k in (0, 1))
    assert (drawn & made).sum() / (drawn | made).sum() > 0.9  # one scale, one place
    assert run("asset.walk", name="doll", seen="比例和原画一致").outputs["step"] == "head"

    run("asset.walk", name="doll")
    stuck = run("asset.walk", name="doll", seen="脸型对了，眼睛的高低也对")
    assert not stuck.ok and "head" in stuck.message
    bpy.ops.mesh.primitive_uv_sphere_add(segments=6, ring_count=4, radius=0.3, location=(0, 0, 1.7))
    bpy.context.object.name = "Fan"
    run("asset.walk", name="doll", made='{"head": ["Fan"]}')
    refused = run("asset.walk", name="doll", seen="脸型对了，眼睛的高低也对")
    assert not refused.ok and "布线" in refused.message
    bpy.data.objects.remove(bpy.data.objects["Fan"])
    bpy.ops.mesh.primitive_cube_add(size=0.6, location=(0, 0, 1.7))
    bpy.context.object.name = "Real"
    after = run("asset.walk", name="doll", made='{"head": ["Real"]}')
    assert after.ok and after.outputs["covers"] == ["skirt"] and "Cover.head" not in bpy.data.objects
    for step in ("head", "head", "hair"):
        assert run("asset.walk", name="doll", seen="脸型对了，眼睛的高低也对").outputs["step"] == step
    again = run("asset.cover", name="doll", pack="pack", height=2.0)
    assert again.outputs["made"] == ["skirt"]  # the real head stays

    bpy.data.objects.remove(bpy.data.objects["Real"])
    assert run("asset.walk", name="doll").outputs["missing"] == ["head"]


def test_painted_vertices_and_the_close_look_are_shown(pack):
    run("asset.cover", name="doll", pack="pack", height=2.0)
    shown = run("asset.walk", name="doll", near="head")
    assert shown.outputs["off"] == [] and shown.outputs["near_parts"] == ["head"]
    before = photo.load(shown.outputs["near"])[..., :3]
    size = walk.NEAR
    assert before.shape[:2] == (4 * size, 4 * size)
    drawn, made = (before[k * size : (k + 1) * size, :size].min(2) < 0.9 for k in (0, 1))
    assert (drawn != made).mean() < 0.03  # the same place at the same scale

    obj = bpy.data.objects["Cover.head"]
    layer = obj.data.color_attributes.new("Paint", "FLOAT_COLOR", "POINT")
    layer.data.foreach_set("color", np.tile([1.0, 0, 0, 1], len(obj.data.vertices)))
    material = obj.data.materials[0]
    material.node_tree.nodes.new("ShaderNodeVertexColor").layer_name = "Paint"
    grey = photo.load(run("asset.walk", name="doll", near="head").outputs["near"])[..., :3]
    assert np.ptp(grey[size + size // 2, size // 2]) < 0.01  # no colour until the clay is right
    state = pack / "assets" / "doll" / "walk.json"
    state.write_text(json.dumps(json.loads(state.read_text("utf-8")) | {"step": "surface"}), "utf-8")
    after = photo.load(run("asset.walk", name="doll", near="head").outputs["near"])[..., :3]
    middle = after[size + size // 2, size // 2]
    assert middle[0] > 0.5 and middle[1] < 0.05

    obj.scale = 0.4, 1, 1
    worst = run("asset.walk", name="doll").outputs["off"][0]
    assert worst[0] == "head" and worst[2] > 0.3


def test_the_large_drawing_of_the_head_is_laid_on_the_figure(tmp_path, monkeypatch):
    """The head of the figure has a neck, the large one has none; from the side the large one is less deep."""
    y, x = np.mgrid[:1000, :400] + 0.5
    head = np.hypot((x - 200) / 0.8, y - 100) < 60
    deep = np.hypot((x - 210) / 1.1, y - 100) < 60
    neck = (abs(x - 200) < 20) & (y > 100) & (y < 200)
    v, u = np.mgrid[:900, :900] + 0.5
    skins = {
        "front": head | neck,
        "left": deep | neck,
        "face": np.hypot((u - 450) / 0.8, v - 450) < 400,
        "faceleft": np.hypot((u - 450) / 0.9, v - 450) < 400,
    }
    body = {"ground": 1000.0, "top": 0.0, "middle": 200.0, "high": 1000.0}
    near = {"ground": 850.0, "top": 50.0, "middle": 450.0, "high": 800.0}
    told = {"views": {q: {"frame": near if "face" in q else body} for q in skins}}
    monkeypatch.setattr(walk, "_flat", lambda home, folder, told, side: (None, None, skins[side]))
    at = walk._head_at(None, None, told)
    size, chin, shift = at["front"]
    assert (size, chin, shift) == (pytest.approx(0.12, abs=0.003), pytest.approx(0.84, abs=0.004), 0)
    assert at["left"][2] == pytest.approx((210 - 66 - 200) / 1000 + 0.9 * 0.06, abs=0.003)


def test_references_for_the_wires_are_shown_and_leave_nothing_behind(pack):
    before = len(bpy.data.objects), len(bpy.data.meshes)
    seen = run("asset.wires", at="eye")
    assert seen.ok, seen.message
    picture = photo.load(seen.outputs["pictures"]["eye"])[..., :3]
    rows = len(seen.outputs["references"])
    assert picture.shape[:2] == (rows * 720, 4 * 720) and rows >= 3
    assert all(picture[k * 720 : (k + 1) * 720].min() < 0.2 for k in range(rows))  # wires in every row
    human = seen.outputs["references"]["human"]
    assert human["quads"] == 1 and min(human["eye_L"], human["eye_R"], human["mouth"]) >= 3
    lady = seen.outputs["references"]["lady"]
    assert lady["faces"] < 2500 and min(lady["eye_L"], lady["eye_R"], lady["mouth"]) >= 3
    assert (len(bpy.data.objects), len(bpy.data.meshes)) == before


def test_parts_made_apart_are_joined(pack):
    def alone(part, file):
        """Somebody makes one part in their own copy of the covered figure."""
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
        run("asset.cover", name="doll", pack="pack", height=2.0)
        bpy.ops.mesh.primitive_cube_add(size=0.4)
        bpy.context.object.name = f"Real.{part}"
        run("asset.walk", name="doll", made=json.dumps({part: [f"Real.{part}"]}))
        bpy.data.libraries.write(str(pack / file), set(bpy.data.objects))

    alone("head", "a.blend")
    alone("skirt", "b.blend")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    run("asset.cover", name="doll", pack="pack", height=2.0)
    twice = run("asset.join", files="a.blend,a.blend")
    assert not twice.ok and "一件只能" in twice.message and len(bpy.data.objects) == 2
    joined = run("asset.join", files="a.blend, b.blend")
    assert joined.ok and set(joined.outputs["made"]) == {"head", "skirt"}, joined.message
    assert len(bpy.data.objects) == 2
    seen = run("asset.walk", name="doll")
    assert seen.outputs["covers"] == [] and seen.outputs["missing"] == []
    rows = [json.loads(q) for q in (pack / "assets" / "doll" / "tries.jsonl").read_text("utf-8").splitlines()]
    assert [r["try"] for r in rows] == [1, 2, 3] and rows[-1]["covers"] == 0
    assert run("asset.said", name="doll", number=3, good=False, words="方的，不像").ok


def test_a_part_that_is_not_there_yet_leaves_its_rows_empty():
    nothing = np.empty((0, 3, 3)), np.empty((0, 3)), np.empty(0, int), np.empty((0, 3), bool)
    seen = walk._seen(nothing, (0, 0, 0.5, 100, 80, 60))
    assert all((q == 0.96).all() for q in seen["clay"]) and not any(
        q.any() for q in seen["lines"] + seen["wires"]
    )


def test_an_eye_too_near_the_nose_is_found():
    from mrelay.asset import checks, wires_ops

    known = wires_ops._known()["maid"]
    points, faces = wires_ops._reference(known)
    far = known["eye"][2] - known["chin"]
    for flat, good in ((1.0, True), (0.6, False)):  # the same face, pressed flat from the front
        mesh = bpy.data.meshes.new("Face")
        mesh.from_pydata((points * [1, flat, 1]).tolist(), [], [list(f) for f in faces])
        obj = bpy.data.objects.new("Face", mesh)
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        assert far > 0 and (wires_ops.eye_back([obj], known) > checks.BY_CODE["EYE_FORWARD"].gate) is good
        bpy.data.objects.remove(obj)


def test_an_ear_that_was_stuck_on_is_found():
    from mrelay.asset import checks, wires

    marks = {"eye": [0.3, -1.0, 0.0], "chin": -1.0}
    found = []
    for soft in (0.3, 0.01):  # a bump on the side of a wall: rising gently, or straight out of it
        y, z = np.meshgrid(np.linspace(-1, 1, 81), np.linspace(-1, 1, 81))
        up = np.clip((0.35 + soft - np.hypot(y, z)) / soft, 0, 1)
        out = 1 + 0.3 * up * up * (3 - 2 * up)
        points = np.concatenate([np.stack([out, y, z], 2).reshape(-1, 3), [[0, -1.2, 0]]])
        at = np.arange(81 * 81).reshape(81, 81)
        faces = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], 2).reshape(-1, 4)
        found.append(wires.creases(points, faces.tolist(), marks)[0])
    assert found[0] < checks.BY_CODE["EAR_CREASE"].gate < found[1]


def test_history_goes_back_by_parts_and_keeps_everything(pack):
    run("asset.cover", name="doll", pack="pack", height=2.0)
    run("asset.walk", name="doll")
    assert run("asset.keep", name="doll", note="没动").outputs["number"] == 1  # nothing new to keep
    head = next(o for o in bpy.data.objects if o["mrelay_part"] == "head")
    skirt = next(o for o in bpy.data.objects if o["mrelay_part"] == "skirt")
    skirt.parent = head
    before = head.name, [tuple(q.co) for q in head.data.vertices]
    head.data.vertices[0].co.x += 0.1
    skirt.data.vertices[0].co.x += 0.2
    wide = skirt.data.vertices[0].co.x
    assert run("asset.keep", name="doll", note="两件都改").outputs["number"] == 2
    head.data.vertices[0].co.x += 0.5  # never kept by hand
    count = len(bpy.data.objects)
    gone = run("asset.back", name="doll", number=1, parts="head")
    assert gone.ok and gone.outputs["changed"] == ["head"] and len(bpy.data.objects) == count
    head = bpy.data.objects[before[0]]
    assert [tuple(q.co) for q in head.data.vertices] == before[1]
    skirt = next(o for o in bpy.data.objects if o["mrelay_part"] == "skirt")
    assert skirt.data.vertices[0].co.x == wide and skirt.parent == head
    whole = run("asset.back", name="doll", number=3)  # the state that only the way back had kept
    head = bpy.data.objects[before[0]]
    assert whole.ok and abs(head.data.vertices[0].co.x - before[1][0][0] - 0.6) < 1e-5
    from mrelay.asset import moments_ops

    pair = moments_ops.walk._tagged()[0]
    both = [o for q in pair.values() for o in q]
    assert moments_ops._version(both) == moments_ops._version(both[::-1])
    page = run("asset.play", name="doll")
    text = (pack / "assets" / "doll" / "回放.html").read_text("utf-8")
    assert len(page.outputs["moments"]) == 5 and "/*DATA*/" not in text and text.count("data:image/png") >= 15
    for file in (pack / "assets" / "doll" / "moments").glob("*_marks.png"):
        file.rename(file.with_suffix(".old"))  # as if kept before there were marks
    size = len(bpy.data.user_map())
    assert (
        "补了线框" in run("asset.play", name="doll", fill=True).message and len(bpy.data.user_map()) == size
    )
    for file in (pack / "assets" / "doll" / "moments").glob("*_marks.old"):
        assert file.read_bytes() == file.with_suffix(".png").read_bytes()
    assert (
        not run("asset.back", name="doll", number=99).ok
        and not run("asset.back", name="doll", number=1, parts="x").ok
    )
    cuts = run("asset.section", name="doll", parts="head", against=1)
    assert cuts.ok and len(bpy.data.objects) == count and cuts.outputs["sizes"]["50% up"][0] > 0


def test_the_live_page_goes_back_on_the_main_thread(pack, monkeypatch):
    import json
    import threading
    import time
    import urllib.request

    from mrelay.agent import mcp_ops
    from mrelay.asset import live_ops

    assert not run("asset.watch", name="doll").ok
    run("asset.cover", name="doll", pack="pack", height=2.0)
    run("asset.walk", name="doll")
    head = next(o for o in bpy.data.objects if o["mrelay_part"] == "head")
    name, before = head.name, head.data.vertices[0].co.x
    head.data.vertices[0].co.x += 0.3
    monkeypatch.setattr(prefs, "permission_tier", lambda: "自动执行")
    url = REGISTRY.invoke("asset.watch", {"name": "doll"}, bpy.context, actor="human").outputs["url"]
    address, token = url.split("#")
    got = []

    def page():
        call = urllib.request.Request(
            address + "back", b'{"number": 1}', {"Authorization": f"Bearer {token}"}
        )
        got.append(json.loads(urllib.request.urlopen(call, timeout=30).read()))

    def asked():
        asking = threading.Thread(target=page)
        asking.start()
        until = time.monotonic() + 20
        while asking.is_alive() and time.monotonic() < until:
            mcp_ops._runner.drain()
            time.sleep(0.01)
        return got.pop()

    answer = asked()
    assert answer["ok"], answer
    assert abs(bpy.data.objects[name].data.vertices[0].co.x - before) < 1e-6
    assert run("asset.watch", name="doll").outputs["url"] == url  # the page that is open stays good
    refused = asked()  # an agent has the key now: its own permissions hold
    assert not refused["ok"] and "侧栏" in refused["message"], refused
    again = REGISTRY.invoke("asset.watch", {"name": "doll"}, bpy.context, actor="human").outputs["url"]
    assert again != url and live_ops._by == "human"  # opened by a person: a new key
    assert run("asset.unwatch").ok and live_ops._service is None
    with pytest.raises(OSError):
        urllib.request.urlopen(again.split("#")[0], timeout=2)
    run("asset.watch", name="doll")
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    assert live_ops._service is None  # another file, another figure


def test_the_sidebar_plays_without_touching_the_scene(pack, enabled):
    from types import SimpleNamespace

    from test_ui import Layout, new_log

    from mrelay.ui import history

    def drawn():
        log = new_log()
        history.MRELAY_PT_production_history.draw(SimpleNamespace(layout=Layout(log)), bpy.context)
        return log

    assert drawn()["labels"] == ["还没有存过的步"]
    run("asset.cover", name="doll", pack="pack", height=2.0)
    run("asset.walk", name="doll")
    head = next(o for o in bpy.data.objects if o["mrelay_part"] == "head")
    head.data.vertices[0].co.x += 0.3
    run("asset.keep", name="doll", note="拉宽")
    assert "拉宽" in drawn()["labels"]
    (shown,) = history._previews[0].values()  # icons have no number without a window, the picture is there
    assert tuple(shown.image_size) == (215, 260) and len(set(shown.image_pixels_float[:])) > 4
    bpy.ops.mrelay.playback(action="PREV")
    log = drawn()
    back = next(p for i, _, p in log["ops"] if i == "mrelay.asset_back")
    assert back.values == {"name": "doll", "number": 1} and history.now()[2] == 0
    bpy.ops.mrelay.playback(action="PLAY")
    assert history._beat() is None and history.now()[2] == 1 and not history._shown["playing"]


def part(name):
    return next(o for o in bpy.context.scene.objects if o.get("mrelay_part") == name)


@pytest.fixture
def push():
    """An operation that moves a point of a part."""
    from mrelay.core.ops import Operation, Param, Result

    def move(ctx, v):
        part(v["part"]).data.vertices[0].co.x += 0.1
        if v["fail"]:
            raise ValueError("坏了 D:/secret place/x/y.png")
        return Result(True, "挪了")

    params = (
        Param("part", "str", "x", required=True),
        Param("fail", "bool", "x", default=False),
        Param("token", "str", "x", default=""),
    )
    REGISTRY.add(Operation("test.push", "推一点", "x", move, params=params))
    yield lambda **v: run("test.push", **v)
    REGISTRY._ops.pop("test.push")


def test_everything_that_was_done_is_recorded(pack, push, enabled):
    from mrelay.asset import moments, record

    home = pack / "assets" / "doll"
    push_free = not (home / record.FILE).exists()
    run("asset.cover", name="doll", pack="pack", height=2.0)
    run("asset.walk", name="doll")
    push(part="head", token="abcd")
    push(part="head", fail=True)
    run("asset.keep", name="doll", note="头")
    rows = record.read(home)
    assert push_free and [r["op"] for r in rows] == [
        "asset.cover",
        "asset.walk",
        "test.push",
        "test.push",
        "asset.keep",
    ]
    assert rows[0]["changed"] == ["head", "skirt"] and rows[1]["changed"] == [] and rows[1]["to"] == 1
    assert rows[2]["changed"] == ["head"] and rows[2]["params"]["token"] == "***" and rows[2]["to"] == 2
    assert not rows[3]["ok"] and "y.png" in rows[3]["said"] and "secret" not in rows[3]["said"]
    assert str(pack) not in (home / record.FILE).read_text("utf-8")
    assert "outside" not in moments.read(home)[-1]

    part("skirt").data.vertices[0].co.x += 0.1  # a script without the tool
    push(part="head")
    kept = run("asset.keep", name="doll", note="头和裙子")
    assert kept.outputs["outside"] == ["skirt"] == moments.read(home)[-1]["outside"]
    part("skirt").data.vertices[0].co.x += 0.1
    from mrelay.asset import recorder

    recorder._forget()  # as if the scene had been saved and opened again
    assert run("asset.keep", name="doll", note="又改").outputs["outside"] == ["skirt"]
    back = run("asset.back", name="doll", number=1)
    assert back.ok and "outside" not in moments.read(home)[-1]


def test_work_goes_on_from_the_last_good_moment(pack, push):
    from mrelay.asset import moments

    home = pack / "assets" / "doll"
    run("asset.cover", name="doll", pack="pack", height=2.0)
    run("asset.walk", name="doll")
    assert "还没有人说过好" in run("asset.back", name="doll").message
    liked = [tuple(q.co) for q in part("head").data.vertices]
    versions = moments.read(home)[-1]["parts"]
    run("asset.said", name="doll", number=1, good=True, words="这版就行")
    push(part="head")
    run("asset.walk", name="doll")
    run("asset.said", name="doll", number=2, good=False, words="头歪了")

    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    refused = run("asset.cover", name="doll", pack="pack", height=2.0)
    assert not refused.ok and "第 1 步有人说过好" in refused.message and not bpy.context.scene.objects
    on = run("asset.back", name="doll")
    assert on.ok and [tuple(q.co) for q in part("head").data.vertices] == liked
    assert on.outputs["step"] == "cover" and on.outputs["parts"] == ["head", "skirt"]
    assert on.outputs["said"]["words"] == "头歪了" and on.outputs["failed"] is None
    assert moments.read(home)[-1]["parts"] == versions
    assert (
        run("asset.cover", name="doll", pack="pack", height=2.0).ok is False
    )  # covers only, and one is liked

    count = len(moments.read(home))
    assert run("asset.cover", name="doll", pack="pack", height=2.0, anew=True).ok
    assert (
        len(moments.read(home)) >= count
        and json.loads((home / "walk.json").read_text("utf-8"))["step"] == "cover"
    )
    assert run("asset.cover", name="doll", pack="pack", height=2.0).ok  # the new start is not stopped again

    bpy.context.scene["mrelay_asset"] = "other"
    assert "换个空场景" in run("asset.back", name="doll", number=1).message


def test_parts_that_were_to_stay_are_named_with_the_way_back(pack, push):
    run("asset.cover", name="doll", pack="pack", height=2.0)
    run("asset.walk", name="doll")
    assert not run("asset.only", name="doll", parts="wing").ok
    assert run("asset.only", name="doll", parts="head").outputs == {"parts": ["head"], "from": 1}
    push(part="head")
    assert "strayed" not in run("asset.walk", name="doll").outputs
    push(part="skirt")
    kept = run("asset.keep", name="doll", note="x")
    assert kept.outputs["strayed"] == ["skirt"] and "asset.back number=1 parts=skirt" in kept.message
    assert run("asset.walk", name="doll").outputs["strayed"] == ["skirt"]
    assert run("asset.back", name="doll", **kept.outputs["undo"]).ok
    assert "strayed" not in run("asset.walk", name="doll").outputs
    assert run("asset.only", name="doll").ok
    push(part="skirt")
    assert "strayed" not in run("asset.walk", name="doll").outputs


def test_the_history_is_written_as_a_film(pack, push):
    assert not run("asset.film", name="doll").ok
    run("asset.cover", name="doll", pack="pack", height=2.0)
    run("asset.walk", name="doll")
    push(part="head")
    run("asset.keep", name="doll", note="头")
    size, here = len(bpy.data.user_map()), bpy.context.scene.name
    film = run("asset.film", name="doll", seconds=0.6)
    assert film.ok and film.outputs["moments"] == 2, film.message
    assert Path(film.outputs["film"]).read_bytes()[4:8] == b"ftyp"
    assert len(bpy.data.user_map()) == size and bpy.context.scene.name == here


@pytest.mark.parametrize("levels", [1, 2, 3])
@pytest.mark.parametrize("make", ["primitive_cube_add", "primitive_uv_sphere_add", "primitive_plane_add"])
def test_wires_are_those_that_were_modelled(make, levels):
    from mrelay.asset import walk

    bpy.ops.wm.read_homefile(use_empty=True)
    getattr(bpy.ops.mesh, make)(**({"segments": 8, "ring_count": 5} if "sphere" in make else {}))
    obj = bpy.context.object
    modifier = obj.modifiers.new("smooth", "SUBSURF")
    modifier.levels, modifier.subdivision_type = (
        levels,
        "SIMPLE",
    )  # so that the small ones stay on the large ones
    bpy.context.view_layer.update()
    smoothed = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = smoothed.data
    mine = walk._own_edges(obj, mesh)
    assert mine.sum() == len(obj.data.edges) * 2**levels
    spots = [v.co for v in obj.data.vertices]
    ends = [(spots[e.vertices[0]], spots[e.vertices[1]]) for e in obj.data.edges]
    for edge, own in zip(mesh.edges, mine, strict=True):
        middle = (mesh.vertices[edge.vertices[0]].co + mesh.vertices[edge.vertices[1]].co) / 2
        off = min((middle - a).length + (middle - b).length - (a - b).length for a, b in ends)
        assert (off < 1e-5) == own
