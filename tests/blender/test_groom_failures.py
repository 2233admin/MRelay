"""What an operation leaves behind when it fails, and what it says when it did nothing."""

import json
import struct
import warnings
import zlib
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import groom_rows  # noqa: E402
import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from test_groom_author import call, hair_of, ok, points  # noqa: E402
from test_groom_views import calibrated, lines_of, told  # noqa: E402

empty, folder = test_groom_author.empty, test_groom_views.folder


@pytest.fixture
def head():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1, location=(0, 0, 5))
    obj = bpy.context.object
    obj.name, obj.scale = "Head", (0.8, 1, 1.25)
    bpy.context.view_layer.update()
    return obj


@pytest.fixture
def cap(head, folder):
    calibrated(folder)
    ok("groom.cap", look=False)
    (obj,) = (o for o in bpy.context.scene.objects if "mrelay_block" in o)
    return obj


def state():
    return bpy.context.scene.mrelay_groom


def twin_of(obj):
    """The same mesh in a second object, as Alt+D makes it: the stack refuses that."""
    twin = bpy.data.objects.new("Hair.双", obj.data)
    twin["mrelay_hair"] = obj["mrelay_hair"]
    bpy.context.scene.collection.objects.link(twin)
    return twin


def first_slider():
    from mrelay.character.groom import ops, props

    tool = ops.TOOLS[0]
    key, spec = next(iter(props.SPECS[props.TOOL[tool]]["params"].items()))
    return tool, key, props.slider(tool, key), spec


# ---------------------------------------------------------------- finding 4
def test_a_step_with_a_value_it_does_not_have_is_not_added(cap):
    assert not call("groom.add", tool="SYMMETRY", values=json.dumps({"to": 0})).ok
    assert not len(state().steps)


def test_a_step_is_set_whole_or_not_at_all(cap):
    tool, key, slider, spec = first_slider()
    ok("groom.add", tool=tool)
    was = getattr(state().steps[0], slider)
    new = spec["hi"] if was != spec["hi"] else spec["lo"]
    assert not call("groom.set", index=0, values=json.dumps({key: new}), lock="没有这束").ok
    assert getattr(state().steps[0], slider) == was


@pytest.mark.parametrize("how", ["add", "move", "remove"])
def test_a_stack_that_cannot_run_is_not_changed(cap, how):
    tool = first_slider()[0]
    ok("groom.add", tool=tool)
    ok("groom.add", tool=tool)
    state().steps[0].start = 0.5
    was = [s.start for s in state().steps]
    twin_of(cap)
    values = {"add": {"tool": tool}, "move": {"index": 1, "direction": "UP"}, "remove": {"index": 0}}[how]
    assert not call(f"groom.{how}", **values).ok
    assert [s.start for s in state().steps] == was


def test_a_group_that_could_not_be_added_is_not_there(head):
    from mrelay.character.groom import author

    groom_rows.load("短发")
    was = [g["name"] for g in author.read(bpy.context.scene)["groups"]]
    twin_of(hair_of("前发"))
    assert not call("groom.add_group", part="翘毛").ok
    assert [g["name"] for g in author.read(bpy.context.scene)["groups"]] == was
    assert "Hair.翘毛" not in bpy.data.objects


def test_a_line_that_could_not_be_followed_leaves_no_step(head, folder):
    groom_rows.load("短发")
    calibrated(folder)
    lines, _ = lines_of("前发")
    name = list(lines)[1]
    twin_of(hair_of("前发"))
    assert not call("groom.trace", lock=name, lines=told(lines[name], "front"), look=False).ok
    assert not len(state().steps)


def test_a_view_can_be_held_back_before_there_is_a_version(cap):
    result = call("groom.versus", held="right")
    assert result.ok == (json.loads(state().held or "[]") == ["right"]), result.message
    assert result.ok, result.message


def test_a_view_is_not_held_back_by_a_call_that_failed(cap):
    from mrelay.character.groom import versus

    if shelf := bpy.data.collections.get(versus.SHELF):
        bpy.data.collections.remove(shelf)
    assert not call("groom.versus", held="right", back=True).ok
    assert not json.loads(state().held or "[]")


def test_going_back_to_hair_in_a_layer_that_is_switched_off(cap):
    layer = bpy.data.collections.new("旧")
    bpy.context.scene.collection.children.link(layer)
    for c in list(cap.users_collection):
        c.objects.unlink(cap)
    layer.objects.link(cap)
    bpy.context.view_layer.layer_collection.children["旧"].exclude = True
    name = cap.name
    ok("groom.versus", mark=True)
    ok("groom.versus", back=True)
    assert name in layer.objects


def test_what_was_hidden_stays_hidden_when_going_back(cap):
    name = cap.name
    cap.hide_set(True)
    ok("groom.versus", mark=True)
    ok("groom.versus", back=True)
    assert bpy.data.objects[name].hide_get()


def test_merging_hair_that_cannot_be_hidden(cap):
    layer = bpy.data.collections.new("旧")
    bpy.context.scene.collection.children.link(layer)
    for c in list(cap.users_collection):
        c.objects.unlink(cap)
    layer.objects.link(cap)
    bpy.context.view_layer.layer_collection.children["旧"].exclude = True
    result = call("groom.merge", hide=True)
    assert result.ok == ("头发合并" in bpy.data.objects), result.message


# ---------------------------------------------------------------- findings 5, 7, 8, 12
def test_a_line_in_a_view_that_is_held_back(head, folder):
    groom_rows.load("短发")
    calibrated(folder)
    lines, _ = lines_of("前发")
    name = list(lines)[1]
    state().held = json.dumps(["right"])
    was, line = points(hair_of("前发")), lines[name]["right"][:, :2].copy()
    line[:, 0] += np.linspace(0, 25, len(line))
    result = call("groom.trace", lock=name, lines=json.dumps({"right": line.round(1).tolist()}))
    moved = np.abs(points(hair_of("前发")) - was).max() > 1e-4
    assert result.ok == moved, result.message


@pytest.mark.parametrize("how", ["collection", "object"])
def test_what_is_hidden_is_not_in_the_picture(cap, how):
    from mrelay.character.groom import live, look

    where = live.frame(bpy.context.scene, [])
    many = len(look._things(bpy.context, where)[1])
    layer = bpy.data.collections.new("备份")
    bpy.context.scene.collection.children.link(layer)
    cube = bpy.data.objects.new("挡", bpy.data.meshes.new("挡"))
    s = 4.0
    corners = [(x, y, 5 + z) for x in (-s, s) for y in (-s, s) for z in (-s, s)]
    cube.data.from_pydata(corners, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6)])
    layer.objects.link(cube)
    bpy.context.view_layer.update()
    assert len(look._things(bpy.context, where)[1]) > many
    if how == "object":
        cube.hide_viewport = True
    else:
        bpy.context.view_layer.layer_collection.children["备份"].exclude = True
    bpy.context.view_layer.update()
    assert len(look._things(bpy.context, where)[1]) == many


def test_fitting_a_group_without_a_line_is_no_success(head, folder):
    groom_rows.load("短发")
    calibrated(folder)
    lines, _ = lines_of("前发")
    name = list(lines)[1]
    ok("groom.trace", lock=name, lines=told(lines[name], "front"), look=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = call("groom.fit", group="后发", solve=False)
    assert not result.ok, result.message


@pytest.mark.parametrize("hair", [False, True])
def test_a_hidden_head_can_still_be_lined_up(head, folder, hair):
    path, columns, rows = test_groom_views.sheet_of(folder)
    if hair:
        ok("groom.cap", look=False)
    head.hide_set(True)
    ok("groom.views", path=path, views=json.dumps(columns), rows=json.dumps(rows))


# ---------------------------------------------------------------- findings 10, 11
def test_no_two_locks_get_one_name(cap):
    assert not call("groom.cut", into=json.dumps({"刘海左": [["刘海中", "甲"], 0.4]}), look=False).ok
    assert not call("groom.cut", into=json.dumps({"刘海左": [["甲", "甲"], 0.4]}), look=False).ok
    ok("groom.cut", into=json.dumps({"刘海左": [["甲", "乙"], 0.4]}), look=False)
    names = json.loads(cap["mrelay_hair"])["name"]
    assert len(names) == len(set(names)) and {"甲", "乙"} <= set(names)


def test_a_lock_can_be_split_under_a_small_one(cap):
    spec = {"碎1": {"from": "刘海中", "front": [[400, 220, 14], [405, 260, 12], [410, 300, 4]]}}
    ok("groom.open", locks=json.dumps(spec), look=False)
    ok("groom.cut", into=json.dumps({"刘海中": 3}), look=False)
    assert json.loads(cap["mrelay_block"])["open"]["碎1"]["from"].startswith("刘海中.")


# ---------------------------------------------------------------- finding 15 and the smaller ones
def png16(path, rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\0" + r.tobytes() for r in (rgb * 65535).round().astype(">u2"))
    top = struct.pack(">IIBBBBB", rgb.shape[1], rgb.shape[0], 16, 2, 0, 0, 0)
    parts = chunk(b"IHDR", top) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + parts)


def test_a_picture_has_its_colours_however_deep_it_is(folder):
    from mrelay.character.groom import look
    from mrelay.lookdev.logic import encode_png

    rgb = np.ones((20, 30, 3)) * (0.5, 0.25, 0.75)
    (folder / "8.png").write_bytes(encode_png(rgb, color=True))
    png16(folder / "16.png", rgb)
    assert look._sheet("8.png")[5, 5] == pytest.approx(rgb[5, 5], abs=0.01)
    assert look._sheet("16.png")[5, 5] == pytest.approx(rgb[5, 5], abs=0.01)


def test_what_is_no_picture_is_called_so(head, folder):
    (folder / "bad.png").write_bytes(b"no picture")
    result = call("groom.views", path="bad.png")
    assert not result.ok and "bad.png" in result.message, result.message


def test_a_box_of_a_strange_form_is_refused(cap):
    result = call("groom.look", views="front", box="[400, 0, 401, 20000]")
    assert not result.ok and "MemoryError" not in result.message, result.message


def test_the_head_that_was_taken_is_named(head):
    assert "Head" in ok("groom.cap", look=False).message


def test_finishing_nothing_is_no_success(cap):
    assert not call("groom.finish", look=False).ok


def test_only_changes_are_remembered(head, folder):
    groom_rows.load("短发")
    state().log = ""
    ok("groom.save_preset", path="没改头发.json")
    ok("groom.list")
    assert not state().log
    ok("groom.flip", group="前发")
    assert [r["op"] for r in json.loads(state().log)] == ["groom.flip"]


def test_a_head_is_not_any_word_with_head_in_it(empty):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
    bpy.context.object.name = "Showerhead"
    assert not call("groom.cap", look=False).ok and state().head is None


@pytest.mark.parametrize("name", ["Head", "head_geo", "Head.001", "CharacterHead", "头", "头部"])
def test_a_head_is_known_by_its_name(empty, name):
    from mrelay.character.groom import ops

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
    bpy.context.object.name = name
    ops._guess_skin(bpy.context.scene, state())
    assert state().head is bpy.context.object or state().head == bpy.context.object


# ---------------------------------------------------------------- files and speed
def test_an_old_preset_survives_a_write_that_breaks_off(head, folder, monkeypatch):
    groom_rows.load("短发")
    ok("groom.save_preset", path="我的.json")
    was, real = (folder / "我的.json").read_bytes(), Path.write_text

    def half(self, text, *a, **k):
        real(self, text[: len(text) // 2], *a, **k)
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", half)
    assert not call("groom.save_preset", path="我的.json", overwrite=True).ok
    assert (folder / "我的.json").read_bytes() == was


def test_the_last_version_survives_a_write_that_breaks_off(cap, folder, monkeypatch):
    from mrelay.character.groom import versus

    ok("groom.versus", mark=True)
    was = (folder / versus.KEPT).read_bytes()

    def half(file, **_):
        if hasattr(file, "write"):
            file.write(b"half")
        else:
            Path(file).write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", half)
    assert not call("groom.versus", mark=True).ok
    assert (folder / versus.KEPT).read_bytes() == was


def test_one_sheet_is_read_once(cap, folder, monkeypatch):
    from mrelay.character.groom import look

    calibrated(folder, colours=json.dumps({"hair": [[400, 225]], "skin": [[400, 520]]}))
    ok("groom.versus", mark=True)
    read, real = [], look._sheet
    monkeypatch.setattr(look, "_sheet", lambda p: read.append(p) or real(p))
    ok("groom.versus")
    assert len(read) == 1


def test_one_sheet_is_searched_for_paper_once(monkeypatch):
    from mrelay.character.groom import block, views

    count, real = [], np.median
    monkeypatch.setattr(np, "median", lambda *a, **k: count.append(1) or real(*a, **k))
    seen = {k: views.View(v, 10, 10, 5, "x") for k, v in views.TURN.items()}
    out = block._paper(seen, {"x": np.ones((20, 20, 3))})
    assert set(out) == set(seen) and len(count) == 1
