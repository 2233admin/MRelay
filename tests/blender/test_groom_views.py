"""Hair from drawn views. The drawings are made here from known hair, so what comes back can be checked."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import groom_rows  # noqa: E402
import test_groom_author  # noqa: E402
from test_groom_author import call, hair_of, ok, points  # noqa: E402

empty, head = test_groom_author.empty, test_groom_author.head

SIZE = 40.0  # pixels to a tenth of the height of the head
COLUMN = {"front": 400, "right": 1200, "back": 2000, "left": 2800}


@pytest.fixture
def folder(enabled, monkeypatch):
    from mrelay.blender.prefs import project_root

    root = project_root()
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(test_groom_author, "FOLDER", root)
    bpy.context.scene.pop("mrelay_hair_views", None)
    return root


def sheet_of(folder, name="sheet.png"):
    """Four views of the scene side by side, without perspective, and how to tell the tool where they are."""
    from mrelay.character.groom import author, live, look, store, views
    from mrelay.lookdev.logic import encode_png

    author._place(bpy.context)
    where = live.frame(bpy.context.scene, [])
    things = look._things(bpy.context, where)
    p, tri, owner, names, *_ = things
    scale = 10 * SIZE / store.HEAD
    half, low, high = 400 / scale, -5.0, 2.5
    flat = np.array([[1.0, 0.85, 0.78], [0.5, 0.5, 0.5]] + [[0.55, 0.62, 0.9]] * len(names))
    row = []
    for view in views.TURN:
        v = views.View(views.TURN[view])
        who, depth, _ = views.render(p, tri, owner, v, (-half, low, half, high), 800)
        rgb = flat[np.maximum(who, 0)]
        rgb[who < 0] = 1
        rgb[views.edges(who, depth)] = 0.1
        row.append(rgb)
    (folder / name).write_bytes(encode_png(np.concatenate(row, 1), color=True))
    state = bpy.context.scene.mrelay_groom
    skin = (store.skin(state.head)[0] - where.middle) * where.scale + store.MIDDLE
    spots = views.marks(skin)
    rows = {k: (high - (spots[k] - store.MIDDLE[2])) * scale for k in ("chin", "crown")}
    nose = (spots["front"] - store.MIDDLE[1]) * scale
    return name, {**COLUMN, "right": 1200 + nose, "left": 2800 - nose}, rows


def calibrated(folder, **more):
    path, columns, rows = sheet_of(folder)
    return ok("groom.views", path=path, views=json.dumps(columns), rows=json.dumps(rows), **more)


def lines_of(group):
    """The middle of every lock of a group as the four views show it."""
    from mrelay.character.groom import author, live, store, views

    seen, _ = views.load(bpy.context.scene[author.VIEWS])
    obj = hair_of(group)
    x = store.read(obj)
    p = live.frame(bpy.context.scene, []).into(obj, x[0])
    return {
        name: {k: views.lock_in(v, x, p, i) for k, v in seen.items()} for i, name in enumerate(x[5]["name"])
    }, p


def told(lines, *names, wide=True):
    return json.dumps({k: lines[k][:, : 3 if wide else 2].round(1).tolist() for k in names})


def test_a_sheet_lies_over_the_head_it_was_drawn_from(head, folder):
    from mrelay.character.groom import author, store, views

    groom_rows.load("短发")
    result = calibrated(folder, colours=json.dumps({"hair": [[400, 225]], "skin": [[400, 520]]}))
    assert (folder / result.outputs["picture"]).is_file()
    for v in result.outputs["pixels_per_head"].values():
        assert v == pytest.approx(10 * SIZE, rel=0.01)
    seen, _ = views.load(bpy.context.scene[author.VIEWS])
    assert [seen[k].x for k in views.TURN] == pytest.approx([400, 1200, 2000, 2800], abs=1.5)
    assert store.HEAD * seen["back"].scale == pytest.approx(10 * SIZE, rel=0.01)
    result = ok("groom.look")
    assert (folder / result.outputs["picture"]).is_file()
    for view in views.TURN:  # the model against its own picture
        assert result.outputs["views"][view]["overlap"] > 0.95, (view, result.message)
    ok("groom.set_params", group="后发", values='{"show": false}')
    result = ok("groom.look")
    assert result.outputs["views"]["back"]["overlap"] < 0.9
    assert result.outputs["views"]["back"]["missing"]


def test_what_is_told_wrong_is_said(head, folder):
    groom_rows.load("短发")
    path, columns, rows = sheet_of(folder)
    plain = ok("groom.views", path=path)
    assert plain.outputs["size"][0] == 3200
    assert not call("groom.look", box="[0,0,10,10]").ok
    assert not call("groom.draw", points='{"front": [[1,2],[3,4]]}', space="VIEW").ok  # nothing laid down yet
    assert not call("groom.views", path=path, views=json.dumps(columns), rows='{"chin": 400}').ok
    assert not call("groom.views", path=path, views='{"vorn": 3}', rows=json.dumps(rows)).ok
    assert not call(
        "groom.views", path=path, views=json.dumps(columns), rows='{"chin": 100, "crown": 500}'
    ).ok
    middle = (rows["chin"] + rows["crown"]) / 2
    odd = {**rows, str(float(head.location.z)): middle + 60}
    result = ok("groom.views", path=path, views=json.dumps(columns), rows=json.dumps(odd))
    assert "对不到一起" in result.message
    assert not call("groom.draw", points='{"front": [[1,2]]}', space="VIEW").ok
    assert not call("groom.draw", points='{"left45": [[1,2],[3,4]]}', space="VIEW").ok


@pytest.mark.parametrize(
    ("style", "group", "pair"), [("短发", "前发", ("front", "right")), ("长直", "后发", ("back", "right"))]
)
def test_two_views_give_the_lock_back(head, folder, style, group, pair):
    groom_rows.load(style)
    calibrated(folder)
    lines, _ = lines_of(group)
    ok("groom.delete", group="整头")
    for line in lines.values():
        ok(
            "groom.draw",
            group="照图" if hair_there("照图") else "",
            part=group,
            points=told(line, *pair),
            space="VIEW",
            keep=9,
        )
        if not hair_there("照图"):
            ok("groom.set_params", group=group, values='{"name": "照图"}')
    again, _ = lines_of("照图")
    worst = {}
    for was, now in zip(lines.values(), again.values(), strict=True):
        from mrelay.character.groom import views

        for k in views.TURN:  # the two views nobody told it about as well
            off = views.apart(was[k], now[k])
            worst[k] = max(worst.get(k, 0), off["mean"] / (10 * SIZE))
            wide = off["wide"]
            assert 0.6 < wide < 1.6, (k, wide)
    assert max(worst.values()) < 0.03, worst


def hair_there(group):
    return f"Hair.{group}" in bpy.data.objects


def test_one_view_lies_on_the_guide(head, folder):
    from mrelay.character.groom import views

    groom_rows.load("短发")
    calibrated(folder)
    lines, _ = lines_of("前发")
    ok("groom.delete", group="整头")
    line = lines["前发·3"]
    result = ok("groom.draw", part="前发", points=told(line, "front"), space="VIEW", name="一")
    now = lines_of(result.outputs["group"])[0]["一"]
    assert views.apart(line["front"], now["front"])["mean"] < 0.02 * 10 * SIZE
    assert (
        points(hair_of(result.outputs["group"]))[:, 1].mean() < head.location.y
    )  # in front, towards the eye
    result = ok("groom.draw", part="后发", points=told(line, "front"), space="VIEW", behind=True)
    assert points(hair_of(result.outputs["group"]))[:, 1].mean() > head.location.y


def test_the_correction_brings_locks_back_to_their_lines(head, folder):
    groom_rows.load("短发")
    calibrated(folder)
    lines, _ = lines_of("前发")
    ok("groom.delete", group="前发")
    for name, line in lines.items():
        ok(
            "groom.draw",
            group="新" if hair_there("新") else "",
            part="前发",
            points=told(line, "front", "right"),
            space="VIEW",
            name=f"{name}新",
        )
        if not hair_there("新"):
            ok("groom.set_params", group="前发", values='{"name": "新"}')
    ok("groom.set_params", group="新", values='{"hair.shift_x": 8}')  # somebody moved all of it aside
    before = ok("groom.look").outputs["locks"]
    assert before[0]["share"] > 0.03
    result = ok("groom.fit", group="新", solve=False, rounds=3)
    assert result.outputs["after"] < 0.4 * result.outputs["before"], result.message
    assert "像素" in result.message
