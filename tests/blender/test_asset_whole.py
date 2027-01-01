# SPDX-License-Identifier: GPL-3.0-only
"""What no picture of a whole figure tells. The gates were set on real figures; these are small."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from mrelay.asset import whole  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402


def drum(r, low=0.0, high=1.0, n=48, rows=12, wave=0.0):
    """An open skirt: (points, triangles). `wave` lets it swing in and out."""
    turn, up = np.meshgrid(np.arange(n) / n * 2 * np.pi, np.linspace(0, 1, rows))
    wide = (r + wave * np.cos(6 * turn)).ravel()
    p = np.stack(
        [wide * np.cos(turn.ravel()), wide * np.sin(turn.ravel()), low + (high - low) * up.ravel()], 1
    )
    i, j = np.meshgrid(np.arange(n), np.arange(rows - 1))
    a, b = (j * n + i).ravel(), (j * n + (i + 1) % n).ravel()
    return p, np.concatenate([np.stack([a, b, b + n], 1), np.stack([a, b + n, a + n], 1)])


def ball(at, size, n=16):
    p, t = drum(1.0, n=n, rows=n)
    lean = (p[:, 2] - 0.5) * np.pi * 0.98
    p = np.stack([p[:, 0] * np.cos(lean), p[:, 1] * np.cos(lean), np.sin(lean)], 1)
    return p * size + at, t


def petal(at, size):
    """Pointed at both ends and folded along the middle."""
    p, t = ball((0, 0, 0), 1.0)
    p[:, 0] *= (1 - np.abs(p[:, 2])) ** 1.2
    p[:, 1] = 0.15 * p[:, 1] + 0.4 * np.abs(p[:, 0])
    return p * size + at, t


def codes(told, meshes):
    return {(c, of): round(v, 3) for c, v, of, _ in whole.measured(told, meshes)[0]}


def test_a_ball_however_flat_is_a_ball_and_a_petal_is_not():
    assert whole.plain(ball((1, 2, 3), (0.5, 0.1, 0.3))[0])[0] == "球"
    assert whole.plain(petal((1, 2, 3), 0.4)[0])[0] == ""
    assert whole.plain(drum(1.0)[0])[0] == ""
    box = np.array([[x, y, z] for x in (0, 1) for y in (0, 3) for z in (0, 2)], float)
    assert whole.plain(box)[0] == "方块"


def test_a_flower_of_balls_is_told_but_not_its_round_heart():
    meshes = {
        "Skirt": drum(0.3),
        "Petal.0": ball((0.3, 0, 0.5), (0.02, 0.05, 0.05)),
        "Petal.1": ball((0.3, 0, 0.6), (0.02, 0.05, 0.05)),
        "Heart": ball((0.3, 0, 0.55), 0.03),
    }
    told = {"裙": "Skirt", "花瓣": ["Petal.*"], "花心": {"objects": "Heart", "round": True}}
    found = codes(told, meshes)
    assert found["PART_BALL", "花瓣"] == 1 and found["PART_BALL", "裙"] == 0
    assert ("PART_BALL", "花心") not in found


def test_a_part_that_is_not_there_and_two_layers_in_one_mesh_are_told():
    found = codes({"白裙": "Skirt", "荷叶": "Skirt", "飘带": "Ribbon*"}, {"Skirt": drum(0.3)})
    assert found["PART_MISSING", "飘带"] == 1 and found["PART_MISSING", "白裙"] == 0
    assert found["LAYER_SHARED", "白裙"] == found["LAYER_SHARED", "荷叶"] == 1


def test_cloth_that_comes_out_is_told_and_cloth_that_shows_below_the_hem_is_not():
    told = {"外": {"objects": "Outer", "over": "里"}, "里": "Inner"}
    outer = drum(0.3, 0.2)
    under = codes(told, {"Outer": outer, "Inner": drum(0.28)})
    out = codes(told, {"Outer": outer, "Inner": drum(0.29, wave=0.02)})
    swapped = codes(told, {"Outer": drum(0.28, 0.2), "Inner": drum(0.3)})
    assert swapped["LAYER_OUT", "里 从 外"] > 0.9
    assert under["LAYER_OUT", "里 从 外"] < 0.02
    assert 0.2 < out["LAYER_OUT", "里 从 外"] < 0.7


def test_what_hangs_in_the_air_is_told_with_how_far_and_an_unlisted_thing_may_hold_it():
    meshes = {"Skirt": drum(0.3), "Bead": ball((0.37, 0, 0.5), 0.02)}
    told = {"裙": "Skirt", "珠": {"objects": "Bead", "round": True}}
    assert codes(told, meshes)["PART_AIR", "珠"] == pytest.approx(0.05, abs=0.004)
    thread = drum(0.002)[0][:, [2, 1, 0]] * [0.1, 1, 1] + [0.28, 0, 0.5]
    assert codes(told, meshes | {"Thread": (thread, drum(0.002)[1])})["PART_AIR", "珠"] == 0
    loose = {"裙": "Skirt", "珠": {"objects": "Bead", "round": True, "loose": True}}
    assert ("PART_AIR", "珠") not in codes(loose, meshes)


def test_a_list_that_makes_no_sense_is_refused():
    with pytest.raises(ValueError, match="表里没有这一件"):
        whole.listed({"外": {"objects": "A", "over": "里"}}, ["A"])
    with pytest.raises(ValueError, match="不认识"):
        whole.listed({"外": {"object": "A"}}, ["A"])
    with pytest.raises(ValueError, match="2 件没写：身、花"):
        whole.listed({"身": {}, "花": {}, "结": {"on": "花"}}, [])
    with pytest.raises(ValueError, match="没有这一件"):
        whole.listed({"身": {}, "花": {"on": "发"}}, [])
    with pytest.raises(ValueError, match="挂回了自己"):
        whole.listed({"身": {}, "花": {"on": "结"}, "结": {"on": "花"}}, [])
    with pytest.raises(ValueError, match="压回了自己"):
        whole.listed({"外": {"over": "里"}, "里": {"over": "外"}}, [])


PIN = {
    "身": {"of": "身体"},
    "花": {"on": "身", "of": "发饰"},
    "结": {"on": "花", "of": "发饰"},
}


def test_a_thing_is_held_in_one_place_and_every_part_belongs_to_one():
    assert whole.things(whole.listed(PIN, [])) == {"身体": ["身"], "发饰": ["花", "结"]}
    with pytest.raises(ValueError, match="发饰 拿下来不是一整件：花、结"):
        whole.listed(PIN | {"结": {"on": "身", "of": "发饰"}}, [])
    with pytest.raises(ValueError, match="结：没写属于哪一整件"):
        whole.listed(PIN | {"结": {"on": "花"}}, [])


def test_a_part_that_names_no_objects_is_the_objects_called_after_it():
    got = whole.listed({"身": {}, "花": {"on": "身", "note": "两层瓣"}}, ["身", "花", "花.001", "花心"])
    assert got["花"]["objects"] == ["花", "花.001"]


def test_the_operation_names_what_to_mend():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for name, (p, t) in {"Skirt": drum(0.3), "Bow": ball((0.3, 0, 0.5), (0.02, 0.06, 0.04))}.items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(p.tolist(), [], t.tolist())
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))
    told = json.dumps(
        {"裙": {"objects": ["Skirt"]}, "结": {"objects": ["Bow"]}, "飘带": {"objects": ["Ribbon"]}}
    )
    done = REGISTRY.invoke("asset.whole", {"parts": told}, bpy.context, actor="test").outputs
    assert done["passed"] is False
    assert [q.split("]")[0][1:] for q in done["wrong"]] == ["PART_BALL", "PART_MISSING"]
    assert "结" in done["wrong"][0] and "飘带" in done["wrong"][1]


def test_hands_are_counted_only_when_the_list_says_how_many_fingers():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "unit"))
    from test_asset_hands import body

    mesh = body((8, 10, 11, 10, 8), (8, 10, 11, 10))
    found, _ = whole.measured({"body": {"objects": ["body"], "fingers": 5}}, {"body": mesh})
    hands = {part: value for code, value, part, _ in found if code == "HAND_FINGERS"}
    assert hands == {"body 左手": 0.0, "body 右手": 1.0}
    found, _ = whole.measured({"body": {"objects": ["body"]}}, {"body": mesh})
    assert not [f for f in found if f[0].startswith("HAND")]


def test_boxes_in_a_drawing_become_moves_of_objects(tmp_path):
    from mrelay.asset import place

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    at = {"a": (0, 0, 0), "b": (0.5, 0, 0.5), "c": (-0.5, 0, 0.8), "d": (0, 0, 1.2), "e": (0.4, 0, 1.5)}
    parts = {n: ball(p, (0.1, 0.1, 0.1)) for n, p in at.items()}
    for name, (p, t) in parts.items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(p.tolist(), [], t.tolist())
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))
    parts["b"] = parts["b"][0] + (0.04, 0, -0.02), parts["b"][1]
    boxes = {
        n: {"0": [500 + b[0] * 400, 900 - b[3] * 400, 500 + b[2] * 400, 900 - b[1] * 400]}
        for n, b in place.shown(parts, 0).items()
    }
    kept = tmp_path / "moves.json"
    done = REGISTRY.invoke(
        "asset.place", {"boxes": json.dumps(boxes), "path": str(kept)}, bpy.context, actor="test"
    ).outputs
    x, y, z = done["parts"]["b"]["move"]
    assert y is None and abs(x - 0.04) < 0.005 and abs(z + 0.02) < 0.005
    assert json.loads(kept.read_text(encoding="utf-8"))["parts"]["b"]["move"] == [x, y, z]


def test_a_sheet_tells_where_the_outline_is_off(tmp_path):
    from mrelay.asset import place

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    parts = {"head": ball((0, 0, 0.75), (0.2, 0.2, 0.25)), "skirt": ball((0, 0, 0.3), (0.3, 0.3, 0.3))}
    for name, (p, t) in parts.items():
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(p.tolist(), [], t.tolist())
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))
    parts["skirt"] = ball((0, 0, 0.3), (0.36, 0.3, 0.3))
    views = [np.pad(place.looked(parts, t)[1] >= 0, 40) for t in (0, 90)]
    sheet = np.ones((*np.hstack(views).shape, 4), np.float32)
    sheet[np.hstack(views), :3] = 0.3
    image = bpy.data.images.new("sheet", sheet.shape[1], sheet.shape[0])
    image.pixels.foreach_set(sheet[::-1].ravel())
    image.filepath_raw, image.file_format = str(tmp_path / "sheet.png"), "PNG"
    image.save()
    ask = {"path": str(tmp_path / "sheet.png"), "turns": "0,90"}
    got = REGISTRY.invoke("asset.rim", ask, bpy.context, actor="test")
    assert got.ok, got.message
    done = got.outputs
    near = min(done["views"]["0"]["sides"], key=lambda q: abs(q[0] - 0.3))
    assert abs(near[1] - 0.06) < 0.006 and abs(near[2] - 0.06) < 0.006 and near[3:] == ["skirt", "skirt"]
    assert done["mean"]["90"] < 0.004
