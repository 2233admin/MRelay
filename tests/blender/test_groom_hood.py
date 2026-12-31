"""All hair as one sheet that is cut open from below, small locks coming out of openings in it."""

import json
from collections import Counter

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import groom_rows  # noqa: E402
import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from test_groom_author import call, hair_of, ok, points  # noqa: E402
from test_groom_views import SIZE, calibrated  # noqa: E402

empty, head, folder = test_groom_author.empty, test_groom_author.head, test_groom_views.folder


def drawn(folder):
    """A hood of ten locks and two small ones, read off the four views the way an agent does: in pixels."""
    from mrelay.character.groom import author, views

    calibrated(folder)
    seen, _ = views.load(bpy.context.scene[author.VIEWS])
    top = 3.75 * SIZE

    def lock(view, x, long, wide=1.5):
        """From the crown down: `x` and `long` in tenths of the head."""
        v = seen[view]
        t = np.linspace(0, 1, 7)
        across = v.x + SIZE * x * np.sin(np.minimum(t * 1.6, 1) * np.pi / 2)
        down = v.y - top * 1.55 + SIZE * long * t
        size = SIZE * wide * np.array([0.25, 0.8, 1, 1, 0.9, 0.6, 0.05])
        return np.stack([across, down, size], 1).round(1).tolist()

    locks = {
        "刘海左": {"front": lock("front", -0.9, 6)},
        "刘海右": {"front": lock("front", 0.9, 6)},
        "侧前": {"right": lock("right", -1.6, 9, 2.4), "mirror": True},
        "侧后": {"right": lock("right", 1.6, 13, 2.8), "mirror": True, "tips": 2},
        "后": {"back": lock("back", 1.6, 14, 2.6), "mirror": True, "tips": 3},
        "后中": {"back": lock("back", 0, 13, 2.0)},
    }
    v = seen["back"]
    small = [
        [v.x + SIZE * (1.6 + 0.8 * t), v.y + SIZE * (6 * t - 1), SIZE * 0.3] for t in np.linspace(0, 1, 5)
    ]
    locks["碎发"] = {"back": small, "from": "后", "mirror": True}
    return locks


def edges_of(obj):
    out = Counter()
    for p in obj.data.polygons:
        v = list(p.vertices)
        out.update(tuple(sorted(e)) for e in zip(v, [*v[1:], v[0]], strict=True))
    return out


def test_the_whole_hair_is_one_closed_body_of_quads(head, folder):
    from mrelay.character.groom import sprout, store

    result = ok("groom.hood", locks=json.dumps(drawn(folder)))
    assert result.outputs["pieces"] == 1 and result.outputs["picture"].endswith(".png")
    obj = hair_of("罩子")
    x = store.read(obj)
    assert set(result.outputs["locks"]) >= {"侧前镜", "碎发镜"}
    assert {len(f) for f in x[1]} == {4}
    # closed all round but for the small hole at the crown and the points: no edge has three faces
    many = edges_of(obj)
    assert max(many.values()) == 2
    open_ = {v for e, n in many.items() if n == 1 for v in e}
    small = set(x[4])
    assert all(x[5]["at"][v][2] == 0 or v in small for v in open_)
    # the small locks come out of the big one: its surface rises to their lip, there is no hole and no seam
    for name in ("碎发", "碎发镜"):
        lock = x[5]["name"].index(name)
        mine = {v for f, own in zip(x[1], x[5]["face"], strict=True) if own == lock for v in f}
        others = {v for f, own in zip(x[1], x[5]["face"], strict=True) if own != lock for v in f}
        assert len(mine & others) == 4  # three under the lip and the raised one in front of it
        lip = np.array(x[0])[[c[max(x[5]["split"][lock])] for c in x[5]["lines"][lock]]]
        low = np.array(x[0])[sorted(mine & others)]
        assert np.linalg.norm(lip[1] - low, axis=1).max() < 0.4 and not set(map(tuple, lip)) & set(
            map(tuple, low)
        )
    assert not sprout.said({"罩子": x})
    solved = ok("groom.solve").outputs["problems"]
    assert not [q for q in solved if q["kind"] != "四边面折了"]
    assert len(solved) < 0.01 * len(x[1])
    assert len(sprout.loose({"罩子": store.read(obj)})) == 1


def test_a_drawn_lock_ends_up_where_it_was_drawn(head, folder):
    from mrelay.character.groom import look

    ok("groom.hood", locks=json.dumps(drawn(folder)), look=False)
    seen, _ = look._calibrated(bpy.context.scene)
    rows = {r["lock"]: r for r in look.measure(bpy.context, seen)}
    assert rows["后中"]["share"] < 0.02
    assert np.mean([r["share"] for r in rows.values()]) < 0.04


def test_only_what_is_drawn_again_changes(head, folder):
    locks = drawn(folder)
    ok("groom.hood", locks=json.dumps(locks), look=False)
    before, count = points(hair_of("罩子")), len(hair_of("罩子").data.polygons)
    names = ok("groom.list").outputs["groups"][-1]["locks"]
    more = {
        k: ([[x, y + 0.6 * SIZE, w] for x, y, w in v] if k == "back" else v) for k, v in locks["碎发"].items()
    }
    ok("groom.hood", locks=json.dumps({"碎发": more}), look=False)
    after = points(hair_of("罩子"))
    assert ok("groom.list").outputs["groups"][-1]["locks"] == names
    small = 2 * (7 * 6 + 4)  # the points of two small locks and their lips, at the end of the list
    moved = np.linalg.norm(after[:-small] - before[:-small], axis=1) > 1e-5
    assert moved.sum() <= 4  # where the big lock rose to the old lip and where it rises to the new one
    ok("groom.hood", remove="碎发,碎发镜", look=False)
    assert len(hair_of("罩子").data.polygons) == count - 2 * (7 * 6 + 2)


def test_hair_that_is_there_is_the_ruler_and_is_put_aside(head, folder):
    from mrelay.character.groom import live

    groom_rows.load("长直")
    locks = drawn(folder)
    names = [o.name for o in live.hair(bpy.context.scene)]
    ok("groom.hood", locks=json.dumps(locks), form=",".join(names), look=False)
    assert all(bpy.data.objects[n].hide_get() for n in names)
    assert [o.name for o in live.hair(bpy.context.scene)] == ["Hair.罩子"]


def test_loose_locks_are_told_and_how_to_do_it_otherwise(head, folder):
    groom_rows.load("短发")
    message = ok("groom.solve").message
    assert "各是各的" in message and "groom.hood" in message


def test_what_cannot_be_is_said(head, folder):
    locks = drawn(folder)
    line = locks["后中"]["back"]
    assert (
        "没有这一束"
        in call("groom.hood", locks=json.dumps(locks | {"碎": {"back": line, "from": "尾巴"}})).message
    )
    assert "既不是标定过的视图" in call("groom.hood", locks=json.dumps({"后": {"top": line}})).message
    assert "没有画线" in call("groom.hood", locks=json.dumps({"后": {"tips": 2}})).message


def test_openings_survive_a_file(head, folder):
    ok("groom.hood", locks=json.dumps(drawn(folder)), look=False)
    before = points(hair_of("罩子"))
    ok("groom.save_preset", path="hood.json", overwrite=True)
    ok("groom.delete", group="罩子")
    ok("groom.load_preset", path="hood.json")
    assert points(hair_of("罩子")).shape == before.shape


def test_a_line_for_a_lock_takes_all_its_points_along(head, folder):
    from mrelay.character.groom import author, store, views

    ok("groom.hood", locks=json.dumps(drawn(folder)), look=False)
    seen, _ = views.load(bpy.context.scene[author.VIEWS])
    lines, before = test_groom_views.lines_of("罩子")
    x = store.read(hair_of("罩子"))
    lock = x[5]["name"].index("后")
    assert len(views.points_of(x, lock)) == 3
    aim = [
        [a + 0.5 * SIZE * k / 9, b, w]
        for k, (a, b, w) in enumerate(views.even(lines["后"]["back"], 10).tolist())
    ]
    ok("groom.trace", lines=json.dumps({"后": {"back": aim}}))
    _, after = test_groom_views.lines_of("罩子")
    for i in views.points_of(x, lock):
        a, b = (views.lock_in(seen["back"], x, p, i, alone=True)[-1, 0] for p in (before, after))
        assert 0.25 * SIZE < b - a < 0.75 * SIZE, x[5]["name"][i]


def test_a_point_drawn_without_any_width_still_is_a_ring(head, folder):
    """One edge of no length and a cloth does not move at all."""
    from mrelay.character.groom import check, store

    locks = drawn(folder)
    for lock in locks.values():
        for k in ("front", "right", "back"):
            if k in lock:
                lock[k][-1][2] = 0
    ok("groom.hood", locks=json.dumps(locks), look=False)
    x = store.read(hair_of("罩子"))
    assert not any(a is not None for a in check.nothing(x))
    p = np.asarray(x[0], float)
    end = x[1][-1]
    p[end[1]] = p[end[0]]
    assert "边长是零" in {q["kind"] for q in check.inspect({"罩子": (p, *x[1:])}, [])}


def test_a_stroke_hood_can_be_cut_and_finished_with_its_openings(head, folder):
    from mrelay.character.groom import block, store

    locks = drawn(folder)
    ok("groom.hood", locks=json.dumps(locks), look=False)
    obj = hair_of("罩子")
    start = store.read(obj)[5]
    cut = ok("groom.cut", into=json.dumps({"后中": 2}), look=False)
    assert cut.outputs["object"] == obj.name and block.KEY in obj
    assert {"后中.1", "后中.2"} <= cut.outputs["locks"].keys()
    ok("groom.finish", denser=1, look=False)
    assert set(store.read(obj)[5]["name"]) >= set(start["name"]) - {"后中"}
    assert max(edges_of(obj).values()) == 2
    assert not call("groom.hood", locks=json.dumps(locks), look=False).ok
    ok("groom.hood", locks=json.dumps(locks), look=False, fresh=True)
    assert block.KEY not in obj and store.read(obj)[5]["name"] == start["name"]


def test_drawn_edges_keep_their_fork_through_cut_finish_and_open(head, folder):
    from mrelay.character.groom import block, store
    from mrelay.vision import photo

    calibrated(folder)
    body = [[320, 920, y, 480, 920, y] for y in (210, 245, 280, 315)]
    ends = [
        [[320, 925, 350, 385, 925, 350], [340, 940, 390]],
        [[395, 925, 350, 480, 925, 350], [460, 940, 410]],
    ]
    spec = {"views": ["front", "right"], "locks": {"分叉": {"body": body, "branches": ends, "split": 0.4}}}
    spec["protect"] = "front"
    result = ok("groom.hood", panels=json.dumps(spec), look=False)
    assert result.outputs["locks"]["分叉.1"]["joined"] == [-1, 3]
    obj = hair_of("罩子")
    before = points(obj)
    for bad in (
        spec | {"views": ["front", "back"]},
        spec | {"locks": {"错": {"body": [[0, 0, 0], [1, 2, 3]]}}},
        spec | {"locks": {"错": {"columns": 0, "body": body}}},
    ):
        assert not call("groom.hood", panels=json.dumps(bad), look=False).ok
        np.testing.assert_array_equal(points(obj), before)
    result = ok("groom.cut", cuts=json.dumps({"分叉.1|分叉.2": 0.6}), look=False)
    assert result.outputs["locks"]["分叉.2"]["joined"] == [2, -1]
    ok("groom.finish", denser=1, thick=0.04, look=False)
    lock = {"发丝": {"from": "分叉", "front": [[340, 270, 12], [315, 300, 14], [300, 360, 1]]}}
    ok("groom.open", locks=json.dumps(lock), look=False)
    net = block.Net.load(obj[block.KEY])
    assert net.joined(0) == (-1, 4)
    assert set(net.open) == {"发丝"} and store.read(obj)[5]["name"][-1] == "发丝"
    assert len(set(net.lines[0][-1]) & set(net.lines[1][0])) == 5
    assert all(p.loop_total == 4 for p in obj.data.polygons)
    assert max(edges_of(obj).values()) == 2
    pic = ok("groom.look", views="front,right,45,-45,back", what="CLAY", size=150)
    image = photo.load(folder / pic.outputs["picture"])
    assert image.shape[1] == 6 * 150 + 5 * 2
    top, bottom = np.split(image[:, 152:, :3], 2)
    np.testing.assert_allclose(top[..., 0], top[..., 2])
    assert (top > bottom).any() and (bottom <= top).all()


def test_two_columns_recover_depth_even_for_oblique_views():
    from mrelay.character.groom import views

    a, b = views.View(-15, 80, 27, 31), views.View(55, 351, 21, 112)
    points = np.array([[1.2, 0.4, 5.1], [0.7, -0.3, 5.9]])
    x, y = a.pixels(points).T
    recovered = views.paired(a, b, np.c_[x, b.pixels(points)[:, 0], y])
    np.testing.assert_allclose(recovered, points)


def test_protect_moves_an_embedded_panel_only_in_depth(head, folder):
    from mrelay.character.groom import block, panels

    calibrated(folder)
    skin, _, seen = block._start(bpy.context)
    spec = {
        "views": ["front", "right"],
        "protect": "front",
        "locks": {
            "角": {
                "body": [[360, 1200, 360, 425, 1200, 360], [380, 1200, 400, 440, 1200, 410], [415, 1190, 465]]
            }
        },
    }
    net = panels.outline(seen, spec)
    before = net.points.copy()
    block._kept_out(net, skin)
    np.testing.assert_allclose(seen["front"].pixels(before), seen["front"].pixels(net.points))
    assert (net.points[:, 1] < before[:, 1] - 0.2).all()


def test_signed_spans_and_mirrored_seams_with_different_view_scales():
    from mrelay.character.groom import panels, views

    front = views.View(0, 70, 35, 21)
    side = views.View(90, 400, 25, 34)
    seen = {"f": front, "r": side}
    rows = [[81, 414, 20, -22, 14, 6], [88, 429, 47, -36, 8], [97, 437, 64, -16, 6], [100, 433, 78]]
    spec = {"views": ["f", "r"], "locks": {"a": {"stations": rows}}, "mirror": {"join": 1}}
    net = panels.outline(seen, spec)
    a, b = net.lines
    assert net.names == ["a", "a镜"] and net.joined(0) == (-1, 1)
    np.testing.assert_allclose(front.pixels(net.points[a[[0, -1], 0]]), [[92, 17], [70, 23]])
    np.testing.assert_allclose(side.pixels(net.points[a[[0, -1], 0]])[:, 0], [407, 421])
    net.denser()
    a, b = net.lines
    assert net.joined(1) == (2, -1)
    np.testing.assert_allclose(
        front.pixels(net.points[a])[..., 0] + front.pixels(net.points[b[::-1]])[..., 0], 2 * front.x
    )
    np.testing.assert_allclose(side.pixels(net.points[a]), side.pixels(net.points[b[::-1]]))
    for broken in ({"mirror": {"join": 7}}, {"locks": {"a": {"stations": [[1, 2, 3], [2, 3, 4]]}}}):
        with pytest.raises(ValueError):
            panels.outline(seen, spec | broken)


@pytest.mark.parametrize("side,sign", [("front", -1), ("back", 1)])
def test_shoulders_clear_the_middle_of_a_quad_even_when_all_four_corners_miss(side, sign):
    from mrelay.character.groom import block, guide, panels, views

    seen = {"f": views.View(), "r": views.View(90)}
    spec = {
        "views": ["f", "r"],
        "shoulder": side,
        "locks": {"披发": {"stations": [[0, 0, 0, 2, 0], [0, 0, 1, 2, 0], [0, 0, 2, 2, 0]], "columns": 1}},
    }
    net = block.Net.load(panels.outline(seen, spec).dump())
    assert net.shoulder == side
    centre = net.points[net.lines[0][:, :2]].mean((0, 1))
    surface = centre + np.array([[-0.1, 0, -0.1], [0.1, 0, -0.1], [0.1, 0, 0.1], [-0.1, 0, 0.1]])
    tree = guide.tree_of(surface, [(0, 1, 2, 3)])
    moves = block._toward(
        net.points, block._cells(net), tree, views.View(views.TURN[side]).eye, 0.8, spread=True
    )
    np.testing.assert_allclose(moves[:, [0, 2]], 0, atol=1e-6)
    depth = sign * moves[net.lines[0], 1]
    np.testing.assert_allclose(depth[:, :2], 0.8, atol=1e-6)
    assert ((depth[:, -1] > 0) & (depth[:, -1] < 0.8)).all()
    with pytest.raises(ValueError, match="shoulder"):
        panels.outline(seen, spec | {"shoulder": "beside"})


def test_a_lock_turning_above_the_head_keeps_its_opening_and_both_projections(head, folder):
    from mrelay.character.groom import block, sprout, store

    calibrated(folder)
    body = [[320, 920, y, 480, 920, y] for y in (210, 245, 280, 315, 355)]
    panels = {"views": ["front", "right"], "locks": {"整片": {"body": body, "columns": 4}}}
    ok("groom.hood", panels=json.dumps(panels), look=False)
    ok("groom.finish", denser=1, thick=0.04, look=False)
    obj = hair_of("罩子")
    before = points(obj)
    path = [
        [340, 920, 230, 3],
        [322, 885, 112, 21],
        [260, 812, 85, 26],
        [125, 888, 130, 14],
        [147, 950, 160, 0],
    ]
    spec = {"views": panels["views"], "stations": path, "from": "整片", "hair": {"smoothness": 21}}
    for bad in (
        {"stations": path[:1]},
        {"stations": [path[0], *path]},
        {"views": ["front", "back"]},
        {"hair": {"thickness": 0}},
        {"stations": [*path[:-1], [20, 90, 180, -1]]},
    ):
        assert not call("groom.open", locks=json.dumps({"弯": spec | bad}), look=False).ok
        np.testing.assert_array_equal(points(obj), before)
    ok("groom.open", locks=json.dumps({"弯": spec}), look=False)
    ok("groom.cut", into=json.dumps({"整片": 2}), look=False)
    assert block.Net.load(obj[block.KEY]).open["弯"]["from"] == "整片.1"
    x = store.read(obj)
    assert x[5]["name"][-1] == "弯"
    assert len(set(sprout.bodies(x[1], len(x[0])))) == 1
    assert all(len(f) == 4 for f in x[1]) and max(edges_of(obj).values()) == 2
    _, where, seen = block._start(bpy.context)
    made = where.into(obj, np.array([v.co[:] for v in obj.data.vertices]))
    end = made[-6:].mean(0)
    np.testing.assert_allclose(seen["front"].pixels(end), [147, 160], atol=0.01)
    np.testing.assert_allclose(seen["right"].pixels(end)[0], 950, atol=0.01)
    assert seen["front"].pixels(made)[:, 1].min() < 90
    ok("groom.open", remove="弯", look=False)
    assert store.read(obj)[5]["name"] == ["整片.1", "整片.2"]


def test_an_open_lock_can_clear_its_sheet_without_moving_in_the_drawing(head, folder):
    from mrelay.character.groom import block, sprout, store

    calibrated(folder)
    body = [[320, 920, y, 480, 920, y] for y in (210, 245, 280, 315, 355)]
    sheet = {"body": body, "columns": 4, "bow": [0] * len(body)}
    panels = {"views": ["front", "right"], "locks": {"大束": sheet}}
    ok("groom.hood", panels=json.dumps(panels), look=False)
    ok("groom.finish", denser=1, thick=0.04, look=False)
    obj = hair_of("罩子")
    _, where, seen = block._start(bpy.context)
    spec = {
        "from": "大束",
        "views": panels["views"],
        "stations": [[360, 920, 239, 3], [395, 957, 278, 12], [431, 968, 328, 0]],
    }

    def drawn_lock(**more):
        ok("groom.open", locks=json.dumps({"小束": spec | more}), look=False)
        return where.into(obj, points(obj))

    assert not call("groom.open", locks=json.dumps({"小束": spec | {"gap": -0.1}}), look=False).ok
    under = drawn_lock()
    gap = 0.03
    over = drawn_lock(gap=gap)
    np.testing.assert_allclose(seen["front"].pixels(over), seen["front"].pixels(under), atol=0.001)
    assert seen["right"].pixels(under[-6:].mean(0))[0] == pytest.approx(968, abs=0.01)
    assert seen["right"].pixels(over[-6:])[:, 0].max() <= 920 - gap * seen["right"].scale + 0.01
    x = store.read(obj)
    assert len(set(sprout.bodies(x[1], len(x[0])))) == 1
    assert all(len(face) == 4 for face in x[1])
