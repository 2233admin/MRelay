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
