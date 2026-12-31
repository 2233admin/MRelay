"""Hair step by step from a low hood: cap, cut, bend, finish, open."""

import json
from collections import Counter

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from test_groom_author import call, ok  # noqa: E402
from test_groom_views import SIZE, calibrated  # noqa: E402

empty, head, folder = test_groom_author.empty, test_groom_author.head, test_groom_views.folder


@pytest.fixture
def cap(head, folder):
    calibrated(folder)
    ok("groom.cap", look=False)
    return hair()


def hair():
    (obj,) = (o for o in bpy.context.scene.objects if "mrelay_block" in o)
    return obj


def net():
    from mrelay.character.groom.block import Net

    return Net.load(hair()["mrelay_block"])


def sound():
    """One body of quads, open at nothing but the points of the locks; gives what `store` reads."""
    from mrelay.character.groom import sprout, store

    x = store.read(hair())
    assert {len(f) for f in x[1]} == {4}
    many = Counter()
    for f in x[1]:
        many.update(tuple(sorted(e)) for e in zip(f, (*f[1:], f[0]), strict=True))
    assert max(many.values()) == 2
    assert not [e for e, n in many.items() if n == 1 and not set(e) <= set(x[4])]
    ways = Counter(e for f in x[1] for e in zip(f, (*f[1:], f[0]), strict=True))
    assert max(ways.values()) == 1  # all faces look the same way
    assert sprout.bodies(x[1], len(x[0])).max() == 0
    return x


def test_the_hood_is_one_low_net_that_leaves_the_head_free(cap):
    from mrelay.character.groom import block

    assert len(cap.data.polygons) < 150 and set(net().names) == set(block.WHOLE)
    ok("groom.finish", thick=0.06, look=False)
    x = sound()
    assert x[5]["name"] == net().names
    found = ok("groom.check").outputs["problems"]
    assert not [q for q in found if q["kind"] in ("穿头", "面朝里", "破洞", "边长是零")], found


def test_a_cut_parts_two_locks_and_makes_points(cap):
    ok("groom.finish", thick=0.06, look=False)
    before = net()
    i = before.at("后中右")
    assert before.joined(i)[1] == before.lines[i].shape[1] - 1  # both as long: nothing is cut yet
    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.5}), into=json.dumps({"侧右": [2, 0.3]}), look=False)
    now = net()
    i = now.at("后中右")
    assert now.joined(i)[1] == round(0.5 * (now.lines[i].shape[1] - 1))
    assert now.names[now.at("侧右.1") + 1] == "侧右.2"
    x = sound()
    lock = x[5]["name"].index("后中右")
    ends = np.array(x[0])[[line[-1] for line in x[5]["lines"][lock]]]
    assert (
        0 < np.linalg.norm(ends - ends.mean(0), axis=1).max() < 0.004
    )  # a ring, not one point and not a stump
    ok("groom.cut", sharp=json.dumps({"后中右": 0}), long=json.dumps({"侧右.2": 0.6}), look=False)
    x = sound()
    ends = np.array(x[0])[[line[-1] for line in x[5]["lines"][lock]]]
    assert np.linalg.norm(ends[0] - ends[-1]) > 0.05


def test_more_faces_leave_the_old_points_alone(cap):
    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.5}), look=False)
    old = net()
    ok("groom.finish", denser=1, even=0, look=False)
    new = net()
    for a, b in zip(old.lines, new.lines, strict=True):
        assert np.abs(new.points[b[::2, ::2]] - old.points[a]).max() < 1e-4
    assert [new.joined(i)[1] for i in range(9)] == [2 * old.joined(i)[1] for i in range(9)]


def test_rows_gather_where_a_lock_bends(cap):
    from mrelay.character.groom.guide import catmull

    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.3, "后右|后中右": 0.3}), look=False)
    ok("groom.finish", denser=1, look=False)
    now = net()
    i = now.at("后中右")
    q, start = now.lines[i], max(now.joined(i))
    t = np.linspace(0, 1, q.shape[1] - start)
    curl = np.c_[0 * t, np.where(t > 0.6, 1.2 * (t - 0.6) ** 2 * 4, 0), -3 * t]  # straight, then a sharp bend
    now.points[q[:, start:]] = now.points[q[:, start]][:, None] + curl
    before = now.points.copy()

    def gap():
        """How far the flat faces lie from the curve they stand for."""
        line = before[q[2, start:]]
        true = catmull(line, np.linspace(0, 1, 400))
        rows = now.points[q[2, start:]]
        a, b = rows[:-1], rows[1:]
        along = np.clip(((true[:, None] - a) * (b - a)).sum(2) / ((b - a) ** 2).sum(1), 0, 1)
        return np.linalg.norm(true[:, None] - a - along[..., None] * (b - a), axis=2).min(1).max()

    even = gap()
    now.gather(1.0)
    assert gap() < 0.75 * even
    kept = np.ones(len(before), bool)
    kept[q[:, start + 1 : -1]] = False
    others = [now.lines[k][:, max(now.joined(k)) + 1 : -1] for k in range(9) if k != i]
    for o in others:
        kept[o] = False
    assert np.abs(now.points[kept] - before[kept]).max() == 0  # shared rows and the points of the locks
    now.gather(0.0, 1.0)
    steps = np.linalg.norm(np.diff(now.points[q[2, start:]], axis=0), axis=1)
    assert steps[-1] < 0.7 * steps[0]
    ok("groom.finish", bends=1, tips=0.5, thick=0.06, look=False)
    sound()


def test_a_lock_goes_to_its_line_and_the_neighbour_follows(cap):
    from mrelay.character.groom import author, views

    ok("groom.finish", denser=1, look=False)
    seen, _ = views.load(bpy.context.scene[author.VIEWS])
    old = net()
    i = old.at("刘海中")
    q = old.lines[i]
    line = seen["front"].pixels(old.points[q[len(q) // 2]])[2:]
    line[:, 0] += np.linspace(0, 0.9 * SIZE, len(line))
    out = ok(
        "groom.bend", lines=json.dumps({"刘海中": {"front": line.round(1).tolist()}}), look=False
    ).outputs
    assert out["off"]["刘海中"] < 1.0
    new = net()
    assert [new.joined(k) for k in range(9)] == [old.joined(k) for k in range(9)]
    moved = [np.linalg.norm(new.points[p] - old.points[p], axis=2).max() for p in old.lines]
    assert moved[old.at("刘海右")] > 0.02 and moved[old.at("后中右")] < 1e-6
    ok("groom.finish", thick=0.05, look=False)
    sound()


def test_a_line_that_is_wrong_does_not_go_through_the_head(cap):
    from mrelay.character.groom import author, block, views

    ok("groom.finish", denser=1, thick=0.06, look=False)
    seen, _ = views.load(bpy.context.scene[author.VIEWS])
    now = net()
    q = now.lines[now.at("侧右")]
    p = now.points[q[len(q) // 2]]
    lines = {k: seen[k].pixels(p)[2:] for k in ("right", "front")}
    middle = seen["front"].pixels(np.array([[0.0, 0.0, 5.6]]))[0, 0]
    lines["front"][:, 0] += 0.6 * (middle - lines["front"][:, 0])  # far into the head
    told = {"侧右": {k: v.round(1).tolist() for k, v in lines.items()}}
    result = ok("groom.bend", lines=json.dumps(told), look=False)
    assert "挡在外面：" in result.message and "侧右" in result.message.split("挡在外面：")[1]
    deep = block._outwards(net(), author._place(bpy.context)[0], 0.0)  # as deep as it lies in the head
    above = net().points[:, 2] > 4.6
    assert np.linalg.norm(deep[above], axis=1).max() < 0.03
    sound()


def test_a_split_lock_is_bent_by_the_name_it_had(cap):
    from mrelay.character.groom import author, views

    ok("groom.cut", cuts=json.dumps({"后中右": 0.3}), into=json.dumps({"后中右": 3}), look=False)
    ok("groom.finish", denser=1, look=False)
    seen, _ = views.load(bpy.context.scene[author.VIEWS])
    old = net()
    parts = old.parts("后中右")
    assert [old.names[i] for i in parts] == ["后中右.1", "后中右.2", "后中右.3"]
    centre = np.mean([old.points[old.lines[i]].mean(0) for i in parts], 0)
    line = np.c_[seen["back"].pixels(centre)[2:], np.full(len(centre) - 2, 2.0 * SIZE)]
    line[:, 0] += np.linspace(0, 0.8 * SIZE, len(line))
    ok("groom.bend", lines=json.dumps({"后中右": {"back": line.round(1).tolist()}}), look=False)
    new = net()
    ends = [seen["back"].pixels(new.points[new.lines[i][:, -1]]).mean(0)[0] for i in parts]
    assert abs(np.mean(ends) - line[-1, 0]) < 0.4 * SIZE
    assert np.abs(np.diff(ends)).min() > 0.2 * SIZE  # side by side, not all on one line
    small = [[*(line[2, :2] + [0, 5]), 5], [*(line[-2, :2] + [0, 5]), 5]]
    ok("groom.finish", thick=0.06, look=False)
    ok(
        "groom.open",
        locks=json.dumps({"碎发": {"from": "后中右", "back": np.array(small).tolist()}}),
        look=False,
    )
    sound()


def across(name, share, wide=1.0):
    """The line of a lock behind, moved towards the next by a share of its width, `wide` times as broad."""
    from mrelay.character.groom import author, views

    seen, _ = views.load(bpy.context.scene[author.VIEWS])
    now = net()
    q = now.lines[now.at(name)]
    line = seen["back"].pixels(now.points[q[len(q) // 2]])[2:]
    side = [seen["back"].pixels(now.points[q[k, 3:4]])[0, 0] for k in (0, -1)]
    line[:, 0] += share * (side[1] - side[0]) * np.linspace(0, 1, len(line))
    line = np.c_[line, np.full(len(line), wide * abs(side[1] - side[0]))]
    return json.dumps({name: {"back": line.round(1).tolist()}})


def test_edges_that_slid_past_each_other_meet_again(cap):
    from mrelay.character.groom import store

    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.6}), look=False)
    ok("groom.finish", denser=1, look=False)
    ok("groom.bend", lines=across("后中右", 0.35), look=False)
    now = net()
    i = now.at("后中右")
    row = now.joined(i)[1]
    mine, theirs = now.points[now.lines[i][-1, row:]], now.points[now.lines[i + 1][0, row:]]
    way, way2 = (np.degrees(np.arctan2(p[:, 0], -(p[:, 1] - store.MIDDLE[1]))) % 360 for p in (mine, theirs))
    n = min(len(way), len(way2)) - 2
    assert (way[:n] - way2[:n]).max() < 3  # degrees; it was drawn 0.35 of its width over


def test_parting_two_locks_leaves_alone_what_hangs_together(cap, monkeypatch, request):
    from mrelay.character.groom import block, even, live, store

    # what keeps them apart while they are made is off: here something has to be left to mend
    monkeypatch.setattr(block.Net, "edge_to_edge", lambda *a: None)
    monkeypatch.setattr(even, "fitting", lambda points, inside, faces, deep: deep)
    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.5}), look=False)
    ok("groom.finish", denser=1, even=0, look=False)
    ok("groom.bend", lines=across("后中右", 0.3, 2.0), look=False)
    ok("groom.finish", thick=0.06, apart=False, look=False)

    def points():
        return live.frame(bpy.context.scene, []).into(hair(), store.read(hair())[0])

    before, now = points(), net()
    if "发束互穿" not in {q["kind"] for q in ok("groom.check").outputs["problems"]}:
        assert "tall" not in request.node.name
        assert "wide" in request.node.name
    out = ok("groom.repair")
    assert "发束互穿" not in {q["kind"] for q in out.outputs["problems"]}, out.message
    i = now.at("后中右")
    row = now.joined(i)[1]
    held = np.r_[now.lines[i][:, :row].ravel(), now.lines[i + 1][:, :row].ravel()]
    moved = np.linalg.norm(points() - before, axis=1)
    assert moved[held].max() < 0.02, (moved[held].max(), moved.max())  # no shelf above the cut
    sound()


def test_small_locks_rise_out_of_the_net_and_can_be_taken_away(cap):
    from mrelay.character.groom import author, views

    seen, _ = views.load(bpy.context.scene[author.VIEWS])
    ok("groom.finish", denser=1, thick=0.06, look=False)
    whole = len(hair().data.vertices)
    now = net()
    q = now.lines[now.at("后中右")]
    root = seen["back"].pixels(now.points[q[len(q) // 2]])[4]
    line = [[root[0] + 0.5 * SIZE * t, root[1] + 3 * SIZE * t, 0.25 * SIZE] for t in np.linspace(0, 1, 5)]
    ok("groom.open", locks=json.dumps({"碎发": {"from": "后中右", "back": line}}), look=False)
    x = sound()
    assert x[5]["name"][-1] == "碎发" and len(x[0]) > whole
    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.3}), look=False)  # an earlier step again: it stays
    assert sound()[5]["name"][-1] == "碎发"
    ok("groom.open", remove="碎发", look=False)
    assert "碎发" not in sound()[5]["name"]


def test_what_was_dragged_by_hand_stays(cap):
    ok("groom.finish", thick=0.05, look=False)
    obj = hair()
    first = int(net().lines[0][0, 3])
    before = np.array(obj.data.vertices[first].co)
    obj.data.vertices[first].co.x += 0.1
    ok("groom.finish", round=0.2, look=False)
    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.4}), look=False)
    assert abs(hair().data.vertices[first].co.x - before[0] - 0.1) < 0.02


WRONG = (
    ("cap", {"locks": {"一": [0, 120, 1], "二": [120, 240, 1], "三": [250, 360, 1]}}, "差 10 度"),
    ("cap", {"locks": {"一": [0, 120], "二": [120, 240, 1]}}, "垂到几个头长"),
    ("cut", {"cuts": {"刘海中|后左": 0.5}}, "不挨着"),
    ("cut", {"cuts": {"没有": 0.5}}, "没有叫"),
    ("cut", {"long": {"后中右": 0.5}}, "还没有剪开"),
    ("bend", {"lines": {"刘海中": {}}}, "一张图"),
    ("open", {"locks": {"碎发": {"上面": [[1, 2], [3, 4]]}}}, "没有 上面"),
)


def test_what_cannot_be_is_said(cap):
    for op, values, said in WRONG:
        told = {k: json.dumps(v) for k, v in values.items()}
        result = call(f"groom.{op}", **told, look=False)
        assert not result.ok and said in result.message, result.message


def test_smooth_preview_subdivides_only_when_needed_and_restores_the_net(cap):
    from mrelay.character.groom import live, look

    where = live.frame(bpy.context.scene, [])
    cap.modifiers.clear()

    def count(smooth):
        _, _, owners, *_ = look._preview(bpy.context, where, smooth)
        return np.count_nonzero(owners >= look.HAIR)

    low = count(False)
    assert low and count(True) == 4 * low
    assert not cap.modifiers and count(False) == low
    existing = cap.modifiers.new("原来的细分", "SUBSURF")
    existing.levels = 1
    assert count(True) == 4 * low
    assert list(cap.modifiers) == [existing]


def test_stack_names_the_available_ends_of_a_fork(cap):
    ok("groom.cut", into=json.dumps({"后中右": 2}), look=False)
    failed = call("groom.add", tool="WIDTH", lock="后中右")
    assert not failed.ok and "后中右.1" in failed.message and "后中右.2" in failed.message
    ok("groom.add", tool="WIDTH", lock="后中右.1", start=0.4, values='{"mid": 1.1}')


def test_a_free_lock_leaves_its_opening_and_bends_to_the_drawing_without_a_hook():
    from mrelay.character.groom import block, even, sprout

    x, z = np.mgrid[-1:2, 0:-6:-1]
    sheet = np.stack([x, np.zeros_like(x), z], -1) * 0.12
    net = block.Net(["片"], [np.arange(x.size).reshape(x.shape)], sheet, outlined=True, round=0, thick=0.04)
    base = net.build()
    path = np.array([[0, 0, -0.25], [0.24, -0.17, -0.54], [0.55, -0.2, -1.2]])
    spec = dict(smoothness=16, thickness=0.04, thickness_ratio=1, ridge=0.7)
    curve = sprout.FreeLine(path, np.array([0.01, 0.05, 0]), np.array([0.8, -0.6, 0]), spec)
    grown = sprout.grow_line(base, "弯", curve, "片")
    points = grown[0]
    lip = len(base[0])
    step = points[lip + 4 : lip + 7] - points[lip : lip + 3]
    assert (step[:, 2] < 0).all()
    middle = points[lip + 4 :].reshape(-1, 6, 3).mean(1)
    way = np.diff(middle, axis=0)
    way /= np.linalg.norm(way, axis=1)[:, None]
    assert (way[:-1] * way[1:]).sum(1).min() > np.cos(np.radians(50))  # it bends, it is not hooked
    own = [f for f, k in zip(grown[1], grown[5]["face"], strict=True) if k == max(grown[5]["face"])]
    assert len(even.crossing(points, np.array([(*f, f[-1])[:4] for f in own]))) <= 4  # as groom.steps allows
    np.testing.assert_allclose(points[-6:].mean(0), path[-1], atol=1e-6)
