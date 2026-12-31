"""What a program puts right by itself, what it leaves to whoever looks, and what the next one is told."""

import json
from collections import Counter

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from test_groom_author import call, ok  # noqa: E402
from test_groom_hood import drawn, edges_of  # noqa: E402

empty, head, folder = test_groom_author.empty, test_groom_author.head, test_groom_views.folder


def state():
    return bpy.context.scene.mrelay_groom


def tube(name, x, y, low, high, wide, rows=7, closed=True):
    """A lock the way one models it: six points round, the root closed, the point open and small."""
    t = np.linspace(0, 1, rows)
    ring = np.array([(-1, 0), (0, -0.4), (1, 0), (0.6, 0.4), (0, 0.5), (-0.6, 0.4)])
    size = np.where(t < 1, wide * (1 - 0.7 * t), 0.002)
    points = [
        (x + r * a, y + r * b, high + (low - high) * s) for s, r in zip(t, size, strict=True) for a, b in ring
    ]
    faces = [
        (6 * r + c, 6 * r + 6 + c, 6 * r + 6 + (c + 1) % 6, 6 * r + (c + 1) % 6)
        for r in range(rows - 1)
        for c in range(6)
    ]
    if closed:
        faces += [(0, 1, 2, 3), (0, 3, 4, 5)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def skull():
    """A round head of just the size and in just the place that make head units and the scene the same."""
    from mrelay.character.groom import store

    bpy.ops.mesh.primitive_uv_sphere_add(radius=store.HEAD / 2, location=store.MIDDLE)
    state().head = bpy.context.object
    return bpy.context.object


def kinds(found):
    return Counter(r["kind"] for r in found)


def rows(obj):
    from mrelay.character.groom import mend

    return kinds(mend.mend(obj, 1.0, write=True))


def pieces(obj):
    from mrelay.character.groom import sprout, store

    x = store.read(obj)
    return int(sprout.bodies(x[1], len(x[0])).max()) + 1


def test_a_sound_mesh_is_left_alone(empty):
    obj = tube("a", 0, 0, 0, 2, 0.2)
    before = np.array([v.co[:] for v in obj.data.vertices])
    assert not rows(obj)
    assert (np.array([v.co[:] for v in obj.data.vertices]) == before).all()


def test_faults_of_the_net_are_found_and_gone(empty):
    import bmesh

    obj = tube("a", 0, 0, 0, 2, 0.2)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.split_edges(bm, edges=[bm.faces[14].edges[0], bm.faces[14].edges[1]])
    bm.faces.ensure_lookup_table()
    for f in list(bm.faces)[20:24]:
        f.normal_flip()
    bm.verts.new((5, 5, 5))
    bmesh.ops.pointmerge(bm, verts=sorted(bm.verts, key=lambda v: v.co.z)[:6], merge_co=(0, 0, 0))
    bm.to_mesh(obj.data)
    bm.free()
    found = rows(obj)
    assert {"裂缝", "面朝反了", "散点", "发尖并成一点"} <= set(found)
    assert not rows(obj)
    assert all(len(p.vertices) == 4 for p in obj.data.polygons)
    assert min(e for e in np.ptp([v.co[:] for v in list(obj.data.vertices)], axis=0)) > 0


def test_a_hole_in_a_lock_is_closed_but_not_its_ends(empty):
    import bmesh

    from mrelay.character.groom import store

    skull()
    obj = tube("a", 0, -1.8, 4, 6, 0.2)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    ok("groom.adopt")
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[13]], context="FACES_ONLY")
    bm.to_mesh(obj.data)
    bm.free()
    assert rows(obj) == {"破洞": 1}
    assert not rows(obj)
    assert sum(n == 1 for n in edges_of(obj).values()) == 6  # the point stays open
    store.read(obj)


@pytest.fixture
def loose(empty):
    """A broad lock with a thin one lying on it, two objects."""
    skull()
    objects = tube("宽", 0, -1.6, 4, 7, 0.6), tube("细", 0.1, -2.0, 4.6, 6.2, 0.08)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
    ok("groom.adopt")
    return objects


def test_loose_locks_become_one_net_without_moving(loose):
    from mrelay.character.groom import live

    before = {tuple(np.round(v.co[:], 5)) for o in loose for v in o.data.vertices}
    assert "散着的发束" in kinds(ok("groom.check").outputs["problems"])
    out = ok("groom.repair", solve=False)
    (obj,) = live.hair(bpy.context.scene)
    assert pieces(obj) == 1, out.message
    assert all(len(p.vertices) == 4 for p in obj.data.polygons)
    assert max(edges_of(obj).values()) == 2
    assert before <= {tuple(np.round(v.co[:], 5)) for v in obj.data.vertices}
    assert "散着的发束" not in kinds(ok("groom.check").outputs["problems"])
    told = {g["name"]: g for g in ok("groom.list").outputs["groups"]}
    assert {g["net"] for g in told.values()} == {obj.name}
    assert sorted(n for g in told.values() for n in g["locks"]) == ["宽1", "细1"]


def test_a_stage_that_makes_it_worse_is_taken_back(loose, monkeypatch):
    from mrelay.character.groom import live, repair

    names = sorted(o.name for o in loose)
    before = {o.name: np.array([v.co[:] for v in o.data.vertices]) for o in loose}

    def spoil(context):
        for o in live.hair(context.scene):
            for v in o.data.vertices:
                v.co *= 0
        return "弄坏了"

    monkeypatch.setattr(repair, "STAGES", (("net", "弄坏", spoil),))
    out = ok("groom.repair")
    assert "退回" in out.message
    now = {o.name: np.array([v.co[:] for v in o.data.vertices]) for o in live.hair(bpy.context.scene)}
    assert sorted(now) == names
    assert all(np.allclose(now[n], before[n]) for n in names)


def test_looking_changes_nothing_and_says_what_to_do(loose):
    before = [np.array([v.co[:] for v in o.data.vertices]) for o in loose]
    found = ok("groom.check").outputs["problems"]
    assert found
    assert all(r["do"].startswith("groom.") for r in found)
    assert all(
        (np.array([v.co[:] for v in o.data.vertices]) == p).all() for o, p in zip(loose, before, strict=True)
    )


def test_who_lies_over_whom_is_what_was_said(empty):
    """Two locks that cross at the same depth: told either way round, they end up that way round."""
    from mrelay.character.groom import live, store

    for first, second in (("宽1", "窄1"), ("窄1", "宽1")):
        for o in list(bpy.context.scene.objects):
            bpy.data.objects.remove(o)
        skull()
        for name, x, y in (("宽", 0, -2.0), ("窄", 0.1, -2.05)):
            o = tube(name, x, y, 3, 6, 0.5, 9)
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            ok("groom.adopt")
        ok("groom.over", pairs=f"{first}>{second}")
        ok("groom.solve")
        at = {}
        for o in live.hair(bpy.context.scene):
            at[json.loads(o[store.KEY])["name"][0]] = np.array([v.co[1] for v in o.data.vertices])[
                18:36
            ].mean()
        assert at[first] < at[second]  # further out is towards the viewer, -Y
        assert "压反了" not in kinds(ok("groom.check").outputs["problems"])


def test_nonsense_about_the_order_is_refused(loose):
    assert not call("groom.over", pairs="没有>宽1").ok
    assert not call("groom.over", pairs="宽1").ok
    ok("groom.over", pairs="宽1>细1")
    assert ok("groom.over", pairs="细1>宽1").outputs["over"] == [["细1", "宽1"]]
    assert ok("groom.over", pairs="细1>宽1", remove=True).outputs["over"] == []


def test_a_ring_is_refused_and_deleted_hair_forgotten(loose):
    from mrelay.character.groom import over

    assert over.circle([("a", "b"), ("b", "c"), ("a", "c")]) is None
    assert over.circle([("a", "b"), ("b", "c"), ("c", "a")]) == ["a", "b", "c", "a"]
    over.save(state(), [("没了", "宽1")])
    assert ok("groom.over", pairs="细1>宽1").outputs["over"] == [["细1", "宽1"]]


def test_a_covered_lock_goes_on_below_and_is_measured_where_one_sees_it(folder, head):
    from mrelay.character.groom import author, live, store

    state().head = head
    locks = drawn(folder)
    ok("groom.hood", locks=json.dumps(locks), look=False)

    def long(name):
        (g,) = author.read(bpy.context.scene)["groups"]
        obj = author._objects(bpy.context.scene)[g["id"]]
        x = store.read(obj)
        line = [v for v in x[5]["lines"][x[5]["name"].index(name)][1] if v >= 0]
        p = live.frame(bpy.context.scene, []).into(obj, x[0])[line]
        return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()

    def off(name):
        from mrelay.character.groom import look

        seen, _ = look._calibrated(bpy.context.scene)
        return next(r for r in look.measure(bpy.context, seen) if r["lock"] == name)["mean"]

    before, near = long("刘海左"), off("刘海左")
    ok("groom.hood", locks=json.dumps({"刘海左": {**locks["刘海左"], "under": "刘海右"}}), look=False)
    assert 0.1 < long("刘海左") - before < 0.3
    assert off("刘海左") < near + 3
    assert json.loads(state().over) == [["刘海右", "刘海左"]]


def test_the_file_tells_the_next_one_where_things_stand(loose):
    ok("groom.tell", text="发尖再细点", lock="细1")
    ok("groom.check")
    out = ok("groom.list")
    assert "细1 发尖再细点" in out.message
    assert out.outputs["words"] == [{"lock": "细1", "text": "发尖再细点"}]
    assert out.outputs["last"][-1]["op"] == "groom.tell"
    assert out.outputs["problems"]["散着的发束"] == 1
    assert len(json.dumps(out.outputs, ensure_ascii=False).encode()) < 4096
    ok("groom.tell", done=0)
    assert ok("groom.list").outputs["words"] == []
    assert not call("groom.tell", text="x", lock="没有").ok


def test_versions_are_compared_view_by_view(folder, head):
    from mrelay.character.groom import look, versus

    state().head = head
    versus._file().unlink(missing_ok=True)
    ok("groom.hood", locks=json.dumps(drawn(folder)), look=False)
    assert not call("groom.versus").ok  # nothing to compare with yet
    ok("groom.versus", mark=True)
    same = ok("groom.versus")
    assert same.outputs["passed"] and "没变化" in same.message
    names = look.calibrated(bpy.context.scene)
    ok("groom.versus", held=names[-1])
    assert not call("groom.look", views=names[-1]).ok
    assert (
        "留出来验收" in ok("groom.look", views=f"{names[0]},{names[-1]}").message
    )  # the rest is still shown
    assert names[-1] in ok("groom.list").message
    assert not call("groom.versus", held=",".join(names)).ok
    ok("groom.versus", held="无")
    ok("groom.look", views=names[-1])


def shapes():
    from mrelay.character.groom import live

    return {o.name: np.array([v.co[:] for v in o.data.vertices]) for o in live.hair(bpy.context.scene)}


def test_one_can_go_back_to_the_marked_version(folder, head):
    state().head = head
    ok("groom.hood", locks=json.dumps(drawn(folder)), look=False)
    ok("groom.over", pairs="刘海右>刘海左")
    ok("groom.versus", mark=True)
    before, told = shapes(), ok("groom.list").outputs["groups"]
    ok("groom.add", tool="LENGTH", values='{"amount": 0.6}')
    ok("groom.over", pairs="刘海左>刘海右")
    ok("groom.delete", group=told[0]["name"], lock="后中")
    for _ in range(2):  # and once more: going back does not use it up
        ok("groom.versus", back=True)
        now = shapes()
        assert now.keys() == before.keys()
        assert all(np.allclose(now[k], before[k], atol=1e-6) for k in now)
        assert ok("groom.list").outputs["groups"] == told
        assert json.loads(state().over) == [["刘海右", "刘海左"]]
        assert not len(state().steps)
        ok("groom.add", tool="LENGTH", values='{"amount": 0.6}')


def test_what_was_repaired_stays_when_the_stack_runs_again(empty):
    skull()
    for name, y in (("宽", -2.0), ("窄", -2.05)):
        o = tube(name, 0.1 * (name == "窄"), y, 3, 6, 0.5, 9)
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        ok("groom.adopt")
    assert "发束互穿" in kinds(ok("groom.check").outputs["problems"])
    ok("groom.repair", sew=False)
    before = shapes()
    assert "发束互穿" not in kinds(ok("groom.check").outputs["problems"])
    ok("groom.shape")
    assert all(np.allclose(p, before[k], atol=1e-4) for k, p in shapes().items())


def test_recognised_hair_says_what_can_be_done_with_it(loose):
    assert "groom.trace" in ok("groom.list").message
    out = call("groom.params", group="头发")
    assert not out.ok and "groom.trace" in out.message


def test_covering_hair_can_be_lifted_off(loose):
    from mrelay.character.groom import look

    seen = {}
    plain = look.views.render
    look.views.render = lambda *a: seen.setdefault(len(seen), plain(*a))
    try:
        ok("groom.look", views="front")
        ok("groom.look", views="front", hide="宽")
    finally:
        look.views.render = plain
    assert not call("groom.look", views="front", hide="没有").ok
    assert (seen[1][0] >= 0).sum() < (seen[0][0] >= 0).sum()


@pytest.mark.parametrize("name", ("短发", "长直", "双马尾"))
def test_hair_drawn_here_comes_out_clean(head, name):
    """Inner shell and tails are nets of their own and rightly so."""
    state().head = head
    ok("groom.load_preset", name=name)
    out = ok("groom.repair")
    assert not {"发束互穿", "穿身体", "散着的发束"} & set(kinds(out.outputs["problems"])), out.message


def test_a_lock_may_lie_over_its_neighbour_above_and_go_under_it_below(empty):
    """The same two locks, told one way for the upper half and the other way for the lower."""
    from mrelay.character.groom import live, over, solver, store

    skull()
    for name, x in (("宽", 0), ("窄", 0.45)):
        o = tube(name, x, -2.0, 1, 6, 0.5, 13)
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        ok("groom.adopt")
    scene = bpy.context.scene
    middle = 3.6
    over.add_span(scene, [("宽1", "窄1")], middle, 9.0)
    over.add_span(scene, [("窄1", "宽1")], 0.0, middle)
    assert over.load(state()) == [] and len(over.spans(state())) == 2
    ok("groom.solve")
    where = live.frame(scene, live.hair(scene))
    found = {}
    for o in live.hair(scene):
        p = where.into(o, np.array([v.co[:] for v in o.data.vertices]))
        found[json.loads(o[store.KEY])["name"][0]] = p
    out = {}
    for half, (low, high) in {"上": (middle + 0.4, 5.2), "下": (2.2, middle - 0.4)}.items():
        y = {n: p[(p[:, 2] > low) & (p[:, 2] < high), 1].mean() for n, p in found.items()}
        out[half] = y["宽1"] - y["窄1"]
    assert out["上"] < -0.03 and out["下"] > 0.03, out  # further out is -Y
    # said again for all of it, the spans are gone
    ok("groom.over", pairs="宽1>窄1")
    assert over.spans(state()) == [] and solver.Settings().over == ()
