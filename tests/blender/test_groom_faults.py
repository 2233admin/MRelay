"""Ordinary scenes that once broke the hair tools: deleted faces, loose points, shape keys, mirrors."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import groom_rows  # noqa: E402
import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from mathutils import Matrix  # noqa: E402
from test_groom_author import call, ok  # noqa: E402
from test_groom_hood import drawn, edges_of  # noqa: E402
from test_groom_repair import kinds, skull, state, tube  # noqa: E402

empty, folder = test_groom_author.empty, test_groom_views.folder


@pytest.fixture
def head():
    return skull()


def adopt(*objects):
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
    ok("groom.adopt")
    return objects


def joined(*objects):
    with bpy.context.temp_override(
        active_object=objects[0],
        object=objects[0],
        selected_editable_objects=objects,
        selected_objects=objects,
    ):
        bpy.ops.object.join()
    return objects[0]


def strip(name, line, wide=0.2, x=0.0):
    """A flat lock two faces wide; `line`: (y, z) from the root down. Its faces look to the front."""
    points = [(x + s, y, z) for y, z in line for s in (-wide, 0, wide)]
    faces = [
        (3 * r + c, 3 * r + 3 + c, 3 * r + 4 + c, 3 * r + 1 + c) for r in range(len(line) - 1) for c in (0, 1)
    ]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def shut_away(obj):
    """Into a collection that is left out of the view layer."""
    c = bpy.data.collections.new("收起")
    bpy.context.scene.collection.children.link(c)
    for old in list(obj.users_collection):
        old.objects.unlink(obj)
    c.objects.link(obj)
    bpy.context.view_layer.layer_collection.children[c.name].exclude = True
    bpy.context.view_layer.update()
    assert obj.name not in bpy.context.view_layer.objects


def at(obj):
    return np.array([v.co[:] for v in obj.data.vertices])


def problems():
    return kinds(ok("groom.check").outputs["problems"])


def without(obj, wrong):
    """The mesh without the faces for which `wrong(lock, ring)` holds."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    lock, ring = bm.faces.layers.int["hair_lock"], bm.verts.layers.int["hair_ring"]
    gone = [f for f in bm.faces if wrong(f[lock], min(v[ring] for v in f.verts))]
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    bm.to_mesh(obj.data)
    bm.free()


# ---------------------------------------------------------------- what is looked at
def test_hair_that_is_wholly_under_the_skin_is_told(head):
    adopt(tube("深", 0, 0.302, 5, 6, 0.1))
    assert problems()["穿身体"] == 1
    assert "穿身体" in kinds(ok("groom.solve").outputs["problems"])


def test_hair_below_an_open_neck_is_not_inside(head):
    """The skin ends at the neck and its edge looks up a little: what hangs beside and under it is outside."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(head.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < 0.2], context="VERTS")
    bm.to_mesh(head.data)
    bm.free()
    state().body, state().head = head, skull()
    adopt(tube("a", 0, -1.6, 3, 5, 0.2), tube("b", 0, 0.3, 2, 4, 0.2))
    assert "穿身体" not in problems()


def test_a_check_without_a_head_says_what_it_did_not_look_at(empty):
    o = tube("a", 0, 0, 4, 6, 0.2)
    adopt(o)
    message = ok("groom.check").message
    assert "没有指定头" in message and "穿身体" in message
    skull()
    assert "没有指定头" not in ok("groom.check").message


@pytest.mark.parametrize("simple", (False, True))
def test_a_loose_point_and_the_simplify_switch_stop_nothing(head, simple):
    from mrelay.character.groom import stencil

    (o,) = adopt(tube("a", 0, -1.8, 4, 6, 0.2))
    o.data.vertices.add(1)
    o.data.vertices[-1].co = (0, -1.8, 5)
    stencil._known.clear()
    render = bpy.context.scene.render
    render.use_simplify, render.simplify_subdivision = simple, 0
    try:
        ok("groom.solve")
        assert problems()["散点"] == 1
        assert render.use_simplify == simple
        ok("groom.repair")
    finally:
        render.use_simplify = False
    assert "散点" not in problems()


def test_the_table_of_weights_knows_which_point_is_loose(head):
    from mrelay.character.groom import stencil, store

    (o,) = adopt(tube("a", 0, -1.8, 4, 6, 0.2))
    x = store.read(o)
    # the loose point comes first, so all numbers behind it are others
    more = (
        np.vstack([[9, 9, 9], x[0]]),
        [tuple(v + 1 for v in f) for f in x[1]],
        None,
        {},
        [v + 1 for v in x[4]],
    )
    a, b = stencil.stencil(x), stencil.stencil(more)
    assert (a[0] == b[0]).all() and (a[1] + 1 == b[1]).all() and np.allclose(a[2], b[2])


def test_a_lock_whose_faces_were_deleted_is_no_hair_any_more(head):
    from mrelay.character.groom import live, store

    a = joined(
        tube("a", 0, -1.8, 4, 6, 0.2), tube("b", 1.2, -1.6, 4, 6, 0.2), tube("c", -1.2, -1.6, 4, 6, 0.2)
    )
    adopt(a)
    assert store.read(a)[5]["name"] == ["a1", "a2", "a3"]
    without(a, lambda lock, ring: lock == 1)
    told = ok("groom.check").outputs["problems"]
    assert {r["lock"] for r in told} <= {"", "a1", "a3"}
    ok("groom.solve")
    ok("groom.repair")
    without(live.hair(bpy.context.scene)[0], lambda lock, ring: True)
    ok("groom.solve")
    ok("groom.check")


def test_an_empty_mesh_is_not_taken_for_hair(head):
    from mrelay.character.groom import store

    o = bpy.data.objects.new("空", bpy.data.meshes.new("空"))
    bpy.context.scene.collection.objects.link(o)
    o.select_set(True)
    out = call("groom.adopt")
    assert not out.ok and "一个面都没有" in out.message
    assert not store.is_hair(o)


# ---------------------------------------------------------------- the net
def test_flat_locks_are_left_as_they_are(head):
    """Straight ones at an angle and ones that curl outwards: no hole, and no side turned in."""
    s = np.linspace(0, 1, 9)
    out = strip("外翘", np.c_[-1.45 - 1.2 * (s - 0.45) ** 2, 6.3 - 2 * s])
    flat = strip("直", np.c_[np.full(9, -1.7), 6 - 2 * s], 0.15)
    flat.data.transform(Matrix.Rotation(0.3, 4, "Z"))
    objects = adopt(out, flat)
    before = [[tuple(p.vertices) for p in o.data.polygons] for o in objects]
    assert not {"破洞", "面朝反了"} & set(problems())
    ok("groom.repair", sew=False, solve=False)
    assert before == [[tuple(p.vertices) for p in o.data.polygons] for o in objects]
    # but one face that looks the other way than the rest is found
    out.data.polygons[5].flip()
    assert problems()["面朝反了"] == 1


@pytest.mark.parametrize("section", ("平片", "无底三角"))
def test_open_sections_can_be_checked_and_repaired(head, section):
    from mrelay.character.groom import live

    ok(
        "groom.add_group",
        part="前发",
        kind="ROW",
        values=json.dumps({"hair.section": section, "fill.count": 3}),
    )
    (o,) = live.hair(bpy.context.scene)
    many = len(o.data.polygons)
    assert "破洞" not in problems()
    ok("groom.repair", sew=False, solve=False)
    assert len(live.hair(bpy.context.scene)[0].data.polygons) == many


def test_triangles_are_no_merged_points(head):
    import bmesh

    from mrelay.character.groom import mend

    (o,) = adopt(tube("a", 0, -1.8, 4, 6, 0.2))
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(o.data)
    bm.free()
    many = len(o.data.vertices)
    assert "发尖并成一点" not in kinds(mend.mend(o, 1.0, write=True))
    assert len(o.data.vertices) == many


# ---------------------------------------------------------------- sewing and taking back
def test_loose_locks_are_sewn_whatever_their_order(head):
    from mrelay.character.groom import live

    names = "丁丙乙甲"  # objects come by name: the furthest one first
    row = [tube(n, x, -1.9, 4.4, 6.4, 0.2) for n, x in zip(names, (1.5, 1.15, 0.8, 0.45), strict=True)]
    adopt(tube("0大", 0, -1.9, 4, 7, 0.3, 16), *row[::-1])
    out = ok("groom.repair", solve=False)
    assert "散着的发束" not in kinds(out.outputs["problems"]), out.message
    (o,) = live.hair(bpy.context.scene)
    assert max(edges_of(o).values()) == 2


@pytest.mark.parametrize("scale", ((-1, -1), (1, -1)))
def test_mirrored_objects_are_sewn(head, scale):
    a, b = tube("宽", 0, -1.6, 4, 7, 0.6), tube("细", 0.1, -2.0, 4.6, 6.2, 0.08)
    a.scale.x, b.scale.x = scale
    adopt(a, b)
    out = ok("groom.repair", solve=False)
    assert not {"散着的发束", "面朝反了"} & set(kinds(out.outputs["problems"])), out.message


def test_two_objects_on_one_mesh_are_sewn_without_mixing_their_locks(head):
    from mrelay.character.groom import live, store

    a = tube("a", 0.3, -1.8, 4, 6.5, 0.35)
    b = bpy.data.objects.new("b", a.data)
    b.location.x = -0.6
    bpy.context.scene.collection.objects.link(b)
    adopt(a, b)
    ok("groom.repair", solve=False)
    (o,) = live.hair(bpy.context.scene)
    assert set(store.read(o)[5]["face"]) == {0, 1}


def test_what_the_stack_did_is_not_done_twice_after_sewing(head):
    from mrelay.character.groom import live, store

    a, b = tube("宽", 0, -1.6, 4, 7, 0.6), tube("细", 0.1, -2.0, 4.6, 6.2, 0.08)
    b.data.transform(Matrix.Scale(0.1, 4))
    b.matrix_world = Matrix.Scale(10, 4)
    adopt(a, b)
    ok("groom.add", tool="SLIDE", values='{"root": 10, "mid": 20, "tip": 30}')

    def tip():
        for o in live.hair(bpy.context.scene):
            x = store.read(o)
            if "细1" in x[5]["name"]:
                return store.world(o)[0][x[5]["lines"][x[5]["name"].index("细1")][1][-1]]

    before = tip()
    ok("groom.repair", solve=False, net=False)
    ok("groom.shape")
    assert np.allclose(tip(), before, atol=1e-4)


def test_a_stage_taken_back_keeps_the_objects(head, monkeypatch):
    from mrelay.character.groom import live, repair

    a, b = adopt(tube("a", 0, -2, 3, 6, 0.5, 9), tube("b", 0.1, -2.05, 3, 6, 0.5, 9))
    pin = bpy.data.objects.new("pin", None)
    bpy.context.scene.collection.objects.link(pin)
    pin.parent, before = a, at(a)

    def spoil(context):
        for v in a.data.vertices:
            v.co *= 0
        repair.author._drop(b)
        raise ValueError("半路停下")

    monkeypatch.setattr(repair, "STAGES", (("net", "弄坏", spoil),))
    assert "半路停下" in ok("groom.repair").message
    assert pin.parent == a and np.allclose(at(a), before)
    assert [o.name for o in live.hair(bpy.context.scene)] == ["a", "b"]
    assert not [o for o in bpy.data.objects if ".0" in o.name]


@pytest.mark.parametrize("gone", (False, True))
def test_hair_in_an_excluded_collection_can_be_taken_back(head, gone):
    from mrelay.character.groom import author, live, repair

    a, b = adopt(tube("a", 0, -2, 3, 6, 0.5, 9), tube("b", 1.2, -1.6, 3, 6, 0.2, 9))
    shut_away(a)
    b.hide_set(True)
    before, kept = at(a), repair.Kept(bpy.context.scene)
    if gone:
        author._drop(a)
        author._drop(b)
    else:
        a.data.vertices[0].co.z += 1
    kept.back()
    assert [o.name for o in live.hair(bpy.context.scene)] == ["a", "b"]
    assert np.allclose(at(bpy.data.objects["a"]), before) and bpy.data.objects["b"].hide_get()


def test_how_much_of_a_fault_there_is_counts_too():
    from mrelay.character.groom import repair

    def cost(*rows):
        return repair.cost(
            repair._together([{"kind": k, "lock": n, "text": "", "faces": f} for k, n, f in rows])
        )

    assert (
        cost(("穿身体", "a", 1)) < cost(("穿身体", "a", 50)) < cost(("穿身体", "a", 1), ("穿身体", "a", 200))
    )
    assert cost(("穿身体", "a", 5000)) < cost(
        ("穿身体", "a", 1), ("穿身体", "b", 1)
    )  # one lock less is worth more


# ---------------------------------------------------------------- where the points are
def test_hair_with_shape_keys_moves_where_one_sees_it(head):
    (o,) = adopt(tube("a", 0, -0.95, 4.6, 6.4, 0.2))
    o.shape_key_add(name="Basis")
    smile = o.shape_key_add(name="笑")
    smile.value, smile.data[0].co.z = 0, smile.data[0].co.z + 0.5
    before = at(o)
    ok("groom.solve")
    bpy.context.view_layer.update()
    seen = np.array([v.co[:] for v in o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices])
    assert np.abs(at(o) - before).max() > 0.03
    assert np.allclose(seen, at(o), atol=1e-6)
    away = np.array([p.co[:] for p in smile.data]) - at(o)
    assert np.allclose(away[0], (0, 0, 0.5), atol=1e-5) and np.abs(away[1:]).max() < 1e-5


def test_a_mirrored_head_keeps_hair_out(head):
    head.scale.x = -1
    (o,) = adopt(tube("a", 0, -0.95, 4.6, 6.4, 0.2))
    ok("groom.solve")
    assert "穿身体" not in problems()
    assert at(o)[20:30, 1].mean() < -0.9


# ---------------------------------------------------------------- operators
def test_an_operator_for_a_lock_takes_all_its_points_along(head):
    from mrelay.character.groom import live, store

    data = {"part": "前发", "kind": "DRAW", "values": json.dumps({"hair.tips": 3, "hair.width": 0.5})}
    ok("groom.add_group", **data)
    ok("groom.draw", group="前发", points="[[0, 0.1, 0], [0, 0.5, 0.05], [0, 0.9, 0.05]]", name="中")
    (o,) = live.hair(bpy.context.scene)
    x, before = store.read(o), at(o)
    ok("groom.add", tool="LENGTH", values='{"amount": 0.5}', lock="中")
    assert x[5]["name"] == ["中", "中·尖2", "中·尖3"]
    for lines in x[5]["lines"]:
        assert np.linalg.norm(at(o)[lines[1][-1]] - before[lines[1][-1]]) > 0.05


# ---------------------------------------------------------------- the other side
@pytest.mark.parametrize(
    "hair",
    (
        {"sweep": 1, "join": 0.1},
        {"hook_side": 60},
        {"tips": 2},
        {"tips": 3},
        {"tips": 2, "tip_side": -1},
        {"shift_x": 20},
    ),
    ids=str,
)
def test_a_lock_turned_over_is_its_mirror_image(head, hair):
    from mrelay.character.groom import live, style

    skin = live.place(bpy.context.scene)[0]
    line = [[0.1 * t + 0.15, -0.2 - 0.6 * t, 0] for t in np.linspace(0, 1, 5)]

    def far(a, b):
        a, b = np.asarray(a) * [-1, 1, 1], np.asarray(b)
        return np.linalg.norm(a[:, None] - b[None], axis=2).min(1).max()

    for own, shared in ((hair, {}), ({}, hair)):  # said for the lock, or for the whole group
        data = style.new()
        g = style.add_group(data, "前发", "draw", "g", hair=shared)
        s = style.add_strand(g, line, "a", **own)
        first = style.build_group(g, skin)[0]
        style.flip(data, "g")
        assert far(first, style.build_group(g, skin)[0]) < 0.01
        style.flip(data, "g", "a")  # and back, by itself
        assert far(first * [-1, 1, 1], style.build_group(g, skin)[0]) < 0.01
        assert s["hair"].keys() <= {*hair, "tip_side"}


# ---------------------------------------------------------------- hood
def test_a_hood_that_cannot_be_made_changes_nothing(folder, head):
    from mrelay.character.groom import author, live

    groom_rows.load("长直")
    for o in live.hair(bpy.context.scene):  # as if it came from elsewhere
        del o[author.MINE]
    del bpy.context.scene[author.KEY]
    locks, names = drawn(folder), [o.name for o in live.hair(bpy.context.scene)]
    lost = {"刘海左": {**locks["刘海左"], "under": "没有这束"}}
    grown = {"碎": {"back": locks["后中"]["back"], "from": "尾巴"}}
    for bad in (locks | lost, locks | grown):  # one is refused before the hair is made, one while it is made
        assert not call("groom.hood", locks=json.dumps(bad), look=False).ok
        assert [o.name for o in live.hair(bpy.context.scene)] == names
        assert not any(o.hide_get() or o.hide_render for o in live.hair(bpy.context.scene))
    ok("groom.hood", locks=json.dumps(locks), look=False)
    assert [o.name for o in live.hair(bpy.context.scene)] == ["Hair.罩子"]
    # a circle is seen before the hood is made anew
    ok("groom.over", pairs="刘海右>刘海左")
    before = at(live.hair(bpy.context.scene)[0])
    a, b = {**locks["刘海右"], "under": "后"}, {**locks["后"], "under": "刘海右", "tips": 1}
    out = call("groom.hood", locks=json.dumps({"刘海右": a, "后": b}), look=False)
    assert not out.ok and "绕成圈" in out.message
    after = at(live.hair(bpy.context.scene)[0])
    assert after.shape == before.shape and np.allclose(after, before)


def test_a_hood_takes_hair_in_an_excluded_collection_as_its_ruler(folder, head):
    from mrelay.character.groom import live

    groom_rows.load("长直")
    old = live.hair(bpy.context.scene)
    shut_away(old[0])
    ok("groom.hood", locks=json.dumps(drawn(folder)), look=False, form=",".join(o.name for o in old))
    assert all(live.RULER in o and o.hide_render for o in old)


def test_a_hood_beside_two_objects_on_one_mesh_is_refused_first(folder, head):
    from mrelay.character.groom import author, live

    a = tube("a", 1.4, 0.3, 4, 6, 0.2)
    b = bpy.data.objects.new("b", a.data)
    bpy.context.scene.collection.objects.link(b)
    adopt(a, b)
    (ruler,) = adopt(tube("尺", 0, -1.8, 4, 6, 0.4))
    out = call("groom.hood", locks=json.dumps(drawn(folder)), look=False, form="尺")
    assert not out.ok and "共用一份网格" in out.message
    assert not author.read(bpy.context.scene)["groups"]
    assert not ruler.hide_get() and {o.name for o in live.hair(bpy.context.scene)} == {"a", "b", "尺"}


def test_a_view_held_back_for_judging_does_not_stop_the_hood(folder, head):
    side = {"侧前": drawn(folder)["侧前"]}
    seen = [k for k in side["侧前"] if k in ("front", "left", "right", "back")]
    state().held = json.dumps(seen)
    try:
        out = ok("groom.hood", locks=json.dumps(side))
    finally:
        state().held = ""
    assert "picture" not in out.outputs and f"{seen[0]} 留出来验收了" in out.message
    assert "picture" in ok("groom.hood", locks=json.dumps(side)).outputs


def test_the_other_side_of_a_hood_is_a_mirror_image(folder, head):
    from mrelay.character.groom import author, live, style

    side = drawn(folder)["侧前"] | {"tips": 2, "shift_x": 15}
    ok("groom.hood", locks=json.dumps({"侧前": side}), look=False)
    (g,) = author.read(bpy.context.scene)["groups"]
    skin = live.place(bpy.context.scene)[0]
    a, b = (style.build_group({**g, "strands": [s]}, skin)[0] for s in g["strands"])
    assert np.linalg.norm((a * [-1, 1, 1])[:, None] - b[None], axis=2).min(1).max() < 0.02


# ---------------------------------------------------------------- rows
@pytest.mark.parametrize("position, interval, hairline", ((-45, 90, 0), (135, 90, 0.1), (105, 150, 0.02)))
def test_locks_of_a_row_are_as_wide_as_the_way_to_the_next(head, position, interval, hairline):
    from mrelay.character.groom import fill, guide, live

    net = guide.Guide(live.place(bpy.context.scene)[0])
    params = {"count": 5, "position": position, "interval": interval, "hairline": hairline, "cover": 1}
    wide = fill.widths(net, fill.row(params, guide.HEAD / net.reach), params)
    assert wide.max() < 1.3 * wide.min()


def test_a_stroke_keeps_a_name_of_its_own():
    from mrelay.character.groom import style

    g = style.add_group(style.new(), "前发", "draw", "g")
    for name in "ab":
        style.add_strand(g, [[0, 0, 0], [0, -0.5, 0]], name)
    for wrong in ("a", "", 5):
        with pytest.raises(ValueError):
            style.change(g, "b.name", wrong)
    style.change(g, "b.name", "b")
    style.change(g, "b.name", "c")
    assert [s["name"] for s in g["strands"]] == ["a", "c"]
