"""Making hair from nothing: the data, the shapes, and the operations a user or an agent calls."""

import itertools
import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import groom_rows  # noqa: E402

FOLDER = None


def call(op, /, **values):
    from mrelay.core.ops import REGISTRY

    return REGISTRY.invoke(op, values, bpy.context, actor="test", project_root=FOLDER)


def ok(op, /, **values):
    result = call(op, **values)
    assert result.ok, result.message
    return result


def points(obj):
    out = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", out)
    return out.reshape(-1, 3).astype(float)


@pytest.fixture(autouse=True)
def empty(enabled):
    from mrelay.character.groom import author

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    scene = bpy.context.scene
    state = scene.mrelay_groom
    for rows in (state.steps, state.locks, state.groups, state.problems):
        rows.clear()
    state.head = state.body = None
    state.over = state.words = state.log = state.held = ""
    if author.KEY in scene:
        del scene[author.KEY]


# height over width, how big, where: no hairstyle may know any of it
SHAPES = {"tall": ((0.8, 1.0, 1.25), 1.0, (0, 0, 5)), "wide": ((1.5, 1.2, 1.0), 0.11, (3, -2, 0.4))}


@pytest.fixture(params=SHAPES)
def head(request):
    scale, size, at = SHAPES[request.param]
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1, location=at)
    obj = bpy.context.object
    obj.name = "Head"
    obj.scale = [size * s for s in scale]
    bpy.context.view_layer.update()
    return obj


def hair_of(group):
    return bpy.data.objects[f"Hair.{group}"]


def test_every_preset_fits_a_head_it_has_never_seen(head):
    from mrelay.character.groom import author, live

    assert len(author._presets()) >= 3
    for name in author._presets():
        ok("groom.load_preset", name=name)
        objects = live.hair(bpy.context.scene)
        assert "Hair.罩子" in [o.name for o in objects]  # one sheet, the rest lies under it
        for o in objects:
            assert all(p.loop_total == 4 for p in o.data.polygons)
        result = ok("groom.solve")
        assert result.outputs["problems"] == []
        ok("groom.delete", group="整头")
        assert not live.hair(bpy.context.scene)


def test_one_stroke_on_the_guide_is_one_lock(head):
    result = ok(
        "groom.draw", part="翘毛", points="[[60, 0.2, 0], [70, 0.6, 0.05], [80, 0.9, 0.2]]", name="一笔"
    )
    group = result.outputs["group"]
    obj = hair_of(group)
    many = len(obj.data.polygons)
    assert result.outputs["locks"] == ["一笔"] and many > 20
    top = max((head.matrix_world @ v.co).z for v in head.data.vertices)
    assert points(obj)[:, 2].max() < top + 0.3 * head.dimensions.z
    assert points(obj)[:, 0].mean() > head.location.x  # 60 to 80 degrees is the character's left
    ok("groom.set_params", group=group, lock="一笔", values='{"smoothness": 24, "section": "菱形"}')
    assert len(hair_of(group).data.polygons) == 24 * 4  # so many steps, four columns
    result = call("groom.draw", group=group, points="[[1, 2]]")
    assert not result.ok


def test_a_curve_drawn_in_the_view_lands_where_it_was_drawn(head):
    x, y, z = head.location
    w, _, h = (0.5 * v for v in head.dimensions)
    line = [(x + 1.15 * w * np.sin(a), y, z + 1.15 * h * np.cos(a)) for a in np.linspace(0.3, 1.6, 9)]
    data = bpy.data.curves.new("画", "CURVE")
    data.dimensions = "3D"
    spline = data.splines.new("POLY")
    spline.points.add(len(line) - 1)
    for p, at in zip(spline.points, line, strict=True):
        p.co = (*at, 1)
    curve = bpy.data.objects.new("画", data)
    bpy.context.scene.collection.objects.link(curve)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    curve.select_set(True)
    bpy.context.view_layer.objects.active = curve
    bpy.ops.object.mode_set(mode="EDIT")  # as one draws it
    result = ok("groom.draw", part="鬓角", values='{"root_in": 0, "width": 0.05, "thickness": 0.02}')
    p = points(hair_of(result.outputs["group"]))
    away = np.linalg.norm(p[:, None] - np.array(line)[None], axis=2).min(1)
    assert away.max() < 0.16 * head.dimensions.z


def test_parameters_can_be_listed_changed_and_put_back(head):
    ok("groom.add_group", part="前发", values='{"fill.count": 5}')
    ok("groom.add_group", part="后发", values='{"fill.count": 7}')
    rows = {r["path"]: r for r in ok("groom.params", group="前发").outputs["params"]}
    assert rows["fill.count"]["value"] == 5 and rows["fill.count"]["own"]
    assert {"guide.height", "hair.width", "hair.curve", "hair.section", "fill.interval"} <= set(rows)
    for r in rows.values():
        assert r["text"]
    begin = points(hair_of("后发"))
    ok("groom.set_params", group="前发,后发", values='{"hair.thickness": 0.2}')
    assert np.abs(points(hair_of("后发")) - begin).max() > 1e-4
    ok("groom.set_params", group="前发,后发", values='{"hair.thickness": null}')
    assert np.abs(points(hair_of("后发")) - begin).max() < 1e-5
    # one lock of the row: the others stay
    before = points(hair_of("前发"))
    ok("groom.set_params", group="前发", lock="前发·2", values='{"length": 0.5}')
    each = len(before) // 5
    away = np.abs(points(hair_of("前发")) - before).max(1).reshape(5, each).max(1)
    assert away[1] > 1e-3 and np.delete(away, 1).max() < 1e-5
    # a width that is asked for is used
    result = ok("groom.set_params", group="前发", values='{"hair.width": 0.2}')
    assert "定宽" in result.message
    for wrong in ('{"hair.nothing": 1}', '{"hair.width": 99}', '{"fill.count": "many"}', "[1]", "{"):
        assert not call("groom.set_params", group="前发", values=wrong).ok
    assert not call("groom.set_params", group="前发", lock="前发·9", values='{"length": 0.5}').ok


def test_a_failed_change_leaves_everything_as_it_was(head):
    from mrelay.character.groom import author

    ok("groom.add_group", part="前发")
    before = bpy.context.scene[author.KEY], points(hair_of("前发"))
    assert not call("groom.set_params", group="前发", values='{"hair.thickness": 0.3, "hair.width": -1}').ok
    assert bpy.context.scene[author.KEY] == before[0]
    assert np.array_equal(points(hair_of("前发")), before[1])


def test_mirrored_copy_is_the_mirror(head):
    ok(
        "groom.add_group",
        part="鬓角",
        values='{"fill.count": 3, "fill.position": 55, "fill.interval": 40, "fill.uneven_length": 0.4,'
        ' "fill.bend": 20}',
    )
    ok("groom.set_params", group="鬓角", lock="1", values='{"length": 0.7}')
    result = ok("groom.duplicate", group="鬓角")
    a, b = points(hair_of("鬓角")), points(hair_of(result.outputs["name"]))
    b[:, 0] = 2 * head.location.x - b[:, 0]
    away = np.linalg.norm(a[:, None] - b[None], axis=2).min(1)
    assert away.max() < 0.02 * head.dimensions.z
    # a drawn lock as well
    ok(
        "groom.draw",
        part="翘毛",
        points="[[60, 0.2, 0], [70, 0.9, 0.2]]",
        name="左",
        values='{"twist": 0.25}',
    )
    ok("groom.duplicate", group="翘毛", lock="左")
    p = points(hair_of("翘毛"))
    left, right = p[: len(p) // 2], p[len(p) // 2 :]
    right[:, 0] = 2 * head.location.x - right[:, 0]
    assert np.linalg.norm(left[:, None] - right[None], axis=2).min(1).max() < 0.02 * head.dimensions.z


def test_a_row_turned_into_strokes_keeps_its_shape(head):
    ok("groom.add_group", part="前发", values='{"fill.count": 4, "fill.uneven": 0.5, "fill.bend": 15}')
    ok("groom.set_params", group="前发", lock="2", values='{"length": 0.6, "twist": 0.1}')
    before = points(hair_of("前发"))
    ok("groom.convert", group="前发")
    assert np.abs(points(hair_of("前发")) - before).max() < 2e-3 * head.dimensions.z
    names = ok("groom.list").outputs["groups"][0]["locks"]
    ok("groom.edit_strand", group="前发", lock=names[0], points="[[0, 0.1, 0], [10, 0.5, 0], [20, 0.8, 0.1]]")
    low = points(hair_of("前发"))[:, 2].min()
    ok(
        "groom.edit_strand",
        group="前发",
        lock=names[0],
        how="EXTEND",
        points="[[25, 1.2, 0.1], [25, 1.5, 0.1]]",
    )
    assert points(hair_of("前发"))[:, 2].min() < low - 0.05 * head.dimensions.z
    ok("groom.edit_strand", group="前发", how="SIMPLIFY", keep=4)
    rows = ok("groom.params", group="前发", lock=names[1]).outputs["params"]
    assert len(rows[-1]["value"]) == 4
    ok("groom.delete", group="前发", lock=names[0])
    assert len(ok("groom.list").outputs["groups"][0]["locks"]) == 3


def test_what_was_moved_by_hand_survives_a_change_of_the_group(head):
    ok("groom.add_group", part="前发")
    obj = hair_of("前发")
    step = 0.05 * head.dimensions.z
    obj.data.vertices[40].co.x += step
    begin = points(obj)
    ok("groom.set_params", group="前发", values='{"hair.thickness": 0.11}')
    ok("groom.set_params", group="前发", values='{"hair.thickness": null}')
    assert np.abs(points(hair_of("前发")) - begin).max() < 1e-3 * head.dimensions.z
    result = ok("groom.set_params", group="前发", values='{"hair.smoothness": 20}')
    assert "没能带过来" in result.message


def _facing_out(obj, head):
    """Share of the area that looks away from the middle of the head, 0..1, and the volume the faces hold."""
    out = area = volume = 0
    for p in obj.data.polygons:
        away = obj.matrix_world @ p.center - head.location
        look = (obj.matrix_world.to_3x3() @ p.normal).dot(away)
        out, area, volume = out + p.area * (look > 0), area + p.area, volume + p.area * look
    return out / area, volume


STROKE = "[[60, 0.2, 0.05], [62, 0.6, 0.05], [64, 0.9, 0.1]]"


def test_every_section_faces_out(head):
    from mrelay.character.groom import strand

    for section, kind in strand.SECTIONS.items():
        result = ok("groom.draw", part="翘毛", points=STROKE, values=json.dumps({"section": section}))
        group = result.outputs["group"]
        share, volume = _facing_out(hair_of(group), head)
        assert volume > 0, section
        if not kind["closed"]:  # one sheet: all of it is seen from outside
            assert share > 0.99, section
        found = {p["kind"] for p in ok("groom.check").outputs["problems"]}
        assert "面朝反了" not in found, section
        ok("groom.delete", group=group)


def test_a_lock_that_grows_out_of_a_loose_one_faces_the_same_way(head):
    group = ok("groom.draw", part="后发", points=STROKE, name="大", values='{"width": 0.9}').outputs["group"]
    ok("groom.draw", group=group, points="[[62, 0.5, 0.1], [66, 0.8, 0.2], [70, 1.0, 0.3]]", name="小")
    ok("groom.set_params", group=group, lock="小", values='{"from": "大"}')
    assert "面朝反了" not in {p["kind"] for p in ok("groom.check").outputs["problems"]}
    assert _facing_out(hair_of(group), head)[1] > 0


def test_a_file_from_before_keeps_what_was_moved_by_hand(head, tmp_path):
    """Up to 2026-12 the faces of single locks were wound the other way round, and files are full of them."""
    group = ok("groom.draw", part="翘毛", points=STROKE).outputs["group"]
    obj = hair_of(group)
    old = [(f[0], f[3], f[2], f[1]) for f in (tuple(p.vertices) for p in obj.data.polygons)]
    for p, corners in zip(obj.data.polygons, old, strict=True):
        p.vertices = corners
    obj.data.update()
    obj.data.vertices[20].co.x += 0.05 * head.dimensions.z
    begin, name = points(obj), head.name
    assert _facing_out(obj, head)[1] < 0
    path = str(tmp_path / "old.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)

    head, high = bpy.data.objects[name], bpy.data.objects[name].dimensions.z
    result = ok("groom.set_params", group=group, values='{"hair.thickness": 0.11}')
    assert "没能带过来" not in result.message
    ok("groom.set_params", group=group, values='{"hair.thickness": null}')
    obj = hair_of(group)
    assert np.abs(points(obj) - begin).max() < 1e-3 * high
    assert _facing_out(obj, head)[1] > 0


def test_a_change_from_inside_edit_mode_keeps_the_edit(head):
    ok("groom.add_group", part="前发")
    obj = hair_of("前发")
    begin = points(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    import bmesh

    mesh = bmesh.from_edit_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    mesh.verts[40].co.z -= 0.05 * head.dimensions.z
    bmesh.update_edit_mesh(obj.data)
    ok("groom.set_params", group="前发", values='{"hair.lift": 0}')
    away = np.abs(points(hair_of("前发")) - begin).max(1)
    assert away.argmax() == 40 and away[40] == pytest.approx(0.05 * head.dimensions.z, rel=0.01)


def test_stack_and_new_hair_work_together(head):
    ok("groom.add_group", part="前发")
    plain = points(hair_of("前发"))
    ok("groom.add", tool="CURL", values='{"amount": 0.2}')
    curled = points(hair_of("前发"))
    assert np.abs(curled - plain).max() > 1e-3
    ok("groom.set_params", group="前发", values='{"hair.thickness": 0.12}')
    ok("groom.set_params", group="前发", values='{"hair.thickness": null}')
    assert np.abs(points(hair_of("前发")) - curled).max() < 1e-4 * head.dimensions.z  # once, not twice
    bpy.context.scene.mrelay_groom.steps[0].enabled = False
    assert np.abs(points(hair_of("前发")) - plain).max() < 1e-4 * head.dimensions.z


def test_dragged_guide_moves_the_hair(head):
    ok("groom.add_group", part="后发", values='{"guide.size_x": 1.2, "guide.turn_z": 30}')
    ok("groom.guide", group="后发", how="CAGE")
    cage = next(o for o in bpy.data.objects if o.name.startswith("引导面"))
    assert len(cage.data.vertices) == 41
    before = points(hair_of("后发"))
    was = points(cage)
    step = 0.2 * head.dimensions.z
    for v in cage.data.vertices[1:]:
        if v.index % 5 == 0:  # the lowest row of the cage
            v.co.z -= step
    want = points(cage)
    ok("groom.guide", group="后发", how="TAKE")
    assert np.abs(points(cage) - want).max() < 0.02 * head.dimensions.z  # it stays where it was dragged to
    after = points(hair_of("后发"))
    assert before[:, 2].min() - after[:, 2].min() > 0.5 * step
    assert np.abs(was - want).max() > 0.9 * step
    ok("groom.guide", group="后发", how="HIDE")
    assert not any(o.name.startswith("引导面") for o in bpy.data.objects)


def test_a_guide_dragged_on_one_side_can_be_mirrored(head):
    from mrelay.character.groom import author

    ok("groom.add_group", part="后发")
    ok("groom.guide", group="后发", how="CAGE")
    cage = next(o for o in bpy.data.objects if o.name.startswith("引导面"))
    step = 0.1 * head.dimensions.z
    cage.data.vertices[1 + 2 * 5 + 3].co.x += step  # column 2 is the character's left, row 4
    ok("groom.guide", group="后发", how="TAKE", mirror=True)
    moved = author.read(bpy.context.scene)["groups"][0]["guide"]["points"]
    assert set(moved) == {"2,4", "6,4"}
    assert moved["2,4"][0] == pytest.approx(-moved["6,4"][0], abs=1e-4) and moved["2,4"][0] > 0


def test_presets_go_to_a_file_and_back(head, tmp_path, monkeypatch):
    from mrelay.blender import prefs

    monkeypatch.setattr(prefs, "project_root", lambda: tmp_path)
    monkeypatch.setitem(globals(), "FOLDER", tmp_path)
    groom_rows.load("短发", parts="前发,鬓角")
    ok("groom.draw", part="翘毛", points="[[60, 0.2, 0], [70, 0.9, 0.2]]")
    before = {o.name: points(o) for o in bpy.data.objects if o.name.startswith("Hair.")}
    ok("groom.save_preset", path="mine.json")
    assert not call("groom.save_preset", path="mine.json").ok
    assert not call("groom.save_preset", path="../mine.json").ok
    ok("groom.delete", group="整头")
    ok("groom.load_preset", path="mine.json")
    after = {o.name: points(o) for o in bpy.data.objects if o.name.startswith("Hair.")}
    assert before.keys() == after.keys()
    for k, p in before.items():
        assert np.abs(p - after[k]).max() < 1e-4 * head.dimensions.z
    (tmp_path / "bad.json").write_text(
        '{"version": 1, "groups": [{"part": "前发", "kind": "fill"}]}', "utf-8"
    )
    assert not call("groom.load_preset", path="bad.json").ok


def test_groups_can_be_renamed_hidden_and_swapped(head):
    from mrelay.character.groom import style

    state = bpy.context.scene.mrelay_groom
    groom_rows.load("短发")
    count = len(ok("groom.list").outputs["groups"])
    ok("groom.set_params", group="前发", values='{"name": "刘海", "part": "翘毛"}')
    assert "Hair.刘海" in bpy.data.objects and "Hair.前发" not in bpy.data.objects
    assert {g.name: g.layer for g in state.groups}["刘海"] == style.PARTS["翘毛"]
    assert not call("groom.set_params", group="刘海", values='{"name": "后发"}').ok
    ok("groom.set_params", group="刘海", values='{"show": false}')
    assert "Hair.刘海" not in bpy.data.objects
    ok("groom.set_params", group="刘海", values='{"show": true}')
    assert "Hair.刘海" in bpy.data.objects
    ok("groom.delete", group="刘海")
    # another back for the same hair: the old back goes, the rest stays
    groom_rows.load("长直", parts="后发", replace=True)
    groups = ok("groom.list").outputs["groups"]
    assert len(groups) == count - 1 and sum(g["part"] == "后发" for g in groups) == 1
    result = call("groom.load_preset", name="长直", parts="底发")
    assert not result.ok  # there is one already
    low = min(points(o)[:, 2].min() for o in bpy.data.objects if o.name.startswith("Hair."))
    assert low < head.location.z - 1.2 * head.dimensions.z


def test_the_surface_to_draw_on_is_where_the_hair_goes(head):
    ok("groom.add_group", part="翘毛", kind="DRAW", values='{"guide.offset": 0.2, "hair.root_in": 0}')
    ok("groom.guide", group="翘毛", how="SURFACE")
    net = next(o for o in bpy.data.objects if o.name.startswith("引导面"))
    at = [1 + 8 * 16 + k for k in range(1, 12)]  # down one column of it
    line = points(net)[at]
    data = bpy.data.hair_curves.new("毛")
    data.add_curves([len(line)])
    data.points.foreach_set("position", line.astype(np.float32).ravel())
    curve = bpy.data.objects.new("毛", data)
    bpy.context.scene.collection.objects.link(curve)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    curve.select_set(True)
    ok("groom.draw", group="翘毛", keep=11, values='{"width": 0.04, "thickness": 0.01}')
    p = points(hair_of("翘毛"))
    fine = np.concatenate([np.linspace(a, b, 20) for a, b in itertools.pairwise(line)])
    assert np.linalg.norm(p[:, None] - fine[None], axis=2).min(1).max() < 0.02 * head.dimensions.z
    ok("groom.set_params", group="翘毛", values='{"guide.offset": 0.4}')
    assert np.abs(points(net)[at] - line).max() > 0.03 * head.dimensions.z  # it follows the slider


def test_half_a_head_with_a_mirror_is_a_whole_head(head):
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(head.data)
    cut = [*mesh.verts, *mesh.edges, *mesh.faces]
    bmesh.ops.bisect_plane(mesh, geom=cut, plane_co=(0, 0, 0), plane_no=(1, 0, 0), clear_inner=True)
    mesh.to_mesh(head.data)
    mesh.free()
    head.modifiers.new("m", "MIRROR").use_clip = True
    groom_rows.load("短发", parts="后发")
    p = points(hair_of("后发"))[:, 0] - head.location.x
    assert abs(p.max() + p.min()) < 0.15 * (p.max() - p.min())


def test_merged_hair_is_one_lighter_mesh_of_quads(head):
    from mrelay.character.groom import live, store

    groom_rows.load("短发")
    objects = live.hair(bpy.context.scene)
    before = {o.name: points(o) for o in objects}
    result = ok("groom.merge")
    one = bpy.data.objects[result.outputs["object"]]
    assert not store.is_hair(one) and all(p.loop_total == 4 for p in one.data.polygons)
    assert result.outputs["after"] == len(one.data.polygons) < 0.9 * result.outputs["before"]
    assert len(live.hair(bpy.context.scene)) == len(objects)
    for o in objects:
        assert np.array_equal(points(o), before[o.name])
    # what is left lies on what was there, and every tip is still a ring
    all_ = np.concatenate(list(before.values()))
    assert np.linalg.norm(points(one)[:, None] - all_[None], axis=2).min(1).max() < 1e-4 * head.dimensions.z
    want = int(0.4 * result.outputs["before"])
    result = ok("groom.merge", faces=want)
    assert result.outputs["after"] <= want
    assert sum(o.name.startswith("头发合并") for o in bpy.data.objects) == 1  # made anew, not piled up


def test_without_a_head_it_says_so(enabled):
    result = call("groom.add_group", part="前发")
    assert not result.ok and "头" in result.message
    assert json.loads(bpy.context.scene.get("mrelay_hairstyle", "{}")) == {}


def test_clearing_what_crosses_does_not_crumple_the_form(head):
    """Neighbours cut out of one sheet lie side by side. They were once taken for one over the other."""

    def bends(obj):
        obj.data.update()
        normal = np.array([p.normal[:] for p in obj.data.polygons])
        beside = {}
        for p in obj.data.polygons:
            for key in p.edge_keys:
                beside.setdefault(key, []).append(p.index)
        a, b = np.array([q for q in beside.values() if len(q) == 2]).T
        return np.degrees(np.arccos(np.clip((normal[a] * normal[b]).sum(1), -1, 1)))

    ok("groom.load_preset", name="短发")
    before = bends(hair_of("罩子"))
    left = ok("groom.solve").outputs["problems"]
    assert not [p for p in left if p["kind"] in ("发束互穿", "穿身体")]
    assert np.mean(np.abs(bends(hair_of("罩子")) - before) > 25) < 0.01
