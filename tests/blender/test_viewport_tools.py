"""The viewport tools in Blender: registration, the registry operations and the drags' state machines."""

import math

import bpy
import pytest
from mathutils import Vector

from mrelay.core.ops import REGISTRY


def run(ident, **values):
    result = REGISTRY.invoke(ident, values, bpy.context, actor="agent")
    assert result.ok, result.message
    return result


def clear():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in list(bpy.data.collections):
        if coll.get("mrelay_scatter"):
            bpy.data.collections.remove(coll)


def cube(name, size=1.0, location=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def select(*objects, active=None):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = active or objects[-1]


def world_box(obj):
    points = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return Vector([min(p[a] for p in points) for a in range(3)]), Vector(
        [max(p[a] for p in points) for a in range(3)]
    )


def view3d():
    area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    return area, region


def test_tools_gizmos_and_menus_register(enabled):
    for name in ("MRELAY_GGT_place", "MRELAY_GGT_stretch", "MRELAY_GGT_transform", "MRELAY_GGT_hover"):
        assert bpy.types.GizmoGroup.bl_rna_get_subclass_py(name) is not None, name
    for name in (
        "MRELAY_GT_rotate_ring",
        "MRELAY_GT_raise_arrow",
        "MRELAY_GT_stretch_handle",
        "MRELAY_GT_hover_probe",
    ):
        assert bpy.types.Gizmo.bl_rna_get_subclass_py(name) is not None, name
    for name in (
        "MRELAY_MT_align",
        "MRELAY_PT_scatter_settings",
        "MRELAY_OT_scatter_brush",
        "MRELAY_OT_tool_move",
        "MRELAY_OT_tool_stretch",
    ):
        assert getattr(bpy.types, name, None) is not None, name
    area, region = view3d()
    with bpy.context.temp_override(area=area, region=region):
        assert bpy.ops.wm.tool_set_by_id(name="mrelay.transform") == {"FINISHED"}
        tool = bpy.context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
        assert tool.idname == "mrelay.transform"
        assert bpy.ops.wm.tool_set_by_id(name="mrelay.scatter") == {"FINISHED"}
        bpy.ops.wm.tool_set_by_id(name="builtin.select_box")
    from mrelay.ui import viewport

    keys = [item[0] for item in viewport.transform_keymap()]
    assert keys[:3] == ["mrelay.tool_click", "mrelay.tool_click", "mrelay.tool_axis"]
    assert (
        "mrelay.geometry_group" in keys and "mrelay.geometry_ungroup" in keys and "mrelay.lock_probe" in keys
    )


def test_every_new_operation_is_agent_callable_with_a_schema(enabled):
    new = {op.id for op in REGISTRY.all() if op.id.startswith("geometry.")}
    for ident in (
        "geometry.move",
        "geometry.rotate",
        "geometry.scale",
        "geometry.stretch",
        "geometry.set_place_axis",
        "geometry.align",
        "geometry.align_view",
        "geometry.pack",
        "geometry.match_size",
        "geometry.scatter_stamp",
        "geometry.scatter_erase",
        "geometry.scatter_replace",
        "geometry.scatter_apply",
        "geometry.scatter_clear",
        "geometry.scatter_weights",
        "geometry.lock",
        "geometry.group",
        "geometry.ungroup",
        "geometry.add_whiteboard",
    ):
        assert ident in new
        op = REGISTRY.get(ident)
        assert op.agent and op.tool_schema()["name"] == ident
    assert REGISTRY.get("geometry.scatter_clear").effect == "destructive"


def test_move_duplicates_and_keeps_above_ground(enabled):
    clear()
    a = cube("A", location=(0, 0, 0.5))
    select(a)
    run("geometry.move", dx=1.0, dy=2.0, dz=-3.0, duplicate="INSTANCE", ground=True)
    copy = bpy.context.active_object
    assert copy is not a and copy.data is a.data
    assert (a.location - Vector((0, 0, 0.5))).length < 1e-6
    low, _high = world_box(copy)
    assert abs(low.z) < 1e-6 and abs(copy.location.x - 1) < 1e-6


def test_rotate_single_about_its_centre_and_snaps(enabled):
    clear()
    a = cube("A", location=(2, 0, 1))
    select(a)
    result = run("geometry.rotate", angle=50.0, snap=15.0)
    assert result.outputs["angle"] == pytest.approx(45.0)
    assert (a.location - Vector((2, 0, 1))).length < 1e-6
    assert a.rotation_euler.z == pytest.approx(math.radians(45), abs=1e-6)


def test_rotate_several_about_their_bottom_centre(enabled):
    clear()
    a, b = cube("A", location=(-1, 0, 0.5)), cube("B", location=(1, 0, 0.5))
    select(a, b)
    run("geometry.rotate", angle=90.0)
    assert (a.location - Vector((0, -1, 0.5))).length < 1e-5
    assert (b.location - Vector((0, 1, 0.5))).length < 1e-5


def test_scale_keeps_the_bottom_centre(enabled):
    clear()
    a = cube("A", location=(0, 0, 1.5))
    select(a)
    before, _ = world_box(a)
    run("geometry.scale", factor=2.04, snap=True)
    low, high = world_box(a)
    assert abs(low.z - before.z) < 1e-6
    assert (high - low).x == pytest.approx(2.0, abs=1e-5)


def test_stretch_face_keeps_the_opposite_face(enabled):
    clear()
    a = cube("A", size=2.0, location=(0, 0, 1))
    a.rotation_euler.z = math.radians(30)
    bpy.context.view_layer.update()
    select(a)
    run("geometry.stretch", side_x=0, side_y=0, side_z=1, factor_z=1.5)
    low, high = world_box(a)
    assert abs(low.z) < 1e-5 and abs(high.z - 3.0) < 1e-5
    assert a.scale.z == pytest.approx(1.5) and a.scale.x == pytest.approx(1.0)
    assert a.rotation_euler.z == pytest.approx(math.radians(30), abs=1e-6)
    run("geometry.stretch", side_x=1, side_y=1, side_z=1, factor_x=2.0, even=True, centred=True)
    assert tuple(a.scale) == pytest.approx((2.0, 2.0, 3.0))
    assert a.matrix_world.translation.z == pytest.approx(1.5, abs=1e-5)


def test_stretch_several_in_their_world_box(enabled):
    clear()
    a, b = cube("A", location=(0, 0, 0.5)), cube("B", location=(3, 0, 0.5))
    select(a, b)
    run("geometry.stretch", side_x=1, side_y=0, side_z=0, factor_x=2.0)
    assert world_box(a)[0].x == pytest.approx(-0.5, abs=1e-5)
    assert world_box(b)[1].x == pytest.approx(7.5, abs=1e-5)
    assert a.scale.x == pytest.approx(2.0) and a.rotation_euler.z == 0


def test_place_axis_and_surface_alignment_with_turn(enabled):
    clear()
    floor = cube("Floor", size=4.0, location=(0, 0, -2))
    floor.rotation_euler.x = math.radians(20)
    box = cube("Box", location=(0, 0, 5))
    select(box)
    run("geometry.set_place_axis", axis="Z", invert_axis=False)
    run("geometry.place_on_surface", align=True, turn=30.0)
    normal = (floor.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
    up = (box.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
    assert up.dot(normal) > 1 - 1e-6
    assert box.mrelay_place_axis == "Z"


def test_align_distribute_and_to_active(enabled):
    clear()
    a, b, c = cube("A", location=(0, 0, 0)), cube("B", location=(3, 1, 2)), cube("C", location=(10, -1, 5))
    select(a, b, c, active=a)
    run("geometry.align", mode="ALIGN", location_x=False, location_y=False, method_z="MIN")
    assert {round(world_box(o)[0].z, 6) for o in (a, b, c)} == {-0.5}
    assert c.location.x == pytest.approx(10)
    run("geometry.align", mode="DISTRIBUTION", sort_axis="X", location_y=False, location_z=False)
    gaps = sorted((world_box(o)[0].x, world_box(o)[1].x) for o in (a, b, c))
    assert gaps[1][0] - gaps[0][1] == pytest.approx(gaps[2][0] - gaps[1][1], abs=1e-6)
    c.rotation_euler.z = 1.0
    run("geometry.align", mode="ACTIVE", location=False, rotation=True)
    assert all(o.rotation_euler.z == pytest.approx(0.0, abs=1e-6) for o in (b, c))


def test_view_presets_pack_and_match_size(enabled):
    clear()
    a, b = cube("A", location=(0, 0, 0)), cube("B", size=2.0, location=(5, 3, 1))
    select(a, b, active=a)
    area, region = view3d()
    rv3d = area.spaces.active.region_3d
    rv3d.view_rotation = (1.0, 0.0, 0.0, 0.0)
    with bpy.context.temp_override(area=area, region=region):
        run("geometry.align_view", mode="Align_Left")
        assert world_box(a)[0].x == pytest.approx(world_box(b)[0].x)
        run("geometry.pack", mode="ROW", cross_align="NONE")
        boxes = sorted((world_box(o) for o in (a, b)), key=lambda box: box[0].x)
        assert boxes[1][0].x == pytest.approx(boxes[0][1].x)
    select(a, b, active=b)
    run("geometry.match_size", axis="OVERALL")
    assert (world_box(a)[1] - world_box(a)[0]).x == pytest.approx(2.0)


def test_scatter_stamp_erase_replace_apply_clear(enabled):
    clear()
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 0, 0))
    pebble = cube("Pebble", size=0.2, location=(20, 0, 0))
    rock = cube("Rock", size=0.3, location=(22, 0, 0))
    select(pebble)
    settings = bpy.context.scene.mrelay_scatter
    settings.min_dist = 0.3
    result = run("geometry.scatter_stamp", x=0.0, y=0.0, z=0.0, radius=1.0, density=6.0, seed=4)
    count = result.outputs["count"]
    coll = next(c for c in bpy.data.collections if c.get("mrelay_scatter"))
    copies = list(coll.objects)
    assert 0 < count == len(copies) <= round(6 * math.pi)
    for obj in copies:
        assert obj.data is pebble.data
        assert obj.matrix_world.translation.length <= 1.0 + 1e-6
        assert abs(obj.matrix_world.translation.z) < 1e-6
    for i, p in enumerate(copies):
        for q in copies[i + 1 :]:
            assert (p.matrix_world.translation - q.matrix_world.translation).length >= 0.3 - 1e-9
    select(rock)
    replaced = run("geometry.scatter_replace", x=0.0, y=0.0, z=0.0, radius=5.0, seed=1).outputs["count"]
    assert replaced == count and all(o.data is rock.data for o in coll.objects)
    erased = run("geometry.scatter_erase", x=0.0, y=0.0, z=0.0, radius=0.5).outputs["count"]
    assert len(coll.objects) == count - erased
    run("geometry.scatter_weights", seed=3)
    assert 0.1 <= rock.mrelay_scatter_weight <= 2.0
    left = len(coll.objects)
    run("geometry.scatter_apply")
    assert (
        len(coll.objects) == 0
        and sum(1 for o in bpy.context.scene.collection.objects if o.data is rock.data) >= left
    )
    assert not REGISTRY.invoke("geometry.scatter_clear", {}, bpy.context, actor="human").ok


def test_count_scatter_lands_in_the_scatter_collection(enabled):
    clear()
    bpy.ops.mesh.primitive_plane_add(size=4)
    target = bpy.context.active_object
    source = cube("Seed", size=0.1, location=(9, 9, 9))
    select(target, source, active=source)
    run("geometry.scatter", count=5, seed=2)
    coll = next(c for c in bpy.data.collections if c.get("mrelay_scatter"))
    assert len(coll.objects) == 5
    run("geometry.scatter_clear")
    assert len(coll.objects) == 0


def test_lock_group_and_whiteboard(enabled):
    clear()
    a, b = cube("A", location=(0, 0, 0.5)), cube("B", location=(2, 0, 0.5))
    select(a, b)
    group = bpy.data.objects[run("geometry.group", name="桌椅").outputs["group"]]
    assert group["mrelay_group"] == 1 and a.parent is group and b.parent is group
    assert tuple(group.matrix_world.translation) == pytest.approx((1.0, 0.0, 0.0))
    assert (a.matrix_world.translation - Vector((0, 0, 0.5))).length < 1e-6
    select(group)
    run("geometry.group_rename", name="套组")
    assert group.name == "套组"
    run("geometry.ungroup")
    assert a.parent is None and (a.matrix_world.translation - Vector((0, 0, 0.5))).length < 1e-6
    select(a)
    run("geometry.lock")
    assert a.hide_select and not a.select_get()
    run("geometry.lock", action="UNLOCK_ALL")
    assert not a.hide_select
    result = run("geometry.add_whiteboard", preset="16_9")
    board = bpy.data.objects[result.outputs["object"]]
    assert board["mrelay_whiteboard"] and board.dimensions.x == pytest.approx(0.9031, abs=1e-4)
    image = bpy.data.images[result.outputs["image"]]
    assert tuple(image.size) == (2560, 1440)


def test_move_drag_slides_at_height_and_places_on_a_surface(enabled):
    from mrelay.geometry import modal

    clear()
    cube("Table", size=2.0, location=(5, 0, 0))
    a = cube("A", location=(0, 0, 3))
    select(a)
    context = bpy.context
    settings = context.scene.mrelay_place
    settings.orient = "NORMAL"
    drag = modal.MoveDrag(context)
    origin, down = Vector((0, -10, 13)), Vector((0, 10, -10)).normalized()
    drag.enter("slide", origin, down, Vector((0, 0.7, -0.7)))
    drag.slide_to(Vector((2, -10, 13)), down)
    assert tuple(a.location) == pytest.approx((2, 0, 3), abs=1e-5)
    assert drag.height == pytest.approx(2.5, abs=1e-5) and drag.drop_from is not None
    drag.wheel(True, False, False)
    assert drag.turned == pytest.approx(math.radians(15))
    drag.enter("place", Vector((5, 0, 10)), Vector((0, 0, -1)), Vector((0, 0, -1)))
    drag.place_at(Vector((5, 0, 10)), Vector((0, 0, -1)))
    low, _high = world_box(a)
    assert low.z == pytest.approx(1.0, abs=1e-4) and drag.surface_name == "Table" and drag.follows
    assert drag.caption().title == "贴合到「Table」"
    drag.cancel()
    assert tuple(a.location) == pytest.approx((0, 0, 3), abs=1e-6)


def test_move_drag_stops_on_collision(enabled):
    from mrelay.geometry import modal

    clear()
    cube("Wall", size=2.0, location=(3, 0, 1))
    a = cube("A", location=(0, 0, 0.5))
    select(a)
    settings = bpy.context.scene.mrelay_place
    settings.coll_stop = True
    try:
        drag = modal.MoveDrag(bpy.context)
        drag.enter("place", Vector((0, 0, 10)), Vector((0, 0, -1)), Vector((0, 0, -1)))
        drag.place_at(Vector((3.2, 0, 10)), Vector((0, 0, -1)))
        assert drag.overlap == "" or a.location.x < 2.0
        drag.place_at(Vector((2.2, 0.0, 10)), Vector((0.0, 0.0, -1)))
        assert drag.overlap == "Wall" and a.location.x == pytest.approx(0.0, abs=1e-6)
    finally:
        settings.coll_stop = False


def test_stretch_drag_follows_screen_axes(enabled):
    from mrelay.geometry import modal

    clear()
    a = cube("A", size=2.0, location=(0, 0, 1))
    select(a)
    drag = modal.StretchDrag(bpy.context, (0, 0, 1))
    assert drag.valid
    drag.apply((0, 100), [None, None, (0.0, 50.0)], shift=False, alt=False, ctrl=False)
    assert a.scale.z == pytest.approx(2.0, rel=1e-2)
    assert world_box(a)[0].z == pytest.approx(0.0, abs=1e-5)
    drag.cancel()
    assert a.scale.z == pytest.approx(1.0)


def test_arrangement_motion_lands(enabled):
    from mrelay.geometry import modal

    clear()
    a = cube("A", location=(0, 0, 0))
    start = a.location.copy()
    a.location = (3, 0, 0)
    assert modal.motion_begin([(a, start)])
    assert tuple(a.location) == pytest.approx(tuple(start))
    modal.motion_land()
    assert tuple(a.location) == pytest.approx((3, 0, 0))


def test_layout_wall_plane(enabled):
    clear()
    boards = [cube(f"B{i}", location=(i * 0.5, 0, 1 + i)) for i in range(3)]
    for b in boards:
        b.scale.y = 0.02
    bpy.context.view_layer.update()
    select(*boards)
    run("geometry.layout", mode="ROW", plane="WALL", gap=0.1)
    lows = sorted(world_box(b)[0].x for b in boards)
    assert lows[1] - lows[0] == pytest.approx(1.1, abs=1e-5)
    assert len({round(b.matrix_world.translation.y, 6) for b in boards}) == 1


def test_image_hud_skips_back_faces(enabled):
    from mrelay.geometry import group_ops, hud

    clear()
    run("geometry.add_whiteboard", preset="1_1")
    board = bpy.context.active_object
    assert hud.faces_viewer(board, Vector((0, -10, 0)), Vector((0, 1, 0)), True)
    assert not hud.faces_viewer(board, Vector((0, 10, 0)), Vector((0, -1, 0)), True)
    assert hud.size_text(hud.picture_image(board)) == "2048 x 2048 px"
    assert group_ops.WHITEBOARD_PRESETS["1_1"]["pixel_size"] == (2048, 2048)


def test_pointer_picks_through_locked_objects_and_names_groups(enabled):
    from types import SimpleNamespace

    from mrelay.geometry import gizmos, grouping, modal

    clear()
    wall = cube("Wall", size=2.0)
    area, region = view3d()
    center = (region.width / 2, region.height / 2)
    with bpy.context.temp_override(area=area, region=region):
        assert gizmos.hover_target(bpy.context, center) == ("", "")
        wall.hide_select = True
        assert gizmos.hover_target(bpy.context, center) == ("Wall", "locked")
        event = SimpleNamespace(mouse_region_x=center[0], mouse_region_y=center[1])
        first, under = modal.pick(bpy.context, event)
        assert first == wall and under is None
        wall.hide_select = False
        select(wall)
        run("geometry.group")
        bpy.ops.object.select_all(action="DESELECT")
        name, kind = gizmos.hover_target(bpy.context, center)
        assert kind == "group" and grouping.is_group(bpy.data.objects[name])
        assert len(gizmos.hover_edges(bpy.data.objects[name])) == 24


def test_tool_headers_menus_and_context_menu_draw(enabled):
    from types import SimpleNamespace

    from test_ui import Layout, new_log

    from mrelay.ui import viewport

    clear()
    a = cube("A")
    select(a)
    log = new_log()
    layout = Layout(log)
    viewport.draw_transform_settings(bpy.context, layout)
    viewport.draw_scatter_settings(bpy.context, layout)
    scatter = bpy.context.scene.mrelay_scatter
    scatter.use_pressure_radius = scatter.use_random_radius = scatter.use_random_density = True
    scatter.use_pressure_density = scatter.use_random_min_dist = True
    viewport.draw_scatter_settings(bpy.context, layout)
    viewport.MRELAY_MT_align.draw(SimpleNamespace(layout=layout), bpy.context)
    area, region = view3d()
    with bpy.context.temp_override(area=area, region=region):
        bpy.ops.wm.tool_set_by_id(name="mrelay.transform")
        viewport.draw_context_menu(SimpleNamespace(layout=layout), bpy.context)
        bpy.ops.wm.tool_set_by_id(name="builtin.select_box")
    ops = {idname for idname, _text, _props in log["ops"]}
    assert {"mrelay.geometry_align_view", "mrelay.geometry_pack", "mrelay.geometry_match_size"} <= ops
    assert {"mrelay.geometry_scatter_apply", "mrelay.geometry_lock"} <= ops
    assert {"MRELAY_PT_place_settings", "MRELAY_PT_locked", "MRELAY_PT_scatter_random_radius"} <= set(
        log["popovers"]
    )
