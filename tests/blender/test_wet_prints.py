"""Out of the snow and over dry ground: a patch of snow, soaked soles, prints that get paler and dry."""

import json

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import melt, prints, real_size, snow_field, stocking


@pytest.fixture(autouse=True)
def _scene(enabled):
    for kind in ("objects", "meshes", "materials", "node_groups"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    scene = bpy.context.scene
    scene.pop(real_size.METRE, None)
    old = scene.frame_start, scene.frame_end
    scene.frame_start, scene.frame_end = 1, 60
    scene.frame_set(1)
    yield
    scene.frame_start, scene.frame_end = old
    scene.frame_set(1)


def _run(op, ok=True, **how):
    out = REGISTRY.invoke(op, how, bpy.context, actor="human")
    bpy.context.view_layer.update()
    assert out.ok == ok, out.message
    return out


def _block(steps, name="脚"):
    """A box 60 mm wide with a flat, finely cut sole that comes down at each (frame, x) for ten frames."""
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=0.06)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.extrude_region_move(TRANSFORM_OT_translate={"value": (0, 0, 0.05)})
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj = bpy.context.object
    obj.name = name
    for frame, x in steps:
        for off, z in ((-3, 0.1), (0, 0.0), (10, 0.0), (13, 0.1)):
            obj.location = (x, 0, z)
            obj.keyframe_insert("location", frame=frame + off)
    return obj


def _prints():
    return next(o for o in bpy.data.objects if prints.MARK in o)


def _film(frame):
    bpy.context.scene.frame_set(frame)
    obj = _prints()
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out, co = np.empty(len(mesh.vertices)), np.empty(3 * len(mesh.vertices))
    mesh.attributes[prints.FILM].data.foreach_get("value", out)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3), out


EVEN = {"uneven": 0.0, "drips": 0.0}  # the shape alone, without what the water does afterwards
STEPS = ((5, 0.0), (22, 0.2), (39, 0.4))


def test_each_print_is_paler_than_the_one_before():
    _block(STEPS)
    _run("lookdev.wet_prints", objects="脚", wet=1.0, dry=0.0, **EVEN)
    co, film = _film(60)
    wet = [film[np.abs(co[:, 0] - x) < 0.02].mean() for _, x in STEPS]
    assert wet[0] > 0.6
    assert wet[0] > 1.15 * wet[1] > 1.15**2 * wet[2] > 0.1


def test_print_is_as_large_as_the_sole_and_not_there_before_the_step():
    _block(STEPS)
    _run("lookdev.wet_prints", objects="脚", wet=1.0, dry=0.0, **EVEN)
    co, film = _film(60)
    one = co[(np.abs(co[:, 0]) < 0.1) & (film > 0.2)]
    assert np.ptp(one[:, 0]) == pytest.approx(0.06, abs=0.006)
    co, film = _film(18)
    assert film[(np.abs(co[:, :2]) < 0.02).all(axis=1)].min() > 0.5
    assert film[co[:, 0] > 0.15].max() == 0


def test_prints_dry_from_the_thin_ones_on():
    _block(STEPS)
    _run("lookdev.wet_prints", objects="脚", wet=1.0, dry=2.0)
    _, there = _film(20)
    co, later = _film(20 + 30)
    first = np.abs(co[:, 0]) < 0.02
    assert 0 < later[first].mean() < 0.6 * there[first].mean()
    _, gone = _film(400)
    assert gone.max() == 0


def test_same_frame_twice_is_the_same_whatever_came_between():
    _block(STEPS)
    _run("lookdev.wet_prints", objects="脚", wet=1.0)
    _, a = _film(30)
    _film(60)
    _, b = _film(30)
    assert np.array_equal(a, b)


def test_dry_feet_leave_nothing_and_remove_cleans_up():
    foot = _block(STEPS)
    out = _run("lookdev.wet_prints", ok=False, objects="脚")
    assert "干的" in out.message
    many = len(bpy.data.objects)
    _run("lookdev.wet_prints", objects="脚", wet=1.0)
    _run("lookdev.wet_prints", objects="脚", wet=1.0)  # again: not a second one
    assert len(bpy.data.objects) == many + 1
    _run("lookdev.wet_prints", objects="脚", remove=True)
    assert len(bpy.data.objects) == many and foot.name in bpy.data.objects
    assert not [m for m in bpy.data.materials if m.name.startswith("湿脚印")]


def test_a_sole_of_two_triangles_prints_as_a_whole():
    bpy.ops.mesh.primitive_cube_add(size=0.06, location=(0, 0, 0.03))
    bpy.context.object.name = "脚"
    _run("lookdev.wet_prints", objects="脚", wet=1.0, dry=0.0, **EVEN)
    for frame in (1, 5000):  # nothing moves: it is there from the start and does not dry
        co, film = _film(frame)
        inside = (np.abs(co[:, :2]) < 0.025).all(axis=1)
        assert inside.sum() > 500 and film[inside].min() > 0.5


def _patch(**how):
    at = bpy.data.objects.new("雪在这", None)
    bpy.context.scene.collection.objects.link(at)
    given = {"wide": 300.0, "long": 300.0, "at": "雪在这", "patch": True, "high": 40.0}
    return _run("lookdev.snow_field", objects="脚", **(given | how))


def test_patch_of_snow_ends_under_the_ground():
    _block(((5, 0.0),))
    _patch(crumbs=0.0, stick=0.0)
    snow = next(o for o in bpy.data.objects if snow_field.MARK in o and "from0" in o.data.attributes)
    points, _ = snow_field._shape(snow, bpy.context.evaluated_depsgraph_get())
    x, y = points[:, 0], points[:, 1]
    rim = np.maximum(np.abs(x), np.abs(y)) > 0.149
    assert np.abs(points[:, :2]).max() < 0.16  # nothing goes on to the horizon
    assert points[rim, 2].max() < 0
    near = (np.hypot(x, y) > 0.06) & (np.hypot(x, y) < 0.08)
    assert points[near, 2].mean() > 0.025


def test_patch_wants_to_know_how_large():
    _block(((5, 0.0),))
    assert "wide" in _run("lookdev.snow_field", ok=False, objects="脚", patch=True).message


def test_out_of_the_snow_on_to_dry_ground():
    """The whole way: tread in snow, thaw, soak the stocking, print the ground, but not under the snow."""
    bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=0.4, vertices=48, location=(0, 0, 0.2))
    leg = bpy.context.object
    bpy.ops.object.transform_apply()
    leg.name = "脚"
    _run("lookdev.stocking", objects="脚", top=300.0, fine=4.0)
    for frame, x, z in ((1, 0, 0.1), (5, 0, 0), (18, 0, 0), (22, 0.15, 0.1), (28, 0.3, 0), (45, 0.3, 0)):
        leg.location = (x, 0, z)
        leg.keyframe_insert("location", frame=frame)
    _patch(melt=0.5)
    sock = next(o for o in bpy.data.objects if stocking.MARK in o)
    most = np.empty(len(sock.data.vertices))
    sock.data.attributes["damp_most"].data.foreach_get("value", most)
    height = np.array([v.co.z for v in sock.data.vertices])
    assert most[height < 0.002].mean() > 0.9  # the sole is soaked, not only where lumps hung
    _run("lookdev.wet_prints", objects="脚")
    co, film = _film(60)
    assert film[np.hypot(co[:, 0] - 0.3, co[:, 1]) < 0.03].mean() > 0.2
    assert not (np.hypot(co[:, 0], co[:, 1]) < 0.09).any()


def _light(engine):
    """Mean light of a leg in a stocking under an even sky."""
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=0.3, vertices=96, location=(0, 0, 0.15))
    leg = bpy.context.object
    bpy.ops.object.transform_apply()
    leg.name = "腿"
    skin = bpy.data.materials.new("皮肤")
    skin.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.5, 0.4, 1)
    leg.data.materials.append(skin)
    _run("lookdev.stocking", objects="腿", top=290.0, fine=4.0, sheer=0.6)
    world = scene.world or bpy.data.worlds.new("w")
    scene.world = world
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    scene.collection.objects.link(cam)
    cam.location, cam.rotation_euler = (0, -0.5, 0.15), (np.pi / 2, 0, 0)
    cam.data.type, cam.data.ortho_scale, cam.data.clip_start = "ORTHO", 0.05, 0.01
    scene.camera = cam
    scene.render.engine = engine
    scene.view_settings.view_transform = "Raw"
    scene.render.resolution_x = scene.render.resolution_y = 96
    scene.render.resolution_percentage = 100
    scene.eevee.taa_render_samples = 32
    scene.cycles.samples, scene.cycles.device, scene.cycles.use_denoising = 32, "CPU", False
    path = bpy.app.tempdir + f"veil_{engine}.png"
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path)
    out = np.array(image.pixels[:]).reshape(-1, 4)[:, :3].mean()
    bpy.data.images.remove(image)
    return out


def test_stocking_is_as_dark_in_eevee_as_in_cycles():
    a = _light("CYCLES")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    b = _light("BLENDER_EEVEE")
    assert b == pytest.approx(a, rel=0.2)  # was 1.6 times as bright


def _even_film(much):
    film = np.zeros((120, 120))
    film[20:100, 20:100] = much
    return film * (1 + 0.1 * prints._noise(3, film.shape, 5))


def test_a_thin_film_on_smooth_ground_breaks_up_and_loses_nothing():
    film = _even_film(0.45)
    out = prints.gather(film, 1.0)
    assert out.sum() == pytest.approx(film.sum(), rel=1e-6)
    before, after = film[30:90, 30:90], out[30:90, 30:90]
    assert after.std() > 4 * before.std()
    assert after.min() < 0.1 and after.max() > 0.85  # the material shows water from 0.1 on


def test_a_thick_film_stays_whole():
    assert prints.gather(_even_film(1.0), 1.0)[30:90, 30:90].min() > 0.6


def test_ground_that_drinks_draws_the_water_outwards():
    film = _even_film(0.9)
    out = prints.drink(film, 1.0, np.full(film.shape, 0.8))
    assert out.sum() == pytest.approx(film.sum(), rel=1e-6)
    assert (out > 0.05).sum() > (film > 0.05).sum()
    assert out.min() >= 0 and out.max() <= film.max() + 1e-9


@pytest.mark.parametrize("floor", prints.FLOORS)
def test_water_is_uneven_and_the_same_every_time(floor):
    _block(STEPS[:1])

    def inside(**how):
        _run("lookdev.wet_prints", objects="脚", wet=1.0, dry=0.0, drips=0.0, floor=floor, **how)
        co, film = _film(60)
        return film[np.abs(co[:, :2]).max(axis=1) < 0.02]

    flat, rough, again = inside(uneven=0.0), inside(), inside()
    assert flat.std() < 0.02 < 0.05 < rough.std()
    assert np.array_equal(rough, again)


def test_drops_fall_beside_the_prints():
    _block(STEPS)

    def beside(drips):
        _run("lookdev.wet_prints", objects="脚", wet=1.0, dry=0.0, drips=drips)
        co, film = _film(60)
        away = np.min([np.abs(co[:, 0] - x) for _, x in STEPS], axis=0) > 0.04
        return (film[away] > 0.3).sum()

    assert beside(0.0) == 0
    assert beside(6.0) > 10


def _leg_in_two_patches():
    bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=0.4, vertices=48, location=(0, 0, 0.2))
    leg = bpy.context.object
    bpy.ops.object.transform_apply()
    leg.name = "脚"
    _run("lookdev.stocking", objects="脚", top=300.0, fine=4.0)
    for frame, x, z in ((1, 0, 0.1), (5, 0, 0), (12, 0, 0), (16, 0.2, 0.1), (20, 0.4, 0), (45, 0.4, 0)):
        leg.location = (x, 0, z)
        leg.keyframe_insert("location", frame=frame)
    for name, x in (("甲", 0.0), ("乙", 0.4)):
        at = bpy.data.objects.new(name, None)
        bpy.context.scene.collection.objects.link(at)
        at.location.x = x
    return next(o for o in bpy.data.objects if stocking.MARK in o)


def _damp(sock, frame):
    bpy.context.scene.frame_set(frame)
    mesh = sock.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out = np.empty(len(mesh.vertices))
    mesh.attributes[melt.DAMP].data.foreach_get("value", out)
    return out


def test_each_patch_keeps_the_water_it_left_in_a_stocking():
    sock = _leg_in_two_patches()
    how = {"objects": "脚", "patch": True, "wide": 200.0, "long": 200.0, "crumbs": 0.0, "fine": 8.0}
    how |= {"high": 30.0, "melt": 0.5}
    _run("lookdev.snow_field", at="甲", **how)
    one = _damp(sock, 17)  # between the two, above both
    assert one.max() > 0.5
    _run("lookdev.snow_field", at="乙", **how)
    assert (_damp(sock, 17) >= one - 1e-4).all()
    bpy.context.scene.frame_set(1)  # the lumps lie by the pose it is in when this is run
    _run("lookdev.snow_field", at="甲", **how)  # again: in its own place, not a third
    assert len(melt.held(sock)) == 2 and np.allclose(_damp(sock, 17), one, atol=0.02)
    assert len([m for m in sock.modifiers if m.node_group.name == melt.SEEP]) == 1
    _run("lookdev.snow_field", at="乙", **(how | {"melt": 0.0}))
    assert list(melt.held(sock)) == ["甲"] and np.allclose(_damp(sock, 17), one, atol=0.02)
    _run("lookdev.snow_field", objects="脚", remove=True)
    assert not melt.held(sock) and "damp_most" not in sock.data.attributes


def test_a_later_step_does_not_change_how_a_print_looked_before():
    seen, foot = [], _block(((5, 0.0),))
    for high in (0.1, 0.0):
        for frame, z in ((37, 0.1), (40, high), (50, high), (53, 0.1)):
            foot.location = (0, 0, z)
            foot.keyframe_insert("location", frame=frame)
        _run("lookdev.wet_prints", objects="脚", wet=0.6, dry=0.0, **EVEN)
        seen.append([_film(f)[1].sum() for f in (8, 20, 34, 60)])
    assert np.allclose(seen[0][:3], seen[1][:3], rtol=1e-6)
    assert seen[1][3] >= seen[0][3] * 0.999


def test_ground_keeps_each_time_by_itself():
    ground = prints.Ground([0.0, 0.0], [0.1, 0.1], 0.01, 0.0)
    points = np.array([[0.02, 0.02, 0], [0.08, 0.02, 0], [0.08, 0.08, 0], [0.02, 0.08, 0]], dtype=float)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    for frame in range(5, 15):
        ground.tread(points, tris, np.full(4, 0.5), 0.002, 0.3, frame)
    was = [a[0].copy() for a in (ground.film, ground.first, ground.last)]
    for frame in range(40, 50):
        ground.tread(points, tris, np.full(4, 1.0), 0.002, 0.3, frame)
    assert all(
        np.array_equal(a, b[0]) for a, b in zip(was, (ground.film, ground.first, ground.last), strict=True)
    )
    assert ground.film[1, 5, 5] > 0.9 > ground.film[0, 5, 5] > 0.4 and ground.first[1, 5, 5] == 39


def test_drops_stay_off_what_is_covered():
    drops = prints.Drops(np.random.default_rng(1), 1.0, 0.001, 24)
    drops.rows = [(3, 0.025, 0.025, 4.0)]
    film, first, last = np.zeros((50, 50)), np.full((50, 50), 1e9), np.full((50, 50), -1e9)
    free = np.ones((50, 50), dtype=bool)
    free[:, 26:] = False
    drops.stamp(film, first, last, free, (0.0, 0.0), 0.001)
    assert film[:, :26].max() > 0.5 and film[:, 26:].max() == 0 and first[:, 26:].min() > 1e8


def test_the_low_rim_of_a_patch_is_not_deep():
    field = snow_field.Field([0.0, 0.0], [0.1, 0.1], 0.01, 0.0, 0.04)
    drop = np.zeros(field.top.shape)
    drop[:, 0] = 0.05
    field.lower(drop)
    deep = field.under(np.array([[0.0, 0.05, 0.01], [0.05, 0.05, 0.01], [0.3, 0.05, 0.01]]))
    assert deep[0] < 0 and abs(deep[1] - 0.03) < 1e-9 and np.isnan(deep[2])


@pytest.mark.parametrize("shift", (0.0, 0.02, 0.064))
def test_a_later_step_over_part_of_a_print_leaves_the_first_alone(shift):
    """On itself, over half of it, and right beside it: with all that the water does afterwards."""
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    corners = np.array([[0.03, 0.03, 0], [0.09, 0.03, 0], [0.09, 0.09, 0], [0.03, 0.09, 0]])
    seen = []
    for steps in (((5, 0.0),), ((5, 0.0), (40, shift))):
        ground = prints.Ground([0.0, 0.0], [0.2, 0.12], 0.002, 0.0)
        for begin, x in steps:
            for frame in range(begin, begin + 10):
                has = np.full(4, 0.5 if begin == 5 else 1.0)
                ground.tread(corners + np.array([x, 0, 0]), tris, has, 0.002, 0.3, frame)
        out = prints.settle(ground, 3, "光滑", 1.0, 0.001)
        assert len(out) == len(steps)
        shown = np.zeros_like(out[0][0])
        for film, first, last in out:
            x = np.clip((20 - first) / np.maximum(last - first, 1e-3), 0, 1)
            shown = np.maximum(shown, film * x * x * (3 - 2 * x))
        seen.append(shown)
    assert seen[0].max() > 0.3 and np.array_equal(*seen)


def test_a_rolling_foot_is_one_print_and_a_far_one_shares_its_layer():
    ground = prints.Ground([0.0, 0.0], [0.5, 0.1], 0.002, 0.0)
    ground.film[0, 10:30, 10:80] = 0.7
    ground.first[0, 10:30, 10:80] = 5 + np.arange(70) // 6  # from the heel to the toes
    ground.last[0, 10:30, 10:80] = 12 + np.arange(70) // 6
    ground.film[0, 10:30, 150:200], ground.first[0, 10:30, 150:200] = 0.6, 50
    ground.last[0, 10:30, 150:200] = 60
    one, far = ground.prints(10)
    assert one[0] == far[0] == 0 and (one[2] > 0).sum() == 20 * 70 and (far[2] > 0).sum() == 20 * 50
    assert one[1] == (0, 0) and far[1] == (0, 140)


def test_a_patch_without_a_place_keeps_its_water_too():
    sock = _leg_in_two_patches()
    how = {"objects": "脚", "patch": True, "wide": 200.0, "long": 200.0, "crumbs": 0.0, "fine": 8.0}
    how |= {"high": 30.0, "melt": 0.5}
    _run("lookdev.snow_field", **how)
    one = _damp(sock, 17)
    assert one.max() > 0.5
    _run("lookdev.snow_field", at="乙", **how)
    assert set(melt.held(sock)) == {"", "乙"} and np.allclose(_damp(sock, 17), one, atol=1e-4)


def test_only_snow_needs_room_for_water_and_one_named_twice_is_one():
    sock = _leg_in_two_patches()
    how = {"patch": True, "wide": 200.0, "long": 200.0, "crumbs": 0.0, "fine": 8.0, "high": 30.0, "melt": 0.5}
    _run("lookdev.snow_field", objects="脚", at="甲", **how)
    held = melt.held(sock)
    for k, end in enumerate(e for e in melt.ENDS if e not in held.values()):
        if len(held) < melt.MOST - 1:
            held[f"别处{k}"] = end
    sock[melt.SLOTS] = json.dumps(held)
    _run("lookdev.snow_field", objects="脚,脚", at="乙", **how)  # takes the last one, once
    assert len(melt.held(sock)) == melt.MOST
    third = bpy.data.objects.new("丙", None)
    bpy.context.scene.collection.objects.link(third)
    _run("lookdev.snow_field", ok=False, objects="脚", at="丙", **how)
    _run("lookdev.snow_field", objects="脚", at="丙", stuff="酸奶", **how)


def test_a_patch_without_a_place_and_one_at_a_thing_called_all_keep_apart():
    _leg_in_two_patches()
    bpy.data.objects["乙"].name = "all"
    how = {"objects": "脚", "patch": True, "wide": 200.0, "long": 200.0, "fine": 8.0, "high": 30.0}
    for at in ("", "all"):
        _run("lookdev.snow_field", at=at, stuff="酸奶", **how)
    keys = {
        k.name
        for o in bpy.data.objects
        if o.type == "MESH"
        for k in o.data.attributes
        if k.name.endswith("_much")
    }
    assert keys == {"coat__much", "coat_all_much"}


def test_a_part_of_the_noise_is_the_same_as_in_the_whole():
    whole = prints._noise(3, (90, 120), 13, (-40, 7))
    assert np.array_equal(whole[20:60, 30:100], prints._noise(3, (40, 70), 13, (-20, 37)))
    assert whole.std() > 0.2 and abs(whole.mean()) < 0.25


@pytest.mark.parametrize("floor", prints.FLOORS)
@pytest.mark.parametrize("later", (0.03, 0.3))
def test_drops_and_unevenness_stay_too_when_there_is_a_later_step(floor, later):
    """The whole operation, as it comes: one step, then the same with another over it or far from it."""
    seen, foot = [], _block(((8, 0.0),))
    for high in (0.1, 0.0):  # it goes the same way, first above the ground
        for frame, z in ((37, 0.1), (40, high), (50, high), (53, 0.1)):
            foot.location = (later, 0, z)
            foot.keyframe_insert("location", frame=frame)
        _run("lookdev.wet_prints", objects="脚", wet=0.8, drips=3.0, uneven=1.0, floor=floor, seed=4)
        shown = []
        for frame in (6, 12, 20, 34):
            co, film = _film(frame)
            its = film > 0.01
            shown.append(
                {tuple(p): f for p, f in zip(np.rint(co[its, :2] * 1e5).tolist(), film[its], strict=True)}
            )
        seen.append(shown)
    assert len(seen[0][2]) > 1000
    for a, b in zip(*seen, strict=True):
        assert a.keys() == b.keys() and all(abs(a[k] - b[k]) < 1e-6 for k in a)
