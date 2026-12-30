"""A sock comes off as cloth, a ball rolls inside one, and spilt yogurt is stepped in and carried on."""

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import peel, prints, real_size, snow_field, stocking


@pytest.fixture(autouse=True)
def _scene(enabled):
    for kind in ("objects", "meshes", "materials", "node_groups"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    scene = bpy.context.scene
    scene.pop(real_size.METRE, None)
    old = scene.frame_start, scene.frame_end, scene.render.fps
    scene.frame_start, scene.frame_end, scene.render.fps = 1, 60, 24
    scene.frame_set(1)
    yield
    scene.frame_start, scene.frame_end, scene.render.fps = old
    scene.frame_set(1)


def _run(op, ok=True, **how):
    out = REGISTRY.invoke(op, how, bpy.context, actor="human")
    bpy.context.view_layer.update()
    assert out.ok == ok, out.message
    return out


def _leg(high=0.3, wide=0.035):
    """A round leg with a round end, standing on it."""
    ring, rows = 40, []
    levels = [(wide * np.sin(a), wide * (1 - np.cos(a))) for a in np.linspace(0.12, np.pi / 2, 9)]
    levels += [(wide, z) for z in np.linspace(wide, high, 40)[1:]]
    for r, z in levels:
        rows += [(r * np.cos(a), r * np.sin(a), z) for a in np.linspace(0, 2 * np.pi, ring, endpoint=False)]
    faces = [
        (j * ring + i, j * ring + (i + 1) % ring, (j + 1) * ring + (i + 1) % ring, (j + 1) * ring + i)
        for j in range(len(levels) - 1)
        for i in range(ring)
    ]
    faces += [tuple(range(ring))[::-1], tuple(range((len(levels) - 1) * ring, len(levels) * ring))]
    mesh = bpy.data.meshes.new("腿")
    mesh.from_pydata([tuple(float(x) for x in p) for p in rows], [], faces)
    obj = bpy.data.objects.new("腿", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _sock(top=200.0):
    _leg()
    _run("lookdev.stocking", objects="腿", top=top, fine=5.0)
    return next(o for o in bpy.data.objects if stocking.MARK in o)


def _shape(obj, frame):
    bpy.context.scene.frame_set(frame)
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def test_the_net_is_even_and_its_top_is_straight():
    sock = _sock()
    points = np.array([v.co for v in sock.data.vertices])
    ends = np.array([e.vertices[:] for e in sock.data.edges])
    long = np.linalg.norm(points[ends[:, 0]] - points[ends[:, 1]], axis=1)
    assert np.percentile(long, 99) < 1.8 * np.median(long)
    count = np.zeros(len(ends), int)
    for face in sock.data.polygons:
        for loop in face.loop_indices:
            count[sock.data.loops[loop].edge_index] += 1
    rim = points[np.unique(ends[count == 1])]
    assert np.ptp(rim[:, 2]) < 0.001


def test_it_comes_off_and_does_not_go_through_itself():
    sock = _sock()
    worn = _shape(sock, 1)
    out = _run("lookdev.stocking_off", objects="腿", seconds=2.5, fall=0.8, ground=-300.0)
    assert out.outputs["pierced"] < 0.01
    last = out.outputs["last"]
    assert np.allclose(_shape(sock, 1), worn, atol=1e-4)
    half = _shape(sock, 20)
    # The toe still sits where it was while the cuff is on its way down.
    toe = worn[:, 2] < 0.01
    assert np.linalg.norm(half[toe] - worn[toe], axis=1).max() < 0.004
    assert half[:, 2].max() < worn[:, 2].max() - 0.02
    end = _shape(sock, last)
    assert end[:, 2].max() < -0.2 and end[:, 2].min() > -0.301
    _run("lookdev.stocking_off", objects="腿", remove=True)
    assert np.allclose(_shape(sock, last), worn, atol=1e-4)
    assert not [o for o in bpy.data.objects if peel.MARK in o]


def test_a_ball_rolls_inside_and_the_cuff_stays():
    sock = _sock()
    worn = _shape(sock, 1)
    out = _run("lookdev.stocking_ball", objects="腿", size=24.0, seconds=2.0, low=0.4)
    assert out.outputs["pierced"] < 0.002
    ball = bpy.data.objects[out.outputs["balls"][0]]
    for frame in (20, 25, 35):
        now = _shape(sock, frame)
        middle = np.array(ball.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation)
        away = np.linalg.norm(now - middle, axis=1)
        assert 0.0115 < away.min() < 0.0145, "the cloth lies on the ball"
        assert np.linalg.norm(now - worn, axis=1).max() > 0.015
        rim = worn[:, 2] > worn[:, 2].max() - 0.001
        assert np.linalg.norm(now[rim] - worn[rim], axis=1).max() < 0.003
    _run("lookdev.stocking_ball", objects="腿", remove=True)
    assert out.outputs["balls"][0] not in bpy.data.objects


def _steps():
    """A block that comes down in the spill, at x = 0, then on clean ground."""
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=0.06)
    foot = bpy.context.object
    foot.name = "脚"
    foot.modifiers.new("厚", "SOLIDIFY").thickness = -0.04
    bpy.ops.object.modifier_apply(modifier="厚")
    for frame, x, z in (
        (1, 0, 0.05),
        (8, 0, 0.001),
        (14, 0, 0.001),
        (22, 0.1, 0.06),
        (30, 0.2, 0.0),
        (38, 0.2, 0.0),
        (46, 0.2, 0.08),
    ):
        foot.location = x, 0, z
        foot.keyframe_insert("location", frame=frame)
    return foot


def test_yogurt_is_stepped_in_and_carried_on():
    _steps()
    for name, x in (("这里", 0.0), ("那里", 0.0)):
        spot = bpy.data.objects.new(name, None)
        spot.location.x = x
        bpy.context.scene.collection.objects.link(spot)
    bpy.context.view_layer.update()
    how = {
        "objects": "脚",
        "stuff": "酸奶",
        "patch": True,
        "wide": 140.0,
        "long": 140.0,
        "high": 8.0,
        "fine": 3.0,
    }
    made = _run("lookdev.snow_field", at="这里", stick=0.0, **how).outputs["objects"]
    assert len(made) == 1, "yogurt throws no snow about"
    pool = bpy.data.objects[made[0]]
    under = np.abs(_shape(pool, 1)[:, :2]).max(axis=1) < 0.02
    assert _shape(pool, 40)[under, 2].mean() < _shape(pool, 1)[under, 2].mean() - 0.003
    _run("lookdev.wet_prints", objects="脚", stuff="酸奶", wet=1.0, dry=0.0, drips=0.0)
    _run("lookdev.wet_prints", objects="脚", wet=1.0, drips=0.0)
    found = {o["mrelay_stuff"]: o for o in bpy.data.objects if prints.MARK in o}
    assert set(found) == {"水", "酸奶"}, "one does not wipe away the other"
    there = _shape(found["酸奶"], 45)
    assert len(there) and there[:, 0].min() > 0.12, "only where it went after it had been in it"
    assert there[:, 2].max() > 0.001, "it has a height"
    assert np.ptp(_shape(found["水"], 45)[:, 2]) < 1e-5
    # A second pool leaves the first one alone.
    _run("lookdev.snow_field", at="那里", stick=0.0, **how)
    assert len([o for o in bpy.data.objects if snow_field.MARK in o]) == 2


def test_the_coat_is_on_the_sock_and_goes_with_it():
    sock = _sock()
    leg, spot = bpy.data.objects["腿"], bpy.data.objects.new("这里", None)
    bpy.context.scene.collection.objects.link(spot)
    for frame, z in ((1, 0.05), (6, 0.0), (10, 0.0), (14, 0.05)):
        leg.location.z = z
        leg.keyframe_insert("location", frame=frame)
    off = _run("lookdev.stocking_off", objects="腿", start=16, seconds=1.5, fall=0.2, ground=-300.0)
    how = {"stuff": "酸奶", "patch": True, "wide": 140.0, "long": 140.0, "high": 12.0, "fine": 3.0}
    made = _run("lookdev.snow_field", objects="腿", at="这里", **how).outputs["objects"]
    coats = [bpy.data.objects[n] for n in made if n.startswith("沾上的")]
    assert len(coats) == 1, "all of it is on the sock"
    assert not len(_shape(coats[0], 2)), "clean before it steps in"
    wet = _shape(coats[0], 14)
    assert len(wet) and np.ptp(wet[:, 2]) < 0.02, "only as high as the pool was deep"
    last = off.outputs["last"]
    gone = _shape(coats[0], last)
    cloth = _shape(sock, last)
    assert np.abs(gone.mean(axis=0) - cloth[_shape(sock, 14)[:, 2] < 0.06].mean(axis=0)).max() < 0.03
    assert gone[:, 2].max() < 0.04, "it did not stay on the leg"


def test_the_bare_foot_gets_its_own_coat_when_it_steps_in_again():
    _sock()
    leg, spot = bpy.data.objects["腿"], bpy.data.objects.new("这里", None)
    bpy.context.scene.collection.objects.link(spot)
    for frame, z in ((1, 0.05), (6, 0.006), (10, 0.05), (60, 0.05), (66, 0.0), (72, 0.05)):
        leg.location.z = z
        leg.keyframe_insert("location", frame=frame)
    bpy.context.scene.frame_end = 80
    _run("lookdev.stocking_off", objects="腿", start=16, seconds=1.5, fall=0.2, ground=-300.0)
    how = {"stuff": "酸奶", "patch": True, "wide": 140.0, "long": 140.0, "high": 12.0, "fine": 3.0}
    made = _run("lookdev.snow_field", objects="腿", at="这里", **how).outputs["objects"]
    coats = [bpy.data.objects[n] for n in made if n.startswith("沾上的")]
    assert len(coats) == 2, "one on the sock, one on the skin"
    early = [len(_shape(o, 14)) > 0 for o in coats]
    late = [len(_shape(o, 72)) > 0 for o in coats]
    assert sorted(early) == [False, True] and all(late), "the skin is clean until it steps in itself"


def test_a_pool_tells_its_material_how_thick_it_lies():
    _sock()
    spot = bpy.data.objects.new("这里", None)
    bpy.context.scene.collection.objects.link(spot)
    how = {"stuff": "酸奶", "patch": True, "wide": 140.0, "long": 140.0, "high": 12.0, "fine": 3.0}
    made = _run("lookdev.snow_field", objects="腿", at="这里", stick=0.0, **how).outputs["objects"]
    pool = bpy.data.objects[next(n for n in made if n.startswith("雪地"))]
    high = _shape(pool, 1)[:, 2]
    mesh = pool.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    deep = np.empty(len(mesh.vertices), np.float32)
    mesh.attributes["mrelay_deep"].data.foreach_get("value", deep)
    assert np.allclose(deep, np.maximum(high, 1e-7), atol=1e-6)
    assert deep.min() < 0.001 and deep.max() > 0.008


def test_a_ball_held_off_the_leg_leaves_a_film_between():
    sock = _sock()
    out = _run("lookdev.stocking_ball", objects="腿", size=24.0, off=10.0, side=90.0, seconds=2.0, low=0.4)
    assert out.outputs["pierced"] < 0.002
    ball = bpy.data.objects[out.outputs["balls"][0]]
    now = _shape(sock, 20)
    middle = np.array(ball.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation)
    assert np.hypot(*middle[:2]) > 0.035 + 0.012 + 0.009, "the ball is off the skin"
    away = np.linalg.norm(now - middle, axis=1)
    assert 0.0115 < away.min() < 0.0145
    # Above and below it the cloth hangs free, away from the leg and from the ball.
    free = (np.hypot(now[:, 0], now[:, 1]) > 0.041) & (away > 0.016)
    assert free.sum() > 10


def test_what_fails_leaves_everything_as_it_was():
    _steps()
    how = {"objects": "脚", "stuff": "酸奶", "patch": True, "high": 8.0, "fine": 3.0}
    made = _run("lookdev.snow_field", wide=140.0, long=140.0, **how).outputs["objects"]
    _run("lookdev.snow_field", ok=False, **how)  # no size given
    assert all(name in bpy.data.objects for name in made)
    _run("lookdev.wet_prints", objects="脚", wet=1.0, drips=0.0)
    prints_ = [o.name for o in bpy.data.objects if prints.MARK in o]
    _run("lookdev.wet_prints", ok=False, objects="脚", wet=0.0)
    _run("lookdev.wet_prints", ok=False, objects="脚", wet=1.0, fine=0.05)
    assert prints_ and all(name in bpy.data.objects for name in prints_)


def test_how_much_sticks_is_a_dial_and_changing_nets_are_told():
    size = {}
    how = {
        "objects": "脚",
        "stuff": "酸奶",
        "patch": True,
        "wide": 140.0,
        "long": 140.0,
        "high": 8.0,
        "fine": 3.0,
    }
    foot = _steps()
    for stick in (0.3, 1.5):
        made = _run("lookdev.snow_field", stick=stick, **how).outputs["objects"]
        coat = next(n for n in made if n.startswith("沾上的"))
        size[stick] = len(_shape(bpy.data.objects[coat], 40))
    assert size[1.5] > size[0.3]
    foot.modifiers.new("细", "SUBSURF")
    there = {o.name for o in bpy.data.objects}
    out = _run("lookdev.snow_field", ok=False, stick=1.0, **how)
    assert "修改器" in out.message and {o.name for o in bpy.data.objects} == there  # the old coat too
    _run("lookdev.snow_field", stick=0.0, **how)


def test_two_patches_both_keep_their_prints_off():
    ground = prints.Ground([0.0, 0.0], [0.1, 0.1], 0.01, 0.0)
    from mathutils.bvhtree import BVHTree

    for x in (0.0, 0.06):
        corners = [(x, 0, 0.01), (x + 0.03, 0, 0.01), (x + 0.03, 0.1, 0.01), (x, 0.1, 0.01)]
        ground.cover(BVHTree.FromPolygons(corners, [(0, 1, 2, 3)]))
    assert not ground.free[5, 1] and not ground.free[5, 8] and ground.free[5, 4]


def test_a_ball_whose_cloth_fails_is_taken_away_again(monkeypatch):
    _sock()
    before = set(bpy.data.objects.keys()), len(bpy.data.meshes)

    def broken(*_, **__):
        raise RuntimeError("坏了")

    monkeypatch.setattr(peel, "_play", broken)
    _run("lookdev.stocking_ball", ok=False, objects="腿", size=24.0, seconds=1.0)
    assert (set(bpy.data.objects.keys()), len(bpy.data.meshes)) == before


def test_the_water_goes_away_with_the_stocking():
    sock = _sock()
    count = len(sock.data.vertices)
    for name, value in (("damp_from", 1.0), ("damp_till", 2.0), ("damp_most", 1.0)):
        sock.data.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", [value] * count)
    sole = prints.Sole(bpy.data.objects["腿"], sock, 0.001, 0.0)
    sole.shape(bpy.context.evaluated_depsgraph_get())
    assert sole.water(30).min() > 0.9
    sole.off = 25
    assert sole.water(24).min() > 0.9 and sole.water(30).max() == 0


def test_a_bridge_without_cloth_is_told(monkeypatch):
    _sock()
    monkeypatch.setattr(peel.rust_host, "load", lambda: object())
    out = _run("lookdev.stocking_ball", ok=False, objects="腿", size=24.0, seconds=1.0)
    assert "没有布料" in out.message


def test_a_pool_is_as_high_as_it_was_poured_whenever_one_asks():
    _steps()
    how = {"objects": "脚", "stuff": "酸奶", "patch": True, "wide": 140.0, "long": 140.0}
    made = _run("lookdev.snow_field", high=8.0, fine=3.0, **how).outputs["objects"]
    pool = next(bpy.data.objects[n] for n in made if snow_field.TOP in bpy.data.objects[n])
    boxes = []
    for frame in (1, 60):
        bpy.context.scene.frame_set(frame)
        boxes.append(prints._box(pool))
    tops = [_shape(pool, frame)[:, 2].max() for frame in (1, 60)]
    assert max(tops) > pool[snow_field.TOP]  # what was pushed up stands higher than it was poured
    assert boxes[0][1][2] == boxes[1][1][2] == pool[snow_field.TOP] and np.isinf(boxes[0][0][2])
    assert np.allclose([b[0][:2] for b in boxes], boxes[0][0][:2])
