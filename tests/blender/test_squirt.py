"""Stuff squirted and dripped onto a ball: stays outside, never on a beat, on the timeline, off again."""

from itertools import pairwise

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import drops, real_size, squirt, suds

FRAMES = 60


@pytest.fixture(autouse=True)
def _scene(enabled):
    """A ball of 9 cm, 3 cm over the table."""
    for kind in ("objects", "meshes", "materials", "node_groups"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    scene = bpy.context.scene
    scene.pop(real_size.METRE, None)
    scene.render.fps, scene.render.fps_base, scene.frame_start = 24, 1.0, 1
    _ball(1.0)
    yield


def _ball(metre):
    bpy.ops.mesh.primitive_ico_sphere_add(
        subdivisions=5, radius=0.045 * metre, location=(0, 0, 0.075 * metre)
    )
    bpy.context.object.name = "Ball"
    bpy.context.view_layer.update()


def _run(**how):
    given = {"objects": "Ball", "frames": FRAMES, "seed": 3} | how
    out = REGISTRY.invoke("lookdev.squirt", given, bpy.context, actor="human")
    bpy.context.view_layer.update()
    return out


def _made():
    return [o for o in bpy.data.objects if o.get(squirt.MARK)]


def _kept(made, name, wide=1):
    field = "vector" if wide == 3 else "value"
    out = np.empty(len(made.data.vertices) * wide, np.float32)
    made.data.attributes[name].data.foreach_get(field, out)
    return out.reshape(-1, 3) if wide == 3 else out


def _shown(made, frame):
    bpy.context.scene.frame_set(frame)
    mesh = made.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


@pytest.mark.parametrize("power", [1.5, 9.0])
def test_nothing_goes_through_the_ball_however_hard_it_is_squirted(power):
    assert _run(power=power).ok
    (made,) = _made()
    far = np.linalg.norm(_kept(made, "position", 3) - (0, 0, 0.075), axis=1)
    lies = _kept(made, "hold") > 0
    assert lies.any()
    # A trace is sunk in so that only a low cap of it shows: by less than half its radius, never all of it.
    size = _kept(made, "size")
    assert (far > 0.0449 - 0.5 * size).all() and (far + size)[lies].min() > 0.045
    # In the air nothing is ever inside, nor behind it on the way the stream had.
    assert far[~lies].min() > 0.0445


def test_a_renamed_thing_keeps_its_drops():
    assert _run(frames=6).ok
    bpy.data.objects["Ball"].name = "Globe"
    _ball(1.0)
    assert _run(remove=True).outputs["removed"] == 0
    assert _run(objects="Globe", frames=6).ok and len(_made()) == 1
    assert _run(objects="Globe", remove=True).outputs["removed"] == 1


def test_a_wrong_colour_leaves_the_older_one_and_nothing_new():
    assert _run(frames=6).ok
    before = set(bpy.data.objects), set(bpy.data.meshes)
    assert not _run(frames=6, color="#GGGGGG").ok
    assert (set(bpy.data.objects), set(bpy.data.meshes)) == before


@pytest.mark.parametrize("fps", [24, 25, 60, 100])
def test_a_second_is_a_second_at_any_frame_rate(fps, monkeypatch):
    flows = []
    monkeypatch.setattr(
        drops, "Flow", lambda *a, real=drops.Flow, **k: flows.append(real(*a, **k)) or flows[-1]
    )
    bpy.context.scene.render.fps = fps
    assert _run(way="滴", frames=fps, count=3).ok
    assert flows[0].now == pytest.approx(1.0, abs=drops.DT)


def test_a_drop_on_the_flat_spreads():
    given = {"jet": False, "seconds": 2.0, "speed": 0.05, "mu": 7.0, "size": 1, "power": 1.5, "count": 1}
    points = np.array([(-1, -1, 0), (1, -1, 0), (0, 2, 0.0)])
    flat = drops.Surface(points, np.tile((0, 0, 1.0), (3, 1)), np.array([(0, 1, 2)]))
    flow = drops.Flow(flat, (0, 0, 0.1), (0, 0, 0), -1.0, seed=1, spread=0.0, **given)
    while not any(d.mode == "slide" for d in flow.drops) and flow.now < 3:
        flow.step()
    spots = np.array([row[:3] for row in flow.draw()])
    assert np.ptp(spots[:, 0]) > 0.002 and np.ptp(spots[:, 1]) > 0.002


def test_no_two_squeezes_are_alike_and_a_seed_brings_the_same_again():
    assert _run().ok
    first = _kept(_made()[0], "position", 3)
    assert _run().ok
    assert np.array_equal(first, _kept(_made()[0], "position", 3))
    assert _run(seed=4).ok
    other = _kept(_made()[0], "position", 3)
    assert other.shape != first.shape or not np.allclose(other, first)
    given = {"jet": True, "seconds": 8.0, "speed": 0.05, "mu": 7.0, "size": 1, "power": 1.5, "count": 9}
    flow = drops.Flow(None, (0, 0, 0), (0, 0.1, 0), 0.0, seed=1, spread=0.01, **given)
    starts, long, hard, _ = zip(*flow.squeezes, strict=True)
    gaps = np.diff(starts)
    assert len(gaps) > 5
    for of in (gaps, long, hard):
        assert np.std(of) > 0.1 * np.mean(of)


def test_drops_come_spread_over_the_time_not_all_at_once():
    given = {"jet": False, "seconds": 6.0, "speed": 0.05, "mu": 7.0, "size": 1, "power": 1.5, "count": 26}
    flow = drops.Flow(None, (0, 0, 0.2), (0, 0, 0), 0.0, seed=1, spread=0.01, **given)
    starts = np.sort([d.start for d in flow.drops])
    assert 3.0 < starts[-1] < 4.5 and np.count_nonzero(starts < 0.6) < 10
    assert np.std(np.diff(starts)) > 0.4 * np.mean(np.diff(starts))


def _far_wall():
    points = np.array([(-1, 9, -1), (1, 9, -1), (0, 9, 1.0)])
    return drops.Surface(points, np.tile((0, -1.0, 0), (3, 1)), np.array([(0, 1, 2)]))


def test_the_stream_leaves_in_order_so_it_does_not_bunch_up():
    given = {"jet": True, "seconds": 3.0, "speed": 0.05, "mu": 7.0, "size": 1, "power": 1.5, "count": 0}
    flow = drops.Flow(_far_wall(), (0, 0, 0.5), (0, 0.4, 0.5), 0.0, seed=1, spread=0.01, **given)
    behind = []
    for _ in range(120):
        flow.step()
        air = sorted((d for d in flow.drops if d.mode == "fall" and d.chain), key=lambda d: d.chain)
        for a, b in pairwise(air):
            if b.chain == a.chain + 1 and a.age < 1.5 * drops.DT:
                behind.append(float((a.p - b.p) @ a.v) / float(a.v @ a.v) / drops.DT)
    # Each is about a quarter of a step behind the one before.
    assert len(behind) > 50 and min(behind) > 0.05 and max(behind) < 0.5


def test_bubbles_live_are_pushed_aside_and_burst():
    spot = bpy.data.objects.new("Spot", None)
    spot.location = (0, 0, 0.12)
    bpy.context.scene.collection.objects.link(spot)
    bpy.context.view_layer.update()
    assert not _run(way="只要泡泡").ok
    assert _run(way="只要泡泡", suds="Spot", frames=72).ok
    (made,) = _made()
    frame, spots = _kept(made, "frame"), _kept(made, "position", 3)
    size, hold = _kept(made, "size"), _kept(made, "hold")
    first, last = np.count_nonzero(frame == 0), np.count_nonzero(frame == 71)
    assert 60 < last < first
    assert (hold == 0).any()  # some have drifted off
    far = np.linalg.norm(spots - (0, 0, 0.075), axis=1)
    assert (far > 0.0445 + 0.3 * size).all()
    # They lean on each other, not into each other.
    here, r = spots[frame == 0], size[frame == 0]
    apart = np.linalg.norm(here[:, None] - here[None], axis=2) / (r[:, None] + r[None])
    apart = apart[np.triu_indices(first, 1)]
    assert np.quantile(apart[apart < 1.05], 0.05) > 0.45
    alone = np.count_nonzero(frame == 60)
    assert _run(way="滴", suds="Spot", frames=72, count=40, spread=4.0).ok
    (made,) = _made()
    thread = np.empty(len(made.data.vertices), np.int32)
    made.data.attributes["thread"].data.foreach_get("value", thread)
    assert np.count_nonzero((_kept(made, "frame") == 60) & (thread < 0)) < alone


def test_bubbles_that_lean_on_each_other_share_a_flat_wall():
    two = suds.Suds.__new__(suds.Suds)
    two.x, two.r = np.array([(0, 0, 0), (0.008, 0, 0), (0.05, 0, 0.0)]), np.array([0.005, 0.005, 0.004])
    walls = two.walls()
    assert np.allclose(walls[0, 0], (0.00394, 0, 0)) and np.allclose(walls[1, 0], (-0.00394, 0, 0))
    assert not walls[2].any() and not walls[:, 1:].any()  # one by itself stays round
    spot = bpy.data.objects.new("Spot", None)
    spot.location = (0, 0, 0.12)
    bpy.context.scene.collection.objects.link(spot)
    assert _run(way="只要泡泡", suds="Spot", frames=2, bubble_size=2.0, seed=1).ok
    (made,) = _made()
    shown = _shown(made, 1)
    mesh = made.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    whose = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.attributes["centre"].data.foreach_get("vector", whose)
    whose = whose.reshape(-1, 3)
    frame, thread, spots = (
        _kept(made, "frame"),
        np.empty(len(made.data.vertices), np.int32),
        _kept(made, "position", 3),
    )
    made.data.attributes["thread"].data.foreach_get("value", thread)
    size, mine = _kept(made, "size"), (frame == 0) & (thread == -1)
    inside, round_ = np.zeros(len(shown), bool), np.zeros(len(shown), bool)
    # Where the same skin would be if they were whole balls.
    r = size[mine][np.linalg.norm(whose[:, None] - spots[mine][None], axis=2).argmin(1)]
    way = shown - whose
    ball = whose + way / np.linalg.norm(way, axis=1, keepdims=True) * r[:, None]
    for at, r in zip(spots[mine], size[mine], strict=True):
        other = np.linalg.norm(whose - at, axis=1) > 1e-5
        inside |= other & (np.linalg.norm(shown - at, axis=1) < 0.7 * r)
        round_ |= other & (np.linalg.norm(ball - at, axis=1) < 0.7 * r)
    assert np.isfinite(shown).all() and inside.sum() < 0.35 * round_.sum()


def test_the_flat_walls_turn_with_the_thing_they_stand_on():
    spot = bpy.data.objects.new("Spot", None)
    spot.location = (0, 0, 0.12)
    bpy.context.scene.collection.objects.link(spot)
    assert _run(way="只要泡泡", suds="Spot", frames=2, bubble_size=2.0, leave=0.0, seed=1).ok
    (made,) = _made()
    # Only the bubbles: froth is melted together anew when it lies otherwise.
    thread = np.empty(len(made.data.vertices), np.int32)
    made.data.attributes["thread"].data.foreach_get("value", thread)
    made.data.attributes["thread"].data.foreach_set("value", np.where(thread == -1, -1, -2).astype(np.int32))
    frame = np.where(thread == -1, _kept(made, "frame"), 9.0).astype(np.float32)
    made.data.attributes["frame"].data.foreach_set("value", frame)
    before = _shown(made, 1)
    ball = bpy.data.objects["Ball"]
    ball.rotation_euler = (0.4, 0.0, 1.3)
    after = _shown(made, 1)
    turn, middle = np.array(ball.rotation_euler.to_matrix()), np.array(ball.location)
    assert len(before) == len(after) and np.abs(after - before).max() > 0.02
    # The balls they are made of do not turn, so only the shape can be compared, not point by point.
    want = (before - middle) @ turn.T + middle
    apart = [np.linalg.norm(after - p, axis=1).min() for p in want[::97]]
    assert max(apart) < 0.0009


def test_one_bubble_alone_can_leave_and_those_in_the_air_do_not_count():
    some = suds.Suds.__new__(suds.Suds)
    some.x = np.array([(0, 0, 0.005), (0, 0, 0.4), (0, 0, 0.5)])
    some.r, some.free = np.full(3, 0.005), np.array([False, True, True])
    some.place, some.out = np.zeros((3, 3)), np.tile((0.0, 0.0, 1.0), (3, 1))
    some.v, some.left, some.big = np.zeros((3, 3)), np.full(3, 99.0), 1.0
    some.leave, some.burst, some.dice = 1e9, 0, np.random.default_rng(1)
    some._move = lambda dt, goo: None
    some._keep = lambda keep: None
    some.step(1e-6)
    assert some.free.all()


def test_dripping_falls_from_the_nozzle_and_ends_on_the_table():
    tap = bpy.data.objects.new("Tap", None)
    tap.location = (0.02, 0, 0.2)
    bpy.context.scene.collection.objects.link(tap)
    bpy.context.view_layer.update()
    assert _run(way="滴", nozzle="Tap", spread=3.0, frames=96, count=30).ok
    (made,) = _made()
    spots, frame = _kept(made, "position", 3), _kept(made, "frame")
    assert abs(spots[frame < 6][:, 0].mean() - 0.02) < 0.008
    assert spots[frame == 95][:, 2].min() < 0.002
    assert spots[:, 2].min() > -0.001


def test_it_is_on_the_timeline_and_goes_with_the_ball():
    assert _run(start=10).ok
    (made,) = _made()
    assert len(_shown(made, 5)) == 0
    late = _shown(made, 10 + FRAMES - 1)
    assert len(late) > 500 and np.allclose(late, _shown(made, 300))
    assert not made.data.materials[0].name.startswith("Material")
    high = late[late[:, 2] > 0.06]
    ball = bpy.data.objects["Ball"]
    ball.location.z += 0.5
    moved = _shown(made, 10 + FRAMES - 1)
    assert len(moved[moved[:, 2] > 0.56]) == pytest.approx(len(high), rel=0.05)
    deep = np.linalg.norm(high - (0, 0, 0.075), axis=1).min()
    assert np.linalg.norm(moved[moved[:, 2] > 0.56] - (0, 0, 0.575), axis=1).min() == pytest.approx(
        deep, abs=1e-3
    )


def test_threads_are_drawn_as_round_lines():
    assert _run(frames=96).ok
    (made,) = _made()
    frame, thread = _kept(made, "frame"), np.empty(len(made.data.vertices), np.int32)
    made.data.attributes["thread"].data.foreach_get("value", thread)
    some = int(frame[thread > 0][0])
    one = (frame == some) & (thread == thread[(frame == some) & (thread > 0)][0])
    line = _kept(made, "position", 3)[one]
    shown = _shown(made, some + 1)
    middle = line[len(line) // 2]
    near = np.linalg.norm(shown - middle, axis=1).min()
    assert near < 0.004


def test_a_scene_in_other_units_gives_the_same_only_larger():
    assert _run().ok
    small = _kept(_made()[0], "position", 3)
    bpy.data.objects.remove(bpy.data.objects["Ball"])
    bpy.context.scene[real_size.METRE] = 10.0
    _ball(10.0)
    assert _run().ok
    large = _kept(_made()[-1], "position", 3)
    # The ball is not the same to the last bit, so the two part a little with time.
    many = np.count_nonzero(_kept(_made()[-1], "frame") < 8)
    assert np.allclose(large[:many] / 10, small[:many], atol=2e-3)


def test_a_refusal_keeps_the_older_one_and_remove_takes_all():
    assert _run().ok
    (made,) = _made()
    assert not _run(nozzle="Nobody").ok
    at = bpy.data.objects.new("At", None)
    at.location = (0, 0, 0.075)
    bpy.context.scene.collection.objects.link(at)
    assert not _run(nozzle="At").ok
    assert _made() == [made]
    assert _run(preset="蜂蜜").ok
    assert len(_made()) == 1 and "蜂蜜" in _made()[0].name
    assert _run(remove=True).ok
    assert not _made() and not bpy.data.materials
