"""Stockings at a bent joint, snow that keeps what trod on it, and words written in it."""

import math

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import joint, melt, real_size, snow_field, stocking, strokes


@pytest.fixture(autouse=True)
def _scene(enabled):
    for kind in ("objects", "meshes", "materials", "node_groups"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    scene = bpy.context.scene
    scene.pop(real_size.METRE, None)
    old = scene.frame_start, scene.frame_end
    scene.frame_start, scene.frame_end = 1, 30
    scene.frame_set(1)
    yield
    scene.frame_start, scene.frame_end = old
    scene.frame_set(1)


def _run(op, **how):
    out = REGISTRY.invoke(op, how, bpy.context, actor="human")
    bpy.context.view_layer.update()
    assert out.ok, out.message
    return out


def _read(obj, name="position", kind="vector"):
    obj.update_tag()
    bpy.context.view_layer.update()
    data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.attributes[name].data
    out = np.empty(len(data) * (3 if kind == "vector" else 1))
    data.foreach_get(kind, out)
    return out.reshape(-1, 3) if kind == "vector" else out


def _leg():
    bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=0.4, vertices=48, location=(0, 0, 0.2))
    leg = bpy.context.object
    leg.name = "Leg"
    mod = leg.modifiers.new("fine", "REMESH")
    mod.mode, mod.voxel_size = "VOXEL", 0.008
    bpy.ops.object.modifier_apply(modifier="fine")
    return leg


def _dressed(**how):
    leg = bpy.data.objects.get("Leg") or _leg()
    _run("lookdev.stocking", objects="Leg", top=300.0, fine=4.0, **how)
    return leg, next(o for o in bpy.data.objects if stocking.MARK in o)


def _bend(leg, degrees):
    """The part below the middle swings back, as a shin does."""
    for v in leg.data.vertices:
        share = min(max((0.18 - v.co.z - leg.location.z) / 0.06 + 0.5, 0), 1)
        a = math.radians(degrees) * share
        y, z = v.co.y, v.co.z + leg.location.z - 0.18
        v.co.y = y * math.cos(a) - z * math.sin(a)
        v.co.z = y * math.sin(a) + z * math.cos(a) + 0.18 - leg.location.z
    leg.data.update()


def test_a_bent_joint_draws_the_cloth_thin_outside_and_folds_it_inside():
    leg, sock = _dressed()
    rest = _read(sock)
    near = np.abs(rest[:, 2] - 0.18) < 0.02
    front, back = near & (rest[:, 1] < -0.03), near & (rest[:, 1] > 0.03)
    assert np.abs(_read(sock, joint.JOINT)[:, 0]).max() < 0.035  # standing straight there is nothing
    wide = _read(sock, "mrelay_wide", "value")
    _bend(leg, 60)
    s = _read(sock, joint.JOINT)[:, 0]
    assert s[front].mean() > 0.08 and s[back].mean() < -0.08
    drawn = _read(sock, "mrelay_wide", "value")
    assert drawn[front].mean() > 1.04 * wide[front].mean()
    assert np.abs(s[rest[:, 2] < 0.05]).max() < 0.035  # far from the joint it knows nothing of it


def test_thin_and_crease_are_dials_of_their_own():
    seen = {}
    for thin, crease in ((1.0, 0.0), (0.0, 1.0)):
        leg = bpy.data.objects.get("Leg")
        if leg:
            bpy.data.objects.remove(leg)
        for old in [o for o in bpy.data.objects if stocking.MARK in o]:
            bpy.data.objects.remove(old)
        leg, sock = _dressed(thin=thin, crease=crease)
        _bend(leg, 60)
        s = _read(sock, joint.JOINT)[:, 0]
        seen[thin] = s.min(), s.max()
    assert seen[1.0][0] == pytest.approx(0, abs=1e-6) and seen[1.0][1] > 0.08
    assert seen[0.0][1] == pytest.approx(0, abs=1e-6) and seen[0.0][0] < -0.08


def test_a_leg_that_is_inside_out_is_said_so():
    leg = _leg()
    leg.data.flip_normals()
    out = REGISTRY.invoke("lookdev.stocking", {"objects": "Leg"}, bpy.context, actor="human")
    assert not out.ok and "朝里" in out.message


def test_letters_become_the_lines_of_a_pen():
    assert len(strokes.write("T")) == 2 and len(strokes.write("十")) == 2
    (ring,) = strokes.write("O")
    assert np.linalg.norm(ring[0] - ring[-1]) < 0.05
    one, two = strokes.write("l l")
    assert one[0][1] > one[-1][1] and two[:, 0].min() > one[:, 0].max() + 0.2  # downwards, left to right


def _stamp(x=0.0):
    bpy.ops.mesh.primitive_cube_add(size=0.06, location=(x, 0, 0.2))
    bpy.context.object.name = "Stamp"
    return bpy.context.object


def _field():
    return next(o for o in bpy.data.objects if o.get(snow_field.MARK) and o.name.startswith("雪地"))


def _top(where, reach=0.012):
    p = _read(_field())
    return p[np.linalg.norm(p[:, :2] - where, axis=1) < reach][:, 2].mean()


def test_what_stands_in_the_snow_leaves_its_print_and_a_rim():
    stamp = _stamp()
    stamp.location.z = 0.05  # its underside is 20 mm up, the snow 60 mm
    _run("lookdev.snow_field", objects="Stamp")
    p = _read(_field())
    assert _top((0, 0)) == pytest.approx(0.02, abs=0.003)
    ring = (np.abs(p[:, :2]).max(axis=1) > 0.05) & (np.abs(p[:, :2]).max(axis=1) < 0.065)
    far = np.abs(p[:, :2]).max(axis=1) > 0.2
    assert p[ring][:, 2].mean() > p[far][:, 2].mean() + 0.0015
    assert any(o.name.startswith("沾的雪") for o in bpy.data.objects)
    assert _run("lookdev.snow_field", objects="Stamp", remove=True).outputs["removed"] >= 2
    assert not [o for o in bpy.data.objects if o.get(snow_field.MARK)]


def test_prints_come_with_the_foot_and_stay_in_any_order_of_frames():
    stamp, scene = _stamp(), bpy.context.scene
    for frame, x, z in (
        (1, 0, 0.2),
        (6, 0, 0.05),
        (9, 0, 0.2),
        (14, 0.2, 0.2),
        (18, 0.2, 0.04),
        (22, 0.2, 0.2),
    ):
        stamp.location = (x, 0, z)
        stamp.keyframe_insert("location", frame=frame)
    scene.frame_set(4)
    _run("lookdev.snow_field", objects="Stamp")
    assert scene.frame_current == 4
    seen = {}
    for frame in (30, 1, 12, 20):
        scene.frame_set(frame)
        seen[frame] = _top((0, 0)), _top((0.2, 0))
    assert min(seen[1]) > 0.055
    assert seen[12][0] < 0.025 and seen[12][1] > 0.055
    assert max(seen[20]) < 0.025 and seen[30] == pytest.approx(seen[20], abs=1e-4)
    bits = next(o for o in bpy.data.objects if o.name.startswith("雪块"))
    born = np.array([k.value for k in bits.data.attributes["born"].data])
    lands = np.array([k.value for k in bits.data.attributes["lands"].data])
    assert born.min() > 1 and (lands > born).all()


def test_a_stick_writes_and_the_snow_keeps_the_word():
    out = _run("lookdev.snow_write", text="十", size=200.0, deep=30.0)
    scene, stick = bpy.context.scene, bpy.data.objects[out.outputs["stick"]]
    assert scene.frame_end >= out.outputs["end"]
    assert stick.animation_data.action
    _run("lookdev.snow_field", objects=stick.name, falling=20)
    scene.frame_set(1)
    before = _read(_field())[:, 2].min()
    scene.frame_set(scene.frame_end)
    p = _read(_field())
    assert before > 0.05 and p[:, 2].min() == pytest.approx(0.03, abs=0.004)
    low = p[p[:, 2] < 0.04]
    assert np.ptp(low[:, 0]) > 0.12 and np.ptp(low[:, 1]) > 0.12  # both strokes of the cross


def test_snow_that_nothing_touches_and_too_fine_a_field_are_refused():
    _stamp()
    out = REGISTRY.invoke("lookdev.snow_field", {"objects": "Stamp"}, bpy.context, actor="human")
    assert not out.ok and "碰到" in out.message
    bpy.data.objects["Stamp"].location.z = 0.05
    how = {"objects": "Stamp", "wide": 5000.0, "long": 5000.0, "fine": 0.5}
    out = REGISTRY.invoke("lookdev.snow_field", how, bpy.context, actor="human")
    assert not out.ok and "fine" in out.message


def test_water_spreads_with_an_edge_and_runs_down_where_there_is_too_much():
    count = 61
    ends = np.stack([np.arange(count - 1), np.arange(1, count)], axis=1)
    size, flat = np.ones(count - 1), np.zeros(count)
    first, last = np.zeros(count), np.full(count, 5.0)
    give = np.where(np.arange(count) == 30, 6.0, 0.0)
    begins, till, most = melt.spread(give, first, last, ends, size, range(1, 60), lambda k: flat, 24)
    assert most[30] == 1 and most[29] == pytest.approx(most[31]) and most[:10].max() == most[-10:].max() == 0
    wet = most > 0.02
    assert (till[wet] > begins[wet]).all() and begins[34] > begins[31]  # farther off it comes later
    slope = np.arange(count, 0, -1.0)  # the last point is the lowest
    _, _, down = melt.spread(give, first, last, ends, size, range(1, 60), lambda k: slope, 24)
    assert down[31:].sum() > 1.5 * down[:30].sum()


def _thawed(**how):
    """A leg that steps into the snow and out of it, in a stocking."""
    leg, sock = _dressed()
    for frame, z in ((1, 0.3), (4, 0.21), (7, 0.21), (10, 0.3)):
        leg.location.z = z
        leg.keyframe_insert("location", frame=frame)
    bpy.context.scene.frame_end = 80
    out = _run("lookdev.snow_field", objects="Leg", **how)
    return sock, next(o for o in bpy.data.objects if o.name.startswith("沾的雪")), out


def test_stuck_snow_thaws_and_wets_the_stocking_and_all_of_it_comes_off_again():
    sock, lumps, out = _thawed(melt=1.0)
    assert "弄湿 1 只丝袜" in out.message
    scene, seen = bpy.context.scene, {}
    mat = sock.data.materials[0]
    for frame in (80, 1, 12, 30):
        scene.frame_set(frame)
        shown = lumps.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        seen[frame] = len(shown.vertices), _read(sock, melt.DAMP, "value")
    assert seen[12][0] > 0 and seen[80][0] < 0.05 * seen[12][0]
    assert seen[1][1].max() == 0 and seen[80][1].sum() > 1.5 * seen[12][1].sum() > 0
    assert (seen[80][1] >= seen[30][1] - 1e-6).all() and seen[80][1].max() <= 1 + 1e-6
    high = np.array([v.co.z for v in sock.data.vertices])
    assert seen[80][1][high > 0.2].max() == 0  # the snow was 60 mm deep
    assert mat.get(melt.MARK) and mat.node_tree.nodes.get("湿布")
    _run("lookdev.snow_field", objects="Leg", remove=True)
    assert not mat.get(melt.MARK) and not mat.node_tree.nodes.get("湿布")
    end = next(n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    assert end.inputs[0].links and "damp_most" not in sock.data.attributes
    assert not [m for m in sock.modifiers if m.node_group and m.node_group.name == melt.SEEP]


def test_snow_that_is_not_told_to_melt_stays_and_leaves_the_stocking_dry():
    sock, lumps, out = _thawed()
    assert "弄湿" not in out.message and not sock.data.materials[0].get(melt.MARK)
    seen = []
    for frame in (20, 80):
        bpy.context.scene.frame_set(frame)
        seen.append(len(lumps.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices))
    assert seen[0] == seen[1] > 0
