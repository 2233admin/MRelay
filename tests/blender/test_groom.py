import json
import sys
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unit"))


def call(name, **values):
    from mrelay.core.ops import REGISTRY

    return REGISTRY.invoke(name, values, bpy.context, actor="test")


def tube(name, x, size=1.0, bend=0.0):
    rings, points, faces = 10, [], []
    for r in range(rings):
        t = r / (rings - 1)
        wide = 0.002 if r == rings - 1 else 0.14 * (1 - 0.5 * t)
        for a in range(6):
            b = 2 * np.pi * a / 6
            points.append([x + bend * t + wide * np.cos(b), -1.02 + 0.3 * wide * np.sin(b), 6.2 - 2.2 * t])
    for r in range(rings - 1):
        for a in range(6):
            faces.append((r * 6 + a, r * 6 + (a + 1) % 6, r * 6 + 6 + (a + 1) % 6, r * 6 + 6 + a))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(size * np.array(p)) for p in points], [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def points(obj):
    out = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", out)
    return out.reshape(-1, 3).astype(float)


@pytest.fixture(autouse=True)
def empty(enabled):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    state = bpy.context.scene.mrelay_groom
    for rows in (state.steps, state.locks, state.groups, state.problems):
        rows.clear()
    state.head = state.body = None


@pytest.fixture
def hair(enabled):
    """Two locks that cross half way down, in front of a head."""

    def make(size=1.0):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0.302 * size, 5.589 * size))
        head = bpy.context.object
        head.name = "Head"
        head.scale = (0.9 * size, 1.1 * size, 1.236 * size)
        bpy.context.view_layer.update()
        out = [tube("左束", 0.3, size, -0.55), tube("右束", -0.3, size, 0.55)]
        for o in bpy.context.selected_objects:
            o.select_set(False)
        for o in out:
            o.select_set(True)
        result = call("groom.adopt")
        assert bpy.context.scene.mrelay_groom.head == head  # found by its name
        assert result.ok, result.message
        assert result.outputs["locks"] == 2
        return out

    return make


def test_stencil_is_what_blender_makes(hair):
    from mrelay.character.groom import store
    from mrelay.character.groom.stencil import stencil

    obj = hair()[0]
    x = store.read(obj)
    rows, cols, weights, quads = stencil(x)
    fine = np.stack([np.bincount(rows, weights * x[0][cols, c]) for c in range(3)], 1)
    obj.modifiers.new("s", "SUBSURF").levels = 1
    corner = obj.data.attributes.new("crease_vert", "FLOAT", "POINT")
    for v in x[4]:
        corner.data[v].value = 1
    bpy.context.view_layer.update()
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    want = np.array([v.co for v in mesh.vertices])
    assert np.abs(fine - want).max() < 1e-5
    assert len(quads) == len(mesh.polygons)


def test_stack_runs_from_the_start_and_keeps_what_was_moved_by_hand(hair):
    left, _ = hair()
    begin = points(left)
    state = bpy.context.scene.mrelay_groom
    assert call("groom.add", tool="CURL", values='{"amount": 0.2}').ok
    curled = points(left)
    assert np.abs(curled - begin).max() > 0.05
    state.steps[0].curl_amount = 0.0  # a slider
    assert np.abs(points(left) - begin).max() < 1e-5
    state.steps[0].curl_amount = 0.2
    assert np.abs(points(left) - curled).max() < 1e-5  # not piled up
    left.data.vertices[20].co.x += 0.3
    state.steps[0].enabled = False
    by_hand = points(left) - begin
    assert abs(by_hand[20, 0] - 0.3) < 1e-4
    assert np.abs(np.delete(by_hand, 20, 0)).max() < 1e-4


@pytest.mark.parametrize("size", [1.0, 0.25])
def test_solve_parts_crossing_locks(hair, size):
    from mrelay.character.groom import check, live, store

    objects = hair(size)
    where = live.frame(bpy.context.scene, objects)
    meshes = {}
    for o in objects:
        x = store.read(o)
        meshes[o.name] = (where.into(o, x[0]), *x[1:])
    assert any(p["kind"] == "发束互穿" for p in check.inspect(meshes, []))
    roots = [points(o)[:6] for o in objects]
    result = call("groom.solve")
    assert result.ok and not result.outputs["problems"], result.message
    assert result.outputs["moved"] and bpy.context.scene.mrelay_groom.state == "SOLVED"
    for o, was in zip(objects, roots, strict=False):
        assert np.abs(points(o)[:6] - was).max() < 0.03 * size
        assert np.ptp(points(o)[-6:], axis=0).max() < 0.006 * size


def test_stack_edits(hair):
    left, _right = hair()
    state = bpy.context.scene.mrelay_groom
    call("groom.add", tool="WIDTH")
    call("groom.add", tool="GRAVITY", side="LEFT", group="左束")
    assert [s.tool for s in state.steps] == ["WIDTH", "GRAVITY"] and state.index == 1
    call("groom.move", direction="UP")
    assert [s.tool for s in state.steps] == ["GRAVITY", "WIDTH"] and state.index == 0
    # a button sends every parameter with its default: nothing but the given value may change
    assert bpy.ops.mrelay.groom_set(values='{"amount": 0.7}') == {"FINISHED"}
    step = state.steps[0]
    assert (step.enabled, step.side, step.group, round(step.gravity_amount, 3)) == (True, "LEFT", "左束", 0.7)
    for bad in ({"values": '{"amount": 9}'}, {"values": '{"nope": 1}'}, {"values": "{"}, {"group": "没有"}):
        assert not call("groom.set", **bad).ok
        assert round(step.gravity_amount, 3) == 0.7
    assert not call("groom.add", tool="CURL", lock="没有").ok and len(state.steps) == 2
    before = points(left)
    call("groom.apply")
    assert not len(state.steps) and np.abs(points(left) - before).max() < 1e-6
    assert not call("groom.remove").ok


def test_pick_and_edit_mode(hair):
    _left, right = hair()
    state = bpy.context.scene.mrelay_groom
    call("groom.add", tool="CURL", values='{"amount": 0.2}')
    bpy.context.view_layer.objects.active = right
    bpy.ops.object.mode_set(mode="EDIT")
    state.steps[0].curl_amount = 0.3  # no live run, and no crash, inside edit mode
    result = call("groom.pick")
    assert result.ok and result.outputs["lock"] == "右束1" == state.steps[0].lock
    assert right.mode == "OBJECT"


def test_show_and_saved_file(hair, tmp_path):
    left, _ = hair()
    state = bpy.context.scene.mrelay_groom
    row = state.problems.add()
    row.kind, row.lock, row.text, row.at = "发束互穿", "左束1", "x", (0, -1, 5)
    assert call("groom.show", index=0).ok
    assert bpy.context.view_layer.objects.active == left and tuple(bpy.context.scene.cursor.location) == (
        0,
        -1,
        5,
    )
    call("groom.add", tool="CURL")
    shape = points(left)
    path = str(tmp_path / "h.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    assert call("groom.shape").ok
    assert np.abs(points(bpy.data.objects["左束"]) - shape).max() < 1e-5
    assert json.loads(bpy.data.objects["左束"]["mrelay_hair"])["name"] == ["左束1"]


def test_adopt_says_what_is_wrong(enabled):
    bpy.ops.mesh.primitive_cube_add()
    result = call("groom.adopt")
    assert not result.ok and "开口" in result.message
    assert not call("groom.solve").ok
