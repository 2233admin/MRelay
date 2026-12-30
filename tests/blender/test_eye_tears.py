"""Water that stands in the eye: found by itself, trembling, and gone without a trace."""

import math

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import eye_cry, eye_tears


@pytest.fixture(autouse=True)
def _face(enabled):
    """A flat face with two slits, and an eye behind each: a white and an iris before it."""
    for kind in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.node_groups):
        for item in list(kind):
            kind.remove(item)
    scene = bpy.context.scene
    points, faces = [], []
    steps = np.linspace(-1.5, 1.5, 61)
    for x in steps:
        for z in steps:
            points.append((x, 0.0, z))
    for a in range(60):
        for b in range(60):
            x, z = steps[a] + 0.025, steps[b] + 0.025
            if ((abs(x) - 0.7) / 0.5) ** 2 + (z / 0.3) ** 2 > 1:
                faces.append((a * 61 + b, (a + 1) * 61 + b, (a + 1) * 61 + b + 1, a * 61 + b + 1))
    _mesh("Face", points, faces)
    iris = bpy.data.materials.new("Iris")
    for side in (-0.7, 0.7):
        _sheet(f"White{side}", (side, 0.16), 0.6, None)
        _sheet(f"Iris{side}", (side, 0.12), 0.25, iris)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", 3.0
    camera.location, camera.rotation_euler = (0, -5, 0), (math.pi / 2, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    bpy.context.view_layer.update()
    yield


def _mesh(name, points, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    mesh.uv_layers.new(name="UVMap")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _sheet(name, at, half, mat):
    x, y = at
    corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
    obj = _mesh(name, [(x + a, y, b) for a, b in corners], [(0, 1, 2, 3)])
    for loop, uv in zip(obj.data.uv_layers[0].data, ((0, 0), (1, 0), (1, 1), (0, 1)), strict=True):
        loop.uv = uv
    if mat:
        obj.data.materials.append(mat)


def _run(**how):
    given = {"objects": "Iris-0.7,Iris0.7", **how}
    return REGISTRY.invoke("lookdev.eye_tears", given, bpy.context, actor="human")


def _tears():
    return [o for o in bpy.data.objects if o.get(eye_tears.MARK)]


def _shot(folder, frame):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8
    scene.render.resolution_x = scene.render.resolution_y = 200
    scene.render.film_transparent = False
    scene.frame_set(frame)
    scene.render.filepath = str(folder / f"{frame}.png")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    out = np.empty(200 * 200 * 4, np.float32)
    image.pixels.foreach_get(out)
    bpy.data.images.remove(image)
    return out.reshape(200, 200, 4)[..., :3]


def test_water_follows_the_lower_lid():
    done = _run(height=0.2)
    assert done.ok, done.message
    assert len(_tears()) == 2
    for tear in _tears():
        spots = np.array([tear.matrix_world @ v.co for v in tear.data.vertices]).reshape(-1, eye_tears.UP, 3)
        side = np.abs(spots[:, 0, 0]) - 0.7
        lid = -0.3 * np.sqrt(np.clip(1 - (side / 0.5) ** 2, 0, 1))
        inner = np.abs(side) < 0.35
        assert np.ptp(side) > 0.75  # from one corner to the other
        assert np.abs(spots[inner, 0, 2] - lid[inner]).max() < 0.06
        assert np.abs(side).max() < 0.56  # and not beyond
        assert (spots[np.abs(side) < 0.2, -1, 1] < 0.12).all()  # before the iris
        assert 0.07 < (spots[:, -1, 2] - spots[:, 0, 2]).max() < 0.13


def test_it_trembles_without_a_driver_and_goes_away(tmp_path):
    dry = _shot(tmp_path, 1)
    assert _run().ok
    wet, later = _shot(tmp_path, 1), _shot(tmp_path, 9)
    assert np.abs(wet - dry).max() > 0.2 and np.abs(wet - later).max() > 0.2
    assert np.abs(wet - dry)[130:].max() < 0.02  # nothing above the eye
    trees = [m.node_tree for o in _tears() for m in o.data.materials] + [bpy.data.node_groups[eye_tears.NAME]]
    assert not any(t.animation_data and t.animation_data.drivers for t in trees)
    assert _run().ok and len(_tears()) == 2  # again: not a second water on the first
    assert _run(remove=True).ok and not _tears()
    assert np.allclose(_shot(tmp_path, 1), dry, atol=0.01)


def test_it_goes_with_a_blink_and_with_the_head():
    face = bpy.data.objects["Face"]
    face.shape_key_add(name="Basis")
    blink = face.shape_key_add(name="Blink")
    blink.value = 0.0
    for point in blink.data:
        point.co.z += 0.2
    assert _run().ok
    tear = _tears()[0]
    before = tear.data.shape_keys.key_blocks["Blink"].value
    blink.value = 1.0
    face.location.x = 2.0
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    moved, still = tear.evaluated_get(graph), tear.data.vertices[0].co
    assert before == 0 and moved.matrix_world.translation.x == pytest.approx(2.0)
    assert moved.data.vertices[0].co.z - still.z == pytest.approx(0.2, abs=0.01)


def test_it_says_what_is_missing():
    assert "没有材质" in _run(materials="Nobody").message
    bpy.data.objects.remove(bpy.data.objects["Face"])
    bpy.context.view_layer.update()
    assert "没找到下眼睑" in _run().message


def _cry(**how):
    given = {"objects": "Iris-0.7,Iris0.7", **how}
    return REGISTRY.invoke("lookdev.eye_cry", given, bpy.context, actor="human")


def _runs():
    return [o for o in bpy.data.objects if o.get(eye_cry.MARK)]


def test_a_tear_runs_down_the_skin_and_not_the_standing_water():
    assert _run().ok
    done = _cry(places="0.3,0.8", length=1.5)
    assert done.ok, done.message
    assert len(_runs()) == 4 and len(_tears()) == 2
    for run in _runs():
        spots = np.array([run.matrix_world @ v.co for v in run.data.vertices])
        assert spots[:, 2].max() < -0.1 and np.ptp(spots[:, 2]) == pytest.approx(0.75, abs=0.05)
        assert (spots[:, 1] < 0).all() and (spots[:, 1] > -0.02).all()  # on it, neither in it nor off it
    assert not any(o.hide_viewport for o in _tears())
    assert _cry(remove=True).ok and not _runs() and len(_tears()) == 2


def test_it_bends_round_the_cheek_and_stops_under_the_chin():
    face = bpy.data.objects["Face"]
    for v in face.data.vertices:  # below -0.6 the face turns back in a quarter circle
        over = max(-0.6 - v.co.z, 0) / 0.5
        if over:
            v.co.y, v.co.z = 0.5 * (1 - math.cos(over)), -0.6 - 0.5 * math.sin(over)
    face.data.update()
    bpy.context.view_layer.update()
    assert _cry(length=10.0).ok
    for run in _runs():
        spots = np.array([run.matrix_world @ v.co for v in run.data.vertices])
        assert 0.15 < spots[:, 1].max() < 0.5 and spots[:, 2].min() > -1.12


def test_the_flow_dial_and_the_drops(tmp_path):
    dry = _shot(tmp_path, 1)
    assert _cry(flow=0.0, places="0.5", length=1.5).ok
    assert np.allclose(_shot(tmp_path, 1), dry, atol=0.01)
    dials = [n for o in _runs() for n in o.data.materials[0].node_tree.nodes if n.type == "GROUP"]
    reach = []
    for much in (0.4, 0.9):
        for node in dials:
            node.inputs["流到哪"].default_value = much
        wet = np.abs(_shot(tmp_path, 1) - dry).max(-1) > 0.05
        reach.append(np.nonzero(wet)[0].min())  # row 0 is the bottom
    assert reach[1] < reach[0] - 15
    a, b = _shot(tmp_path, 1), _shot(tmp_path, 30)
    assert np.abs(a - b).max() > 0.1  # drops go on running
    for node in dials:
        node.inputs["滴得多快"].default_value = 0.0
    assert np.allclose(_shot(tmp_path, 1), _shot(tmp_path, 30), atol=0.01)


def test_made_in_a_pose_it_still_moves_only_once():
    face = bpy.data.objects["Face"]
    face.shape_key_add(name="Basis")
    puff = face.shape_key_add(name="Puff")
    for point in puff.data:
        point.co.y -= 0.3
    puff.value = 1.0
    bpy.context.view_layer.update()
    assert _run().ok and _cry().ok
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    for tear in _runs():
        shown = tear.evaluated_get(graph).data.vertices
        assert np.mean([v.co.y for v in shown]) == pytest.approx(-0.306, abs=0.01)
    assert puff.value == 1.0 and not face.show_only_shape_key


def test_places_are_checked():
    assert "0 到 1" in _cry(places="3").message
