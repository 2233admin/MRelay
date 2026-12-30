"""Knitting out of real yarn: on a sock and on a ball, tied to what it is on, off again whole."""

import math

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import knit, real_size


@pytest.fixture(autouse=True)
def _scene(enabled):
    """A tube 6 cm across and 12 cm tall, shut below and open above."""
    for kind in ("objects", "meshes", "materials", "node_groups", "hair_curves"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    bpy.context.scene.pop(real_size.METRE, None)
    many, high = 48, 24
    points = [
        (0.03 * math.cos(a), 0.03 * math.sin(a), 0.12 * k / high)
        for k in range(high + 1)
        for a in np.arange(many) / many * math.tau
    ]
    faces = [
        (k * many + i, k * many + (i + 1) % many, (k + 1) * many + (i + 1) % many, (k + 1) * many + i)
        for k in range(high)
        for i in range(many)
    ]
    points.append((0, 0, 0))
    faces += [((i + 1) % many, i, len(points) - 1) for i in range(many)]
    mesh = bpy.data.meshes.new("Sock")
    mesh.from_pydata(points, [], faces)
    sock = bpy.data.objects.new("Sock", mesh)
    bpy.context.scene.collection.objects.link(sock)
    bpy.context.view_layer.update()
    yield


def _run(**how):
    out = REGISTRY.invoke("lookdev.knit", {"objects": "Sock"} | how, bpy.context, actor="human")
    bpy.context.view_layer.update()
    return out


def _made():
    return [o for o in bpy.data.objects if o.get(knit.MARK)]


def _yarn(obj):
    """Where the yarn is now, in the world, with how thick it is."""
    data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    spots = np.empty(len(data.points) * 3, np.float32)
    data.attributes["position"].data.foreach_get("vector", spots)
    thick = np.empty(len(data.points), np.float32)
    data.attributes["radius"].data.foreach_get("value", thick)
    world = np.array(obj.matrix_world)
    return spots.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3], thick


def test_a_sock_is_knitted_in_loops_of_the_size_asked_for():
    out = _run(preset="毛衣", loop=6.0, fuzz=0.0)
    assert out.ok, out.message
    (made,) = _made()
    fibres = knit.LOOPS["毛衣"][3]
    (length,) = {len(c.points) for c in made.data.curves}
    assert abs((length - 1) / knit.PER - math.tau * 30 / 6.0) < 2
    spots, _ = _yarn(made)
    assert len(spots) == len(made.data.points) * fibres
    # All of it lies on the sock: neither inside the leg nor adrift. The yarn is 1.3 mm in radius here.
    side = spots[spots[:, 2] > 0.02]
    far = np.hypot(side[:, 0], side[:, 1]) - 0.03
    assert far.min() > -0.0003 and far.max() < 0.006
    assert spots[:, 2].max() > 0.11 and spots[:, 2].min() < 0.001


def test_it_moves_with_the_thing_and_keeps_its_size_on_a_scaled_one():
    sock = bpy.data.objects["Sock"]
    sock.scale = (2, 2, 2)
    bpy.context.view_layer.update()
    assert _run(preset="棉袜", loop=6.0, fuzz=1.0).ok
    (made,) = _made()
    spots, _ = _yarn(made)
    side = spots[(spots[:, 2] > 0.04) & (spots[:, 2] < 0.2)]
    assert abs(np.median(np.hypot(side[:, 0], side[:, 1])) - 0.06) < 0.003
    for v in sock.data.vertices:
        v.co.x += 0.05
    sock.data.update()
    sock.location.z = 1.0
    bpy.context.view_layer.update()
    moved, _ = _yarn(made)
    assert np.allclose(moved - spots, (0.1, 0, 1.0), atol=2e-3)


def test_again_replaces_a_refusal_keeps_and_remove_takes_all():
    assert _run(preset="毛衣").ok
    assert _run(preset="棉袜", loop=5.0).ok
    (made,) = _made()
    assert made.name.startswith("棉袜")
    # Far too fine: says what would do, and leaves the older one.
    out = _run(preset="白丝", loop=0.05)
    assert not out.ok and "loop" in out.message
    assert _made() == [made]
    assert _run(remove=True).ok
    assert not _made() and not bpy.data.hair_curves and not bpy.data.materials


def test_a_renamed_thing_keeps_its_knitting_and_a_new_one_of_that_name_has_none():
    assert _run(preset="毛衣").ok
    sock = bpy.data.objects["Sock"]
    sock.name = "Sleeve"
    other = bpy.data.objects.new("Sock", sock.data.copy())
    bpy.context.scene.collection.objects.link(other)
    assert _run(objects="Sock", remove=True).outputs["removed"] == 0
    assert _run(objects="Sleeve", preset="毛衣").ok
    assert len(_made()) == 1
    assert _run(objects="Sleeve", remove=True).outputs["removed"] == 1


def test_a_wrong_colour_or_an_endless_loop_count_leaves_nothing_behind():
    for how in ({"color": "white"}, {"color": "#GGGGGG"}, {"loop": 0.001}):
        assert not _run(preset="毛衣", **how).ok
        assert not bpy.data.hair_curves and not bpy.data.materials
    # The ball made to show it on goes too, with its mesh.
    assert not _run(objects="", ball=True, color="#GGGGGG").ok
    assert [m.name for m in bpy.data.meshes] == ["Sock"] and len(bpy.data.objects) == 1


def test_what_has_no_two_ends_is_refused():
    data = bpy.data.meshes.new("Flat")
    data.from_pydata([(0, 0, 0), (0.1, 0, 0), (0, 0, 0.1)], [], [(0, 1, 2)])
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("Flat", data))
    out = _run(objects="Flat")
    assert not out.ok and not _made()


def test_a_ball_to_show_the_yarn_and_its_material_for_elsewhere():
    out = _run(objects="", ball=True, preset="毛衣", asset=True, color="#FFFFFF")
    assert out.ok, out.message
    (made,) = _made()
    mat = made.data.materials[0]
    assert mat.asset_data is not None
    assert tuple(mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value) == (1, 1, 1, 1)
    spots, _ = _yarn(made)
    far = np.linalg.norm(spots, axis=1)
    assert np.quantile(far, 0.001) > 0.044 and np.quantile(far, 0.98) < 0.050
    # An asset is kept when the knitting goes.
    assert _run(objects=made.parent.name, remove=True).ok
    assert "毛衣线" in bpy.data.materials


def test_the_rows_lie_evenly_so_no_bands_show():
    assert _run(objects="", ball=True, preset="白丝", fuzz=0.0).ok
    (made,) = _made()
    count = len(made.data.curves)
    spots = np.empty(len(made.data.points) * 3, np.float32)
    made.data.attributes["position"].data.foreach_get("vector", spots)
    x = spots.reshape(count, -1, 3)[:, :, 0].mean(1) / 0.045
    step = np.abs(np.diff(np.arccos(np.clip(x, -1, 1))))[8:-8] * 45
    assert abs(np.median(step) - 0.92) < 0.03 and step.min() > 0.75 and step.max() < 1.1
