"""`lookdev.shade_table`: colours in the shade from curves, strips and .cube files, in layers and zones."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from mrelay.core.ops import REGISTRY  # noqa: E402
from test_toon import _ball, _camera, _core, _neutral, _render, _run  # noqa: E402

COAT = (0.6, 0.35, 0.25)
CURVES = json.dumps([{"light": 0.9}, {"light": 0.5, "color": 0.4, "toward": "#4060d0", "by": 0.05}])


@pytest.fixture(scope="module")
def ball(fresh_module):
    """One ball for the whole file: laying out the toon material is the slow part."""
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj)
    ball = _ball("Coat", color=(*COAT, 1))
    _camera()
    _run("lookdev.toon_apply", objects="Coat", style="cel", outline=0.0)
    _neutral(_core(ball))
    _run("lookdev.toon_light", azimuth=math.pi, elevation=0.0)  # from behind: all in the shade
    return ball


@pytest.fixture
def coat(ball):
    from mrelay.lookdev import toon_ops

    toon_ops._feed_table(ball.data.materials[0], None)
    return ball


def _middle(folder, name="a"):
    return _render(folder / f"{name}.exr", 64)[32, 32, :3]


def _expected(layer):
    from mrelay.lookdev import shade_table

    return shade_table.shade(np.array(COAT), layer)


def test_curve_leaves_colours_alone_when_it_asks_nothing(enabled):
    from mrelay.lookdev import shade_table

    colors = np.random.default_rng(1).random((200, 3))
    assert shade_table.shade(colors, {"light": 1.0}) == pytest.approx(colors, abs=1e-4)
    skin = shade_table.shade(np.array([0.92, 0.74, 0.65]), shade_table.KINDS["skin"])
    assert (skin < [0.92, 0.74, 0.65]).all() and skin[0] > skin[1] > skin[2]


def test_layers_are_led_by_a_value_that_can_move(coat, tmp_path):
    layers = json.loads(CURVES)
    _run("lookdev.shade_table", objects="Coat", curves=CURVES, along="0", size=32)
    assert _middle(tmp_path, "a") == pytest.approx(_expected(layers[0]), abs=0.015)
    node = _core(coat).inputs["Shade Table"].links[0].from_node
    node.inputs["Layer"].default_value = 1.0
    assert _middle(tmp_path, "b") == pytest.approx(_expected(layers[1]), abs=0.015)
    node.inputs["Layer"].default_value = 0.5
    half = (_expected(layers[0]) + _expected(layers[1])) / 2
    assert _middle(tmp_path, "c") == pytest.approx(half, abs=0.015)


def test_what_faces_away_from_the_light_takes_the_deep_layer(coat, tmp_path):
    _run("lookdev.shade_table", objects="Coat", curves=CURVES, size=16)
    picture = _render(tmp_path / "a.exr", 64)
    deep = _expected(json.loads(CURVES)[1])
    assert picture[32, 32, :3] == pytest.approx(deep, abs=0.02)
    assert picture[32, 7, 0] > picture[32, 32, 0] + 0.05  # near the edge the light is closer


def test_zones_follow_an_attribute(coat, tmp_path):
    zone = coat.data.attributes.new("leather", "FLOAT", "POINT")
    zone.data.foreach_set("value", [float(v.co.x > 0) for v in coat.data.vertices])
    curves = json.dumps([[{"light": 0.9}], [{"light": 0.5}]])
    _run("lookdev.shade_table", objects="Coat", curves=curves, across="attribute:leather", size=16)
    picture = _render(tmp_path / "a.exr", 64)
    assert picture[32, 22, :3] == pytest.approx(_expected({"light": 0.9}), abs=0.02)
    assert picture[32, 42, :3] == pytest.approx(_expected({"light": 0.5}), abs=0.02)


def _swapped(path, n, gain):
    """A .cube that hands red to blue; red runs fastest."""
    at = np.arange(n) / (n - 1)
    rows = [f"{b * gain:.6f} {g * gain:.6f} {r * gain:.6f}" for b in at for g in at for r in at]
    path.write_text(f'TITLE "t"\n# note\nLUT_3D_SIZE {n}\n' + "\n".join(rows), encoding="utf8")
    return str(path)


def test_cube_files_of_other_sizes_stack(coat, tmp_path):
    files = _swapped(tmp_path / "a.cube", 17, 1.0) + "," + _swapped(tmp_path / "b.cube", 9, 0.5)
    said = _run("lookdev.shade_table", objects="Coat", tables=files, along="0").outputs
    assert (said["size"], said["layers"]) == (17, 2)
    assert _middle(tmp_path) == pytest.approx(COAT[::-1], abs=0.015)


def test_strip_with_two_rows_is_two_layers_either_way_up(coat, tmp_path):
    n = 8
    row, column = np.mgrid[0:n, 0 : n * n]
    for up in (False, True):
        green = row if up else n - 1 - row  # rows of a picture start at the bottom
        first = np.dstack([column // n, green, column % n, np.full_like(row, n - 1)]) / (n - 1)
        second = first * [0.5, 0.5, 0.5, 1]
        image = bpy.data.images.new("strip", n * n, n * 2)
        image.pixels.foreach_set(np.concatenate([second, first]).astype(np.float32).ravel())
        image.file_format, file = "PNG", str(tmp_path / f"{up}.png")
        image.save(filepath=file)
        assert _run("lookdev.shade_table", objects="Coat", tables=file, along="0").outputs["layers"] == 2
        assert _middle(tmp_path, str(up)) == pytest.approx(COAT[::-1], abs=0.03)


def test_layers_survive_a_saved_look_and_the_shelf_copy(coat, tmp_path):
    from mrelay.lookdev import shade_table, toon_ops

    _run("lookdev.shade_table", objects="Coat", curves=CURVES, along="1", size=16)
    before = _middle(tmp_path, "before")
    folder = Path(_run("lookdev.toon_export", objects="Coat").outputs["folder"])
    toon_ops._feed_table(coat.data.materials[0], None)
    _run("lookdev.toon_import", file=str(folder / "look.json"))
    assert shade_table.setup_of(_core(coat)) == {"layers": 2, "zones": 1, "along": "1.0", "across": "0"}
    assert _middle(tmp_path, "after") == pytest.approx(before, abs=0.01)


@pytest.mark.parametrize(
    ("asked", "said"),
    [
        ({"kind": "wood"}, "不认识的种类"),
        ({"curves": "[{"}, "JSON"),
        ({"curves": '{"lihgt": 1}'}, "不认识的参数"),
        ({"curves": '[[{"light": 1}], [{"light": 1}, {"light": 0.5}]]'}, "层数要一样"),
        ({"along": "moon"}, "驱动方式"),
        ({"tables": "nothing.cube"}, "找不到"),
    ],
)
def test_wrong_requests_change_nothing(coat, asked, said):
    groups = len(bpy.data.node_groups)
    result = REGISTRY.invoke("lookdev.shade_table", {"objects": "Coat"} | asked, bpy.context, actor="human")
    assert not result.ok and said in result.message
    assert not _core(coat).inputs["Shade Table"].is_linked and len(bpy.data.node_groups) == groups
