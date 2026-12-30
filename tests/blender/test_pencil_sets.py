"""Hidden lines with settings of their own, sets that render apart, and lines that are drawn over time."""

from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from test_pencil import _ball, _bare, _camera, _cube, _paint, _pixels, _run, _says, _strokes  # noqa: E402

from mrelay.lookdev import pencil  # noqa: E402

PIXEL = 4.0 / 480


@pytest.fixture(autouse=True)
def empty(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    _camera()


def _widths(hidden):
    """{kind: its width in pixels}"""
    out = {}
    for kind, _, radii, _ in _strokes(hidden=hidden):
        out.setdefault(kind, []).append(2 * radii.max() / PIXEL)
    return {kind: max(w) for kind, w in out.items()}


def test_hidden_lines_can_be_of_other_kinds_and_widths():
    _cube("Box")
    _run("lookdev.pencil_lines", **_bare(outline=4.0, hidden_lines="硬边=2"))
    assert _widths(False) == pytest.approx({"outline": 4.0}, abs=0.05)
    assert _widths(True) == pytest.approx({"hard": 2.0}, abs=0.05)
    _run("lookdev.pencil_lines", **_bare(hidden_lines="硬边=2"))  # and nothing that is seen
    assert not _strokes() and _strokes(hidden=True)
    for wrong in ("硬边", "硬边=粗", "毛边=2"):
        assert "hidden_lines" in _says("lookdev.pencil_lines", hidden_lines=wrong)


def test_every_hidden_kind_can_have_its_pen():
    _cube("Back", (0, 2, 0), 1.0)
    bpy.ops.mesh.primitive_plane_add(size=3.5, location=(0, -1, 0), rotation=(np.pi / 2, 0, 0))
    _paint(bpy.context.object, "Wall", (0.5, 0.5, 0.5, 1))
    _run("lookdev.pencil_pen", name="红", color="#FF0000", width=5.0)
    _run("lookdev.pencil_pen", name="蓝", color="#0000FF")
    how = _bare(outline=2.0, hard=2.0, hidden_lines="外轮廓=1,硬边=3")
    _run("lookdev.pencil_lines", pens="隐藏外轮廓=红,隐藏线=蓝", **how)
    found = {k: c[0].round(2).tolist() for k, _, _, c in _strokes(hidden=True)}
    assert found == {"outline": [1, 0, 0], "hard": [0, 0, 1]}
    assert _widths(True) == pytest.approx({"outline": 5.0, "hard": 3.0}, abs=0.05)
    # Lines that come out alone leave out the hidden ones of a kind as well.
    obj = pencil.objects_of(bpy.context.scene)[0]
    pencil.dials(obj)["外轮廓"][1](0.0)
    obj.update_tag()
    assert set(_widths(True)) == {"hard"}


def test_culled_faces_hide_nothing_and_have_no_lines():
    box = _cube("Box")
    _run("lookdev.pencil_lines", **_bare(hard=2.0, hidden=1.0))
    assert _strokes(hidden=True)
    box.data.materials[0].use_backface_culling = True
    _run("lookdev.pencil_lines", **_bare(hard=2.0, hidden=1.0))
    assert _strokes() and not _strokes(hidden=True)


def test_a_set_can_be_kept_for_rendering_apart(tmp_path):
    _ball("球")
    scene = bpy.context.scene
    _run("lookdev.pencil_lines", **_bare(outline=12.0, color="#FF0000"), apart=True)
    scene.render.film_transparent = True
    scene.render.filepath = str(tmp_path / "all.png")
    bpy.ops.render.render(write_still=True)

    def red(file):
        pixels = _pixels(file)
        return ((pixels[..., 0] > 0.9) & (pixels[..., 1] < 0.1) & (pixels[..., 3] > 0.9)).sum()

    assert red(tmp_path / "all.png") == 0
    done = _run("lookdev.pencil_render")
    assert red(done.outputs["file"]) > 100
    assert pencil.objects_of(scene)[0].hide_render


def _top(tmp_path):
    """Which colour lies on top where two lines cross, by how much of each is left."""
    scene = bpy.context.scene
    scene.render.film_transparent, scene.render.filepath = True, str(tmp_path / "top.png")
    bpy.ops.render.render(write_still=True)
    pixels = _pixels(tmp_path / "top.png")
    solid = pixels[pixels[..., 3] > 0.9]
    return "red" if (solid[:, 0] > 0.8).sum() > (solid[:, 2] > 0.8).sum() else "blue"


def test_sets_can_be_laid_over_each_other_in_any_order(tmp_path):
    _ball("左", (-0.4, 0, 0), 0.8)
    _ball("右", (0.4, 0, 0), 0.8)
    how = _bare(outline=30.0)
    _run("lookdev.pencil_lines", name="红", objects="左", **how, color="#FF0000")
    _run("lookdev.pencil_lines", name="蓝", objects="右", **how, color="#0000FF")
    assert _top(tmp_path) == "blue"  # the last one made
    _run("lookdev.pencil_lines", name="红", objects="左", **how, color="#FF0000", layer=1)
    assert _top(tmp_path) == "red"
    out = _run("lookdev.pencil_render", format="SVG").outputs["file"]
    text = Path(out).read_text("utf-8")
    assert text.rindex("#0000FF") < text.rindex("#FF0000")  # what comes later in an SVG is on top


def _drawn(frame):
    bpy.context.scene.frame_set(frame)
    return {k: sum(np.linalg.norm(np.diff(s[1], axis=0), axis=1).sum() for s in _strokes() if s[0] == k)
            for k in {s[0] for s in _strokes()}}  # fmt: skip


def test_a_line_can_be_drawn_over_time():
    _ball("球")
    _run("lookdev.pencil_lines", **_bare(outline=4.0, soft=0.3, grow_start=10, grow_end=30))
    assert not _drawn(10)
    half, whole = _drawn(20)["outline"], _drawn(30)["outline"]
    assert half == pytest.approx(whole / 2, rel=0.03) and whole == pytest.approx(2 * np.pi, rel=0.03)
    assert _drawn(99)["outline"] == pytest.approx(whole)


def test_strokes_can_be_drawn_one_after_another():
    _cube("Box")
    how = _bare(outline=3.0, grow_start=0, grow_end=60)
    counts = {}
    for apart in (0.0, 1.0):
        _run("lookdev.pencil_lines", **how, grow_apart=apart)
        bpy.context.scene.frame_set(60)
        full = len(_strokes())
        bpy.context.scene.frame_set(30)
        counts[apart] = len(_strokes()) / full
    assert counts[0.0] == 1 and 0.4 <= counts[1.0] <= 0.7
