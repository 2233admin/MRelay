# SPDX-License-Identifier: GPL-3.0-only
"""A reference picture gives its camera, a straightened plane, and a list of what a render gets wrong."""

import json

import bpy
import numpy as np
import pytest
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import picture, picture_ops


@pytest.fixture(autouse=True)
def empty_scene(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj)


def _run(op, **values):
    return REGISTRY.invoke(f"lookdev.{op}", values, bpy.context, actor="human")


def _camera(place, to, lens=32.0, shift=(0.03, -0.06)):
    data = bpy.data.cameras.new("Known")
    data.lens, data.shift_x, data.shift_y = lens, *shift
    cam = bpy.data.objects.new("Known", data)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = place
    cam.rotation_euler = (Vector(to) - Vector(place)).to_track_quat("-Z", "Y").to_euler()
    scene = bpy.context.scene
    scene.camera, scene.render.resolution_x, scene.render.resolution_y = cam, 960, 540
    bpy.context.view_layer.update()
    return cam


def _pixels(places):
    seen = [world_to_camera_view(bpy.context.scene, bpy.context.scene.camera, Vector(p)) for p in places]
    return [[s.x * 960, (1 - s.y) * 540] for s in seen]


def _blank(path):
    return picture_ops._write(np.full((540, 960, 3), 0.5), str(path))


def test_a_box_gives_its_camera_and_its_proportions(enabled, tmp_path):
    _camera((-1.4, -2.4, 1.9), (0, 0, 0.1))
    x, y, z = 0.5, 0.85, 0.24
    corners = [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z), (-x, -y, 0), (x, -y, 0), (-x, y, 0)]
    points = _pixels(corners)
    result = _run("picture_camera", reference=_blank(tmp_path / "r.png"), points=json.dumps(points))
    assert result.ok, result.message
    assert result.outputs["off"] < 2.0
    assert result.outputs["shape"]["depth"] == pytest.approx(1.7, rel=0.06)
    assert result.outputs["shape"]["height"] == pytest.approx(0.24, rel=0.12)
    bpy.context.view_layer.update()
    assert np.allclose(_pixels(corners), points, atol=2.5)  # Blender's camera sees what was solved


def test_a_circle_gives_a_camera_and_the_plane_can_be_laid_out(enabled, tmp_path):
    _camera((1.5, -2.6, 1.8), (0, 0, 0))
    turns = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    rim = _pixels([(np.cos(a), np.sin(a), 0) for a in turns])
    across, mark = _pixels([(-0.8, 0, 0), (0.8, 0, 0)]), _pixels([(0.5, 0.25, 0)])[0]
    center = _pixels([(0, 0, 0)])
    rgb = np.zeros((540, 960, 3))
    y, x = np.mgrid[:540, :960]
    rgb[np.hypot(x - mark[0], y - mark[1]) < 9] = 1.0
    reference = picture_ops._write(rgb, str(tmp_path / "r.png"))
    given = {
        "shape": "circle",
        "points": json.dumps(rim),
        "across": json.dumps(across),
        "center": json.dumps(center),
    }
    result = _run("picture_camera", reference=reference, **given)
    assert result.ok and result.outputs["off"] < 2.0, result.message
    bpy.context.view_layer.update()
    flat = _run(
        "picture_flatten", reference=reference, output=str(tmp_path / "f.png"), pixels=400, grid=0.0,
        points=json.dumps([mark]),
    )  # fmt: skip
    assert flat.ok, flat.message
    assert flat.outputs["places"][0] == pytest.approx([0.5, 0.25], abs=0.02)
    ys, xs = np.nonzero(picture_ops._read(flat.outputs["path"])[..., 0] > 0.5)
    assert xs.mean() / 200 - 1 == pytest.approx(0.5, abs=0.03)
    assert 1 - ys.mean() / 200 == pytest.approx(0.25, abs=0.03)


@pytest.mark.parametrize(
    "points",
    [
        "nonsense",
        "[[1, 2], [3]]",
        "[]",
        "[[1, 2], [3, 4]]",
        "[[NaN, 1], [2, 3], [4, 5], [6, 7], [8, 9], [1, 1]]",
    ],
)
def test_points_that_make_no_sense_are_refused_and_no_camera_is_made(enabled, tmp_path, points):
    result = _run("picture_camera", reference=_blank(tmp_path / "r.png"), points=points)
    assert not result.ok and bpy.context.scene.camera is None


def _lid(size=0.012, strength=0.12, tint=(1.0, 1.0, 1.0), upright=True):
    """A plain surface with two lamps mirrored in it and soft bands."""
    y, x = np.mgrid[:720, :1280] / 1280
    base = 0.55 + 0.03 * np.sin((x if upright else y) * 90)
    for at in ((0.35, 0.2), (0.7, 0.33)):
        base = base + strength * np.exp(-0.5 * ((x - at[0]) ** 2 + (y - at[1]) ** 2) / size**2)
    return np.clip(base[..., None] * np.array([1.0, 0.75, 0.6]) * tint, 0, 1)


def _said(report):
    return "；".join(p["text"] for p in report["problems"])


def test_the_same_picture_has_no_problems():
    report = picture.compare(_lid(), _lid())
    assert report["color_off"] == 0.0 and report["problems"] == []
    assert report["spots"]["reference"] == report["spots"]["matched"] == 2


def test_each_fault_is_named():
    want = _lid()
    assert "太大" in _said(picture.compare(want, _lid(size=0.03)))
    assert "太淡" in _said(picture.compare(want, _lid(strength=0.05)))
    assert "没对上" in _said(picture.compare(want, _lid(strength=0.0)))
    assert "太横" in _said(picture.compare(want, _lid(upright=False)))
    assert "偏蓝" in _said(picture.compare(want, _lid(tint=(0.8, 1.0, 1.4))))
    assert "偏暗" in _said(picture.compare(want, _lid() * 0.7))
    noise = np.random.default_rng(1).normal(0, 0.12, (90, 160)).repeat(8, 0).repeat(8, 1)[..., None]
    assert "斑驳太重" in _said(picture.compare(want, np.clip(want + noise, 0, 1)))


def test_one_part_or_all_but_a_part():
    want, have = _lid(), _lid()
    have[:, :300] = 0.0
    assert picture.compare(want, have)["color_off"] > 5
    assert picture.compare(want, have, area=(0.3, 0.0, 0.7, 1.0))["color_off"] < 0.1
    assert picture.compare(want, have, ignore=[(0.0, 0.0, 0.25, 1.0)])["color_off"] < 0.1
    with pytest.raises(ValueError, match="太小"):
        picture.compare(want, have, ignore=[(0.0, 0.0, 1.0, 1.0)])


def test_the_operation_reads_files_and_saves_a_sheet(enabled, tmp_path):
    want = picture_ops._write(_lid(), str(tmp_path / "a.png"))
    have = picture_ops._write(_lid(size=0.03), str(tmp_path / "b.png"))
    sheet = tmp_path / "sheet.png"
    result = _run("picture_compare", reference=want, render=have, sheet=str(sheet))
    assert result.ok and "太大" in result.message and sheet.is_file()
    assert not [i for i in bpy.data.images if i.name.startswith("mrelay picture")]
    square = picture_ops._write(_lid()[:, :720], str(tmp_path / "c.png"))
    assert not _run("picture_compare", reference=want, render=square).ok
    assert not _run("picture_compare", reference=want, render=have, area="1,2").ok
    mask = np.zeros((720, 1280, 3))
    mask[:, 640:] = 1.0
    mask = picture_ops._write(mask, str(tmp_path / "mask.png"))
    half = np.array(_lid())
    half[:, 660:] = 0.0
    half = picture_ops._write(half, str(tmp_path / "half.png"))
    assert _run("picture_compare", reference=want, render=half).outputs["color_off"] > 5
    result = _run("picture_compare", reference=want, render=half, ignore=mask)
    assert result.ok and result.outputs["color_off"] < 0.5


def _paving(sides, turn):
    """Slabs in a grid, dark seams between them."""
    y, x = np.mgrid[:720, :1280] / 160
    x, y = (x + turn) % 1 - 0.5, (y + turn * 0.7) % 1 - 0.5
    angles = np.arange(sides) * 2 * np.pi / sides
    reach = np.max([x * np.cos(a) + y * np.sin(a) for a in angles], axis=0)
    return np.where(reach < 0.42, 0.6, 0.25)[..., None] * np.ones(3)


def test_other_shapes_in_other_places_are_told_apart_from_other_colours():
    want = _paving(6, 0.0)
    assert "轮廓" not in _said(picture.compare(want, want * 0.8))
    assert "轮廓只对上" in _said(picture.compare(want, _paving(3, 0.45)))


def test_an_error_names_the_field_that_is_wrong(enabled, tmp_path):
    given = {"shape": "circle", "points": "[[1, 2], [3, 4], [5, 6], [7, 8], [9, 9], [2, 8]]"}
    result = _run("picture_camera", reference=_blank(tmp_path / "r.png"), across="[1, 2, 3, 4]", **given)
    assert not result.ok and result.message.count("across") and "points" not in result.message


def _drawn(bare=()):
    """Fine strokes everywhere, but for the columns named."""
    y, x = np.mgrid[:720, :1280]
    rgb = 0.5 + 0.1 * np.sin(x * 0.9) * np.sin(y * 0.8)
    for start in bare:
        rgb[:, start : start + 320] = 0.5
    return np.repeat(rgb[..., None], 3, axis=2)


def test_a_bare_part_is_named_even_if_the_average_holds():
    want, have = _drawn(), _drawn(bare=[320])
    have[:, 640:] = 0.5 + (have[:, 640:] - 0.5) * 1.6  # busier elsewhere, so that the mean says nothing
    found = picture.detail(want, have)
    assert found["short"] == pytest.approx(0.25, abs=0.03)
    assert 0.25 < float(found["where"][1:].split(",")[0]) < 0.5
    assert "细节不够" in _said(picture.compare(want, have))
    assert picture.detail(want, want)["short"] == 0.0
    assert picture.detail(want, have, ignore=[(0.25, 0.0, 0.25, 1.0)])["short"] == 0.0


def test_a_render_is_held_against_the_one_kept():
    base = _drawn()
    noise = np.random.default_rng(3).normal(0, 0.004, base.shape)
    assert picture.changed(base, base) == [] == picture.changed(base, base + noise)
    warmer = base.copy()
    warmer[:120, :160] *= [1.1, 1.0, 0.9]
    (said,) = picture.changed(base, warmer)
    assert said["what"] == "颜色变了" and said["cells"] < 40
    assert "细节少了" in [c["what"] for c in picture.changed(base, _drawn(bare=[640]))]
    assert "细节或噪点多了" in [c["what"] for c in picture.changed(_drawn(bare=[640]), base)]
    with pytest.raises(ValueError, match="大小不同"):
        picture.changed(base, base[:360])
