# SPDX-License-Identifier: GPL-3.0-only
"""Modeling steps, the mesh gate and the view reviews, on generated shapes."""

import importlib.util
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import REPO

bpy = pytest.importorskip("bpy")


@pytest.fixture(autouse=True)
def empty_scene():
    bpy.context.scene.unit_settings.scale_length = 1
    for group in (bpy.data.objects, bpy.data.images):
        for item in list(group):
            group.remove(item)


@pytest.fixture
def native():
    from mrelay.infheart.native.automation import (
        geometry_gate,
        landmark_fit,
        layer_review,
        mesh_trial,
        reference_review,
        view_fit,
    )

    return SimpleNamespace(
        gate=geometry_gate.inspect,
        landmarks=landmark_fit.reference_landmarks,
        depth=layer_review._depth,
        edit_copy=mesh_trial.edit_copy,
        sample=reference_review._sample_rgb,
        compare_views=view_fit.compare_views,
    )


def call(name, **params):
    from mrelay.core.ops import REGISTRY

    return REGISTRY.invoke(name, params, bpy.context, actor="agent")


def step(tool, **params):
    return call("model.step", tool=tool, params=json.dumps(params))


def shape(kind, name, at=(0, 0, 0), **params):
    getattr(bpy.ops.mesh, f"primitive_{kind}_add")(location=at, **params)
    bpy.context.object.name = name
    return bpy.context.object


def picture(name="Sheet", size=200, value=0.5, is_float=False):
    image = bpy.data.images.new(name, size, size, float_buffer=is_float)
    pixels = np.ones((size * size, 4), np.float32)
    pixels[:, :3] = value
    image.pixels.foreach_set(pixels.ravel())
    return image


def view(**more):
    outline = [[50, 50], [150, 50], [150, 150], [50, 150]]
    return {
        "image": "Sheet",
        "origin": "observed",
        "anchor": [100, 100],
        "pixels_per_unit": 100,
        "outline": outline,
    } | more


def codes(report):
    return {i["code"] for i in report["issues"]}


def overlaps(result):
    """How many pairs of objects lie so close that they may flicker."""
    assert result.ok, result.message
    return len(result.outputs["findings"]["z_fighting_risk"]["pairs"])


@pytest.mark.parametrize("by", ["object", "collection"])
def test_a_disabled_object_is_refused_by_name(native, by):
    obj = shape("cube", "Body")
    (obj if by == "object" else obj.users_collection[0]).hide_viewport = True
    try:
        bpy.context.view_layer.update()
        with pytest.raises(ValueError, match="Body"):
            native.gate(bpy.context, [obj])
        with pytest.raises(ValueError, match="Body"):
            target = {"origin": "observed", "outline": [[-1, -1], [1, -1], [0, 1]]}
            native.compare_views(bpy.context, [obj], {"front": target})
    finally:
        obj.users_collection[0].hide_viewport = False


def test_the_pictures_of_a_review_come_back_as_one_file(enabled):
    shape("cube", "Body", size=1)
    picture()
    result = step(
        "reference_review", objects=["Body"], views={"front": view(), "right": view(), "back": view()}
    )
    assert result.ok, result.message
    assert result.outputs["picture"].startswith(".mrelay/renders/")
    count = len(bpy.data.images)
    image = bpy.data.images.load(str(Path(enabled.project_root) / result.outputs["picture"]))
    assert count == 1  # the parts were removed again
    pixels = np.array(image.pixels).reshape(image.size[1], image.size[0], 4)
    columns = result.outputs["picture_columns"]
    rows = -(-3 // columns)
    for n in range(3):  # every place of the sheet holds a picture that is not blank
        tall, wide = image.size[1] // rows, image.size[0] // columns
        y, x = n // columns * tall, n % columns * wide
        assert np.ptp(pixels[::-1][y : y + tall, x : x + wide, :3]) > 0.3


def test_an_undone_edit_is_reported_as_failed():
    plane = shape("plane", "Sheet")
    before = plane.data.vertices[0].co[:]
    result = step(
        "center_mesh", target="Sheet", indices=[0], destination=[9, 9, 9]
    )  # must be closed, and is not
    assert not result.ok
    assert "没有生效" in result.message and "Sheet" in result.message
    assert plane.data.vertices[0].co[:] == before


def test_the_gate_says_in_words_that_it_did_not_pass():
    shape("cube", "Body")
    good = call("model.gate", names='["Body"]')
    assert good.ok and good.outputs["passed"] and good.message == "验收通过"
    bad = call("model.gate", names='["Body"]', limit_exclusive=12)
    assert bad.ok and not bad.outputs["passed"]
    assert "未通过" in bad.message and "12" in bad.message


def test_a_pass_after_half_a_search_says_so(monkeypatch):
    from mrelay.infheart.native.automation import surface_scan

    shape("cube", "Body")
    monkeypatch.setattr(surface_scan, "_MAX_NEIGHBOURS", 1)
    half = call("model.gate", names='["Body"]')
    assert (
        half.outputs["passed"]
        and half.outputs["surface_scan"] == "incomplete"
        and "只查了一部分" in half.message
    )


def test_a_large_model_can_be_checked_and_edited():
    big = shape("uv_sphere", "Big", segments=160, ring_count=90)  # 28,480 triangles
    assert not call("model.gate", names='["Big"]').outputs["passed"]
    result = call("model.gate", names='["Big"]', limit_exclusive=100_000)
    assert result.outputs["passed"] and result.outputs["surface_scan"] == "checked"
    top = max(big.data.vertices, key=lambda v: v.co.z).index
    moved = step("center_mesh", target="Big", indices=[top], destination=[0, 0, 1.01])
    assert moved.ok, moved.message
    assert bpy.data.objects["Big"].data.vertices[top].co.z == pytest.approx(1.01)
    through = step("center_mesh", target="Big", indices=[top], destination=[0, 0, -1.5])
    assert not through.ok and "self_crossing" in {i["code"] for i in through.outputs["issues"]}


def test_an_edit_may_not_take_a_model_over_the_budget(native):
    small = shape("cube", "Body")
    big = shape("uv_sphere", "Big", segments=160, ring_count=90)

    def grow(mesh):
        import bmesh

        bm = bmesh.new()
        bm.from_mesh(big.data)
        bm.to_mesh(mesh)
        bm.free()
        return {"kind": "grow"}

    report = native.edit_copy(bpy.context, small, grow, True, scope=[small])
    assert not report["passed"] and "budget" in codes(report)
    assert len(small.data.polygons) == 6


def test_a_mirrored_sheet_still_faces_the_same_way(native):
    low, high = shape("plane", "Low"), shape("plane", "High", (0.1, 0.1, 0.0005))
    bpy.context.view_layer.update()
    assert "z_fighting_risk" in codes(native.gate(bpy.context, [low, high]))
    high.scale.x = -1
    bpy.context.view_layer.update()
    assert "z_fighting_risk" in codes(native.gate(bpy.context, [low, high]))
    result = step("reference_review", objects=["Low", "High"], inspect_angles=[[30, 20]], preview=False)
    assert overlaps(result) == 1


def test_the_gap_between_sheets_follows_the_scene_unit():
    shape("plane", "Low"), shape("plane", "High", (0.1, 0.1, 0.05))
    bpy.context.scene.unit_settings.scale_length = 0.01  # half a millimetre apart
    result = step("reference_review", objects=["Low", "High"], inspect_angles=[[30, 20]], preview=False)
    assert overlaps(result) == 1


def test_eight_bit_pictures_keep_their_colours(native):
    def grey(image):
        shown = np.asarray(native.sample(image, (0, 0, 200, 200)), float)
        return shown.mean() / (255 if shown.max() > 1 else 1)

    assert grey(picture("Bytes", value=0.5)) == pytest.approx(0.5, abs=0.01)
    assert grey(picture("Floats", value=0.214, is_float=True)) == pytest.approx(0.5, abs=0.01)


def test_a_large_sheet_is_read_when_the_crop_is_small():
    shape("cube", "Body", size=1)
    picture(size=4200)
    small = {"front": view(crop=[40, 40, 160, 160])}
    assert step("reference_review", objects=["Body"], views=small).ok
    assert step("reference_review", layers={"body": {"objects": ["Body"], "views": small}}).ok
    whole = step("reference_review", objects=["Body"], views={"front": view(crop=[0, 0, 4200, 4200])})
    assert not whole.ok and "crop" in whole.message


@pytest.mark.parametrize("size", [2.0, 0.1])  # drawn one by one, and all together
def test_the_depth_map_holds_the_nearest_surface(native, size):
    rng = np.random.default_rng(5)
    tris = rng.uniform(-1, 1, (300, 1, 3)) + rng.uniform(-size, size, (300, 3, 3))
    pixels = 96
    column, row = np.meshgrid(np.arange(pixels) + 0.5, np.arange(pixels) + 0.5)
    across, up = column / pixels * 2 - 1, 1 - row / pixels * 2
    expected = np.full((pixels, pixels), -np.inf)
    for a, b, c in tris:  # seen from the front, along +Y
        t, s = np.linalg.solve(
            np.array([(b - a)[[0, 2]], (c - a)[[0, 2]]]).T,
            np.array([across - a[0], up - a[2]]).reshape(2, -1),
        ).reshape(2, pixels, pixels)
        inside = (t >= 0) & (s >= 0) & (s + t <= 1)
        near = -(a[1] + t * (b - a)[1] + s * (c - a)[1])
        expected[inside] = np.maximum(expected, near)[inside]
    depth = native.depth(tris, "front", (-1, -1, 1, 1), (pixels, pixels))
    assert np.array_equal(np.isfinite(depth), np.isfinite(expected))
    seen = np.isfinite(expected)
    assert np.allclose(depth[seen], expected[seen])


def test_views_are_compared_with_each_other_and_not_with_their_mean(native):
    def look(height):
        points = {"chin": [100, 100], "eye": [100, height], "ear": [120, 60]}
        return {"anchor": [100, 100], "pixels_per_unit": 10, "origin": "observed", "points": points}

    # Four pixels apart in height, which is only two from the mean.
    assert native.landmarks(bpy.context, {"front": look(60), "right": look(64)})["conflicts"] == ["eye"]


def test_one_bad_candidate_does_not_lose_the_others(native):
    truth = {"chin": [0, 0, 0], "eye": [1, 0, 2], "ear": [0, 1, 3], "top": [2, 2, 5]}
    views = {
        side: {
            "anchor": [0, 0],
            "pixels_per_unit": 10,
            "origin": "observed",
            "points": {k: [10 * p[axis], -10 * p[2]] for k, p in truth.items()},
        }
        for side, axis in (("front", 0), ("right", 1))
    }
    candidates = {
        "good": truth,
        "flipped": {k: [-c for c in p] for k, p in truth.items()},
        "point": {k: [0, 0, 0] for k in truth},
    }
    result = native.landmarks(bpy.context, views, candidates=candidates)
    assert [c["name"] for c in result["candidates"]] == ["good"]
    assert {c["name"] for c in result["rejected"]} == {"flipped", "point"}
    assert all(c["reason"] for c in result["rejected"])


def test_check_model_skips_empties(monkeypatch, tmp_path):
    shape("cube", "Body")
    bpy.ops.object.empty_add()
    report = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["check_model.py", "--", "--report", str(report)])
    monkeypatch.setattr(sys, "path", list(sys.path))
    runpy.run_path(str(REPO / "tools" / "check_model.py"), run_name="__main__")
    assert json.loads(report.read_text(encoding="utf-8"))["passed"]


def test_live_review_starts_the_program_that_ships(monkeypatch):
    spec = importlib.util.spec_from_file_location("live_review", REPO / "tools" / "live_review.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = SimpleNamespace(MCPServerProcess=lambda name, program, arguments: program)
    monkeypatch.setattr(module, "importlib", SimpleNamespace(import_module=lambda name: client))
    assert Path(module.attach(1)).is_file()
