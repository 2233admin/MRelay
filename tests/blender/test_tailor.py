import json
from pathlib import Path

import bpy
import numpy as np
import pytest

STRIP = {"kind": "strip", "long": 0.4, "high": 0.1}


def op(which, /, **values):
    from mrelay.core.ops import REGISTRY

    found = REGISTRY.get(which)
    return found.run(bpy.context, found.validate(values))


def test_a_sheet_is_written_to_the_project():
    got = op("tailor.sheet", name="belt", pattern=json.dumps({"pieces": {"A": {"shape": STRIP}}}))
    assert got.ok and Path(got.outputs["path"]).read_text(encoding="utf-8").startswith("<svg")


@pytest.mark.parametrize("wrong", ["{", '{"pieces": {}}', '{"pieces": {"A": {}}}', "missing.json"])
def test_a_wrong_pattern_says_so(wrong):
    with pytest.raises(ValueError):
        op("tailor.sheet", name="belt", pattern=wrong)


def test_without_the_solver_add_on_it_says_what_to_install():
    from mrelay.tailor import dress

    try:
        dress.api()
    except ValueError as error:
        assert "ppf-contact-solver" in str(error)
        with pytest.raises(ValueError, match="ppf-contact-solver"):
            op("tailor.dress", name="belt", pattern=json.dumps({"pieces": {"A": {"shape": STRIP}}}))


def test_solving_needs_a_dressed_figure():
    with pytest.raises(ValueError, match=r"tailor\.dress"):
        op("tailor.solve", name="nothing", solver="C:/nowhere")


def grid(name, turn):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=1)
    obj = bpy.context.object
    obj.name = name
    turned = np.array([v.co for v in obj.data.vertices]) + 0.003
    if turn:
        turned = turned[:, [0, 2, 1]]
    for v, p in zip(obj.data.vertices, turned, strict=True):
        v.co = p
    obj.data.update()
    return obj


def test_two_sheets_through_each_other_are_found_and_parallel_ones_are_not():
    flat, upright = grid("Flat", False), grid("Upright", True)
    upright.location = (0, 0.02, 0.02)  # off the rows of the other grid
    bpy.context.view_layer.update()
    got = op("tailor.check", objects="Flat,Upright")
    assert not got.ok and got.outputs["away_from_seams"] > 0
    upright.data = flat.data.copy()
    upright.location.z = 0.1
    bpy.context.view_layer.update()
    assert op("tailor.check", objects="Flat,Upright").outputs["total"] == 0


def test_a_piece_is_cut_into_even_triangles_with_its_edges_and_lines():
    from mrelay.tailor import cut, pattern

    line = [("pinch", pattern.bezier([[0, 0], [0, 0.1]]))]
    uv, tri, runs = cut.mesh(pattern.strip(0.4, 0.1, 0.5), line, 0.013)
    corner = uv[tri]
    a, b = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
    area = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    assert (area > 0).all() and abs(area.sum() - 0.045) < 1e-6
    sides = np.linalg.norm(corner - np.roll(corner, 1, axis=1), axis=2)
    assert sides.max() < 0.025 and sides.min() > 0.004
    np.testing.assert_allclose(uv[runs["pinch"]][:, 0], 0, atol=1e-6)
    np.testing.assert_allclose(uv[runs["top"]][[0, -1]], [[0.25, 0.1], [-0.25, 0.1]], atol=1e-6)
