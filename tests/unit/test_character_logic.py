import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from mrelay.character import hair

sys.path.insert(0, str(Path(__file__).parents[2] / "research" / "q-face"))
import hair as guides


def _sheets():
    for name, spec in guides.pieces().items():
        for i, panel in enumerate(spec.get("panels", [])):
            yield pytest.param(panel, id=f"{name}.{i}")


def _sheet(panel):
    if "groups" in panel:
        how = {k: panel[k] for k in ("deep", "shallow", "uneven", "flick", "lean", "seed") if k in panel}
        tips, splits = hair.rhythm(panel["groups"], **how)
    else:
        tips, splits = panel["tips"], panel["splits"]
    return hair.panel(panel["guides"], tips, splits)


@pytest.mark.parametrize("panel", list(_sheets()))
def test_piece_is_one_closed_quad_mesh(panel):
    if panel.get("whole"):
        clumps = 1
        verts, faces, creases, measured, _ = hair.plate(panel["guides"], center=guides.CENTER)
    else:
        sheet = _sheet(panel)
        clumps = len(sheet["clumps"])
        verts, faces, creases, measured, _ = hair.piece(
            sheet["lines"], sheet["clumps"], center=guides.CENTER, seams=sheet["seams"]
        )
    assert all(len(set(f)) == 4 for f in faces)
    directed = Counter((f[k], f[(k + 1) % 4]) for f in faces for k in range(4))
    assert set(directed.values()) == {1}
    assert all((b, a) in directed for a, b in directed)
    assert set(creases) <= {tuple(sorted(e)) for e in directed}
    link = {}
    for f in faces:
        for i in f:
            link.setdefault(i, set()).update(f)
    seen, todo = set(), [0]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo.extend(link[i] - seen)
    assert len(seen) == len(verts)
    assert measured["clumps"] == clumps
    assert np.isfinite(verts).all()


def test_neighbours_share_the_line_down_to_the_notch():
    sheet = _sheet(guides.pieces()["Hair.Front"]["panels"][2])
    edges, split = hair.outlines(sheet["lines"], sheet["clumps"], 16)
    for i in range(len(edges) - 1):
        r = split[i + 1]
        np.testing.assert_allclose(edges[i][1][: r + 1], edges[i + 1][0][: r + 1])
        assert np.linalg.norm(edges[i][1][r + 2] - edges[i + 1][0][r + 2]) > 1e-3


@pytest.mark.parametrize("lines", [[], [[[0, 0, 1], [0, 0, 0]]], [[[0, 0, 1]], [[1, 0, 1], [1, 0, 0]]]])
def test_bad_lines_are_explained(lines):
    with pytest.raises(ValueError, match="边线"):
        hair.piece(lines, [{"tip": [0, 0, -1]}], center=(0, 0, 0))


@pytest.mark.parametrize(
    "shape",
    [
        {},
        {"folds": 12, "wave": [0, 0.1, 0.2]},
        {"start": 20, "end": 160, "hem": [[20, 0.4], [90, 1], [160, 0.4]]},
    ],
)
def test_garments_are_closed_quads(shape):
    from mrelay.character import garment

    points = [[0, 0, 2], [0, 0, 1], [0, 0, 0]]
    verts, faces, creases, outer, flow = garment.loft(points, [[0.5, 0.4], [1, 0.8], [1.5, 1.2]], **shape)
    directed = Counter((f[k], f[(k + 1) % 4]) for f in faces for k in range(4))
    assert set(directed.values()) == {1} and all((b, a) in directed for a, b in directed)
    assert len(flow) == len(verts) and 0 < outer < len(faces)
    assert set(creases) <= {tuple(sorted(e)) for e in directed}
