"""Locks read off the drawing become closed meshes where they were read; the drawing is held against them."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from test_groom_author import call, ok  # noqa: E402
from test_groom_views import SIZE, calibrated  # noqa: E402

empty, head, folder = test_groom_author.empty, test_groom_author.head, test_groom_views.folder


def plan(**more):
    from mrelay.character.groom import author, views

    calibrated(folder_now[0])
    seen, _ = views.load(bpy.context.scene[author.VIEWS])
    f, s = seen["front"], seen["right"]
    t = np.linspace(0, 1, 5)
    points = np.stack(
        [
            f.x + SIZE * (0.5 + t),
            s.x - SIZE * (3 + t),
            f.y - SIZE * (3 - 5 * t),
            SIZE * (1 - 0.95 * t),
            SIZE * (0.5 - 0.45 * t),
        ],
        1,
    )
    return {"name": "试", "locks": {"刘海": {"points": points.tolist(), **more}}}


folder_now = [None]


def test_locks_become_closed_meshes(empty, head, folder):
    folder_now[0] = folder
    told = plan(mirror=True)
    made = ok("groom.strands", plan=json.dumps(told))
    assert made.outputs["locks"] == 2
    one, two = (bpy.data.objects[f"Hair.试.刘海{q}"] for q in ("", ".对称"))
    for obj in (one, two):
        mesh = obj.data
        assert len(mesh.vertices) - len(mesh.edges) + len(mesh.polygons) == 2
        assert sum(p.area * p.center.dot(p.normal) for p in mesh.polygons) > 0  # faces look outwards
    a, b = (np.array([v.co for v in o.data.vertices]) for o in (one, two))
    skull = bpy.context.scene.mrelay_groom.head
    middle = np.mean([(skull.matrix_world @ v.co).x for v in skull.data.vertices])
    assert np.isclose((a[:, 0].mean() + b[:, 0].mean()) / 2, middle, atol=0.02)
    ok("groom.strands", plan=json.dumps(told))
    assert sum(o.name.startswith("Hair.试.") for o in bpy.data.objects) == 2


def test_a_plan_that_cannot_be_read_says_which_lock(empty, head, folder):
    folder_now[0] = folder
    told = plan()
    told["locks"]["刘海"]["points"] = [[1, 2, 3]]
    result = call("groom.strands", plan=json.dumps(told))
    assert not result.ok and "刘海" in result.message
