"""Bumps taken out of hair, normals that ignore the thin rim, and `groom.sight`."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_hood  # noqa: E402
import test_groom_relief  # noqa: E402
from test_groom_author import call, ok  # noqa: E402

empty, head, folder = test_groom_hood.empty, test_groom_hood.head, test_groom_hood.folder
front, sheet = test_groom_relief.front, test_groom_relief.sheet


def bent(noise=0.0):
    x, t = np.meshgrid(np.linspace(-0.3, 0.3, 7), np.linspace(0, 1.5, 21), indexing="ij")
    p = np.stack([x, -np.sin(t), np.cos(t)], -1).reshape(-1, 3)
    return p + np.random.default_rng(3).normal(0, noise, p.shape), [np.arange(147).reshape(7, 21)]


def test_noise_goes_and_the_bend_stays():
    from mrelay.character.groom import even

    clean, lines = bent()
    rough, _ = bent(0.004)
    runs = even._runs(lines)
    ends = [*lines[0][:, 0], *lines[0][:, -1]]
    out = even.even(rough, runs, 3.0, ends, 0.02)
    assert even.bumps(out, runs)[1] < even.bumps(rough, runs)[1] / 2
    assert np.linalg.norm(out - clean, axis=1).mean() < np.linalg.norm(rough - clean, axis=1).mean()
    assert np.linalg.norm(out - rough, axis=1).max() <= 0.02 + 1e-9
    assert np.linalg.norm(out - rough, axis=1)[ends].max() == 0


def test_a_clean_bend_is_left_alone():
    from mrelay.character.groom import even

    clean, lines = bent()
    out = even.even(clean, even._runs(lines), 3.0)
    assert np.linalg.norm(out - clean, axis=1).max() < 2e-3


def test_the_broad_side_decides_the_normal():
    from mrelay.character.groom import even

    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    obj.scale = (1, 1, 0.02)
    bpy.ops.object.transform_apply(scale=True)
    obj.data.polygons.foreach_set("use_smooth", [True] * 6)
    before = min(abs(n.vector.z) for n in obj.data.corner_normals)
    even.shade(obj.data)
    after = min(abs(n.vector.z) for n in obj.data.corner_normals)
    assert before < 0.6 and after > 0.99
    bpy.data.objects.remove(obj)


def test_finish_evens_what_it_makes_denser(head, folder):
    ok("groom.hood", locks=json.dumps(test_groom_hood.drawn(folder)), look=False)
    ok("groom.cut", into=json.dumps({"后中": 2}), look=False)
    said = ok("groom.finish", denser=1, look=False)
    assert "理顺" in said.message
    said = ok("groom.finish", thick=0.05, look=False)
    assert "理顺" not in said.message


def test_what_lies_on_what(front):
    sheet("里", 1.5)
    sheet("外", 1.6)
    out = ok("groom.sight", view="front", points="[[500, 500], [500, 540]]", every=20).outputs
    assert len(out["places"]) == 3
    stack = out["places"][0]["stack"]
    assert [s["object"] for s in stack[:2]] == ["外", "里"]
    assert stack[1]["behind"] == pytest.approx(0.1, abs=0.02)
    assert not call("groom.sight", view="nowhere", points="[[1, 1]]").ok


def test_every_operator_of_the_stack_works_on_a_hood_and_comes_off_again(head, folder):
    from mrelay.character.groom import live, operators, store

    def points():
        return store.world(live.hair(bpy.context.scene)[0])[0]

    ok("groom.hood", locks=json.dumps(test_groom_hood.drawn(folder)), look=False)
    ok("groom.cut", into=json.dumps({"后中": 2}), look=False)
    ok("groom.finish", denser=1, look=False)
    was = points()
    for op in operators.OPS.values():
        step = ok("groom.add", tool=op["id"]).outputs["index"]
        now = points()
        assert now.shape == was.shape and np.isfinite(now).all(), op["id"]
        if op["id"] != "SYMMETRY":  # the drawn hood is the same on both sides already
            assert np.abs(now - was).max() > 1e-4, op["id"]
        ok("groom.remove", index=step)
        assert np.allclose(points(), was, atol=1e-5), op["id"]
