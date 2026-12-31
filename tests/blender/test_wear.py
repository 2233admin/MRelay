"""`character.wear` measures, grades, opens the arms and calls the tailor, which is stood in for here."""

import json

import pytest

bpy = pytest.importorskip("bpy")

import test_body  # noqa: E402

from mrelay.character import wear_ops  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.tailor import dress  # noqa: E402

empty, folder, doll = test_body.empty, test_body.folder, test_body.doll


def wear(pattern):
    values = {
        "name": "frock",
        "body": "Base",
        "pattern": json.dumps(pattern),
        "detail": 1.3,
        "strengthen": 2.0,
    }
    return REGISTRY.invoke("character.wear", values, bpy.context, actor="human")


@pytest.fixture
def tailor(doll, folder, monkeypatch):
    """A tailor whose sleeves only fit when the arms stand 60 degrees out; keeps what it was asked for."""
    asked, cleared, real = [], [], wear_ops._called

    def called(ctx, op, **v):
        if op != "tailor.dress":
            return real(ctx, op, **v)
        body = bpy.data.objects[v["body"]]
        asked.append(
            (v, wear_ops._off_axis(dress.world(body), json.loads(v["pattern"])["size"]["waist height"]))
        )
        path = folder / "dressed.blend"
        fits = v["body"].endswith(".60")
        return fits, "ok" if fits else "crossing", {"path": str(path), "start": {}}

    monkeypatch.setattr(wear_ops, "_called", called)
    monkeypatch.setattr(dress, "api", lambda: type("S", (), {"clear": lambda s: cleared.append(1)})())
    return asked, cleared


def pattern(size):
    return {"size": size, "pieces": {}, "seams": [], "cloths": {}}


def size(doll):
    got = REGISTRY.invoke("tailor.measure", {"body": "Base"}, bpy.context, actor="human")
    assert got.ok, got.message
    return got.outputs["size"]


def test_the_arms_open_until_it_fits_and_failed_tries_are_cleared_away(doll, tailor, monkeypatch):
    monkeypatch.setattr(wear_ops.graded, "graded", lambda told, now: {**told, "size": now})
    bpy.data.objects["Base"].location.y = -0.07  # stands off the line a pattern is laid round
    bpy.context.view_layer.update()
    asked, cleared = tailor
    got = wear(pattern(size(doll)))
    assert got.ok, got.message
    assert got.outputs["arms"] == 60 and len(asked) == len(cleared) + 1 > 1
    assert all(abs(off) < 0.002 for _, off in asked)
    assert [o.name for o in bpy.data.objects if o.name.startswith("Base")] == ["Base", got.outputs["body"]]


def test_a_body_that_ends_in_an_open_neck_is_measured_with_a_stand_in(doll, tailor, monkeypatch):
    whole, seen = size(doll), []
    behead("Base")
    top = max(v.co.z for v in bpy.data.objects["Base"].data.vertices)
    dressed = wear_ops._called

    def called(ctx, op, **v):
        if op == "tailor.measure":
            seen.append(max(q.co.z for q in bpy.data.objects[v["body"]].data.vertices))
            return True, "", {"size": whole}
        return dressed(ctx, op, **v)

    monkeypatch.setattr(wear_ops, "_called", called)
    monkeypatch.setattr(wear_ops.graded, "graded", lambda told, now: {**told, "size": now})
    got = wear(pattern({}))
    assert got.ok and got.outputs["stand_in_head"], got.message
    assert all(1.1 * top < z < 1.25 * top for z in seen)


def behead(name):
    """Take the head off, leave the neck open, and cut every face in three-cornered ones, as in a game."""
    import bmesh

    obj = bpy.data.objects[name]
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    told = REGISTRY.invoke("character.body_gauge", {"object": name}, bpy.context, actor="human")
    cut = 1.04 * told.outputs["joints"]["neck"][2]
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > cut], context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()
