import bpy
import pytest


@pytest.fixture
def run(tmp_path, monkeypatch):
    from mrelay.blender import prefs
    from mrelay.core.ops import REGISTRY

    monkeypatch.setattr(prefs, "session_root", tmp_path)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    return lambda op, **args: REGISTRY.invoke(op, args, bpy.context, actor="human", log_path=tmp_path / "log")


def test_standard_is_the_same_at_any_size_and_sees_a_hole(run):
    run("character.base", height=6.84)
    first = run("character.standard")
    assert first.ok, first.message
    assert set(run("character.standard", level="game").outputs["short"]) <= set(first.outputs["short"])
    body = bpy.data.objects["Doll.Body"]
    for v in body.data.vertices:
        v.co *= 0.25
    again = run("character.standard")
    assert again.outputs["short"] == first.outputs["short"]
    assert "破口和坏边" not in first.outputs["short"]
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(body.data)
    bmesh.ops.delete(bm, geom=[next(iter(bm.faces))], context="FACES_ONLY")
    bm.to_mesh(body.data)
    assert "破口和坏边" in run("character.standard").outputs["short"]


def test_library_lists_and_loads_local_files(run, tmp_path):
    assert run("character.library").outputs["assets"] == []
    (tmp_path / "references").mkdir()
    mesh = bpy.data.meshes.new("sleeve")
    obj = bpy.data.objects.new("sleeve", mesh)
    bpy.data.libraries.write(str(tmp_path / "references" / "coat.blend"), {obj})
    bpy.data.objects.remove(obj)
    (tmp_path / "references" / "coats").mkdir()
    (tmp_path / "references" / "coat.blend").rename(tmp_path / "references" / "coats" / "coat.blend")
    assert run("character.library").outputs["assets"] == ["coat"]
    assert run("character.library", name="coat").outputs["objects"] == ["sleeve"]
    assert not run("character.library", name="../coat").ok
