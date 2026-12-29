import bpy
import numpy as np
import pytest

dna = pytest.importorskip("dna")
pytest.importorskip("riglogic")


@pytest.fixture
def run(tmp_path):
    from mrelay.core.ops import REGISTRY

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    return lambda op, **args: REGISTRY.invoke(op, args, bpy.context, actor="human", log_path=tmp_path / "log")


def test_bound_doll_goes_through_epics_dna_and_riglogic(run, tmp_path, monkeypatch):
    from mrelay.blender import prefs
    from mrelay.character import dna_ops

    monkeypatch.setattr(prefs, "session_root", tmp_path)
    assert run("recipe.build", name="doll_dress").ok
    assert run("character.rig", label="doll_dress").ok
    wrote = run("character.dna_export", label="doll_dress", path="doll.dna")
    assert wrote.ok, wrote.message
    assert not wrote.outputs["nonstandard"]
    read = run("character.dna_read", path="doll.dna", controls='{"eyeBlinkL": 1, "jawOpen": 0.5}')
    assert read.ok, read.message
    assert read.outputs["shapes"] == {"eyeBlinkL": 1.0, "jawOpen": 0.5}
    assert {"root", "pelvis", "spine_05", "hand_l", "ball_r"} <= set(read.outputs["joints"])

    # Read back with Epic's reader: joints where Blender has them, weights add up, a left blink stays left.
    file = dna_ops._open(dna, tmp_path / "doll.dna")
    names = read.outputs["joints"]
    world = []
    for i in range(len(names)):
        up = file.getJointParentIndex(i)
        world.append(np.array(file.getNeutralJointTranslation(i)) + (world[up] if up != i else 0))
    rig = bpy.data.objects["doll_dress.Doll.Rig"]
    at = (rig.matrix_world @ rig.data.bones["hand_l"].head_local) * 100
    assert np.allclose(world[names.index("hand_l")], (at.x, at.z, -at.y), atol=1e-3)
    assert world[names.index("hand_l")][0] > 0
    head = read.outputs["meshes"].index("Doll.Head_lod0_mesh")
    for i in range(0, file.getVertexPositionCount(head), 97):
        assert abs(sum(file.getSkinWeightsValues(head, i)) - 1) < 1e-5
    left = read.outputs["channels"].index("eyeBlinkL")
    target = next(
        t
        for t in range(file.getBlendShapeTargetCount(head))
        if file.getBlendShapeChannelIndex(head, t) == left
    )
    xs = np.array(file.getVertexPositionXs(head))[list(file.getBlendShapeTargetVertexIndices(head, target))]
    assert len(xs) and xs.min() > -1e-4


def test_old_names_still_pose_and_old_rig_is_refused(run, tmp_path, monkeypatch):
    from mrelay.blender import prefs

    monkeypatch.setattr(prefs, "session_root", tmp_path)
    for item in list(bpy.data.objects):
        bpy.data.objects.remove(item)
    assert run("recipe.build", name="doll_dress").ok
    assert run("character.rig", label="doll_dress", names="doll").ok
    refused = run("character.dna_export", label="doll_dress", path="old.dna")
    assert not refused.ok and not (tmp_path / "old.dna").exists()


def test_dna_of_a_posed_character_away_from_the_origin(run, tmp_path, monkeypatch):
    from mrelay.blender import prefs

    monkeypatch.setattr(prefs, "session_root", tmp_path)
    assert run("recipe.build", name="doll_dress").ok
    assert run("character.rig", label="doll_dress").ok
    assert run("character.dna_export", label="doll_dress", path="a.dna").ok
    root = bpy.data.objects["doll_dress.Doll.Rig"]
    while root.parent:
        root = root.parent
    root.location.x += 5
    assert run("character.pose", label="doll_dress", turns='{"head": [0, 0, 40]}').ok
    assert run("character.dna_export", label="doll_dress", path="b.dna").ok
    files = [dna_file(tmp_path / n) for n in ("a.dna", "b.dna")]
    assert files[0].getRawControlCount() == files[1].getRawControlCount() == 3
    for mesh in range(files[0].getMeshCount()):
        for axis in "XYZ":
            a, b = (np.array(getattr(f, f"getVertexPosition{axis}s")(mesh)) for f in files)
            assert np.allclose(a, b, atol=1e-2), files[0].getMeshName(mesh)


def dna_file(path):
    from mrelay.character import dna_ops

    return dna_ops._open(dna, path)
