import json
from pathlib import Path

import bpy
import numpy as np
import pytest


@pytest.fixture
def run(tmp_path, monkeypatch):
    from mrelay.blender import prefs
    from mrelay.core.ops import REGISTRY

    monkeypatch.setattr(prefs, "session_root", tmp_path)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    return lambda op, **args: REGISTRY.invoke(op, args, bpy.context, actor="human", log_path=tmp_path / "log")


@pytest.mark.parametrize("kind", ["fbx", "glb", "usdc"])
def test_bound_character_survives_the_trip(run, kind):
    assert run("recipe.build", name="doll_dress").ok
    assert run("character.rig", label="doll_dress").ok
    before = sorted(o.name for o in bpy.data.objects), len(bpy.data.meshes), len(bpy.data.scenes)
    rig = bpy.data.objects["doll_dress.Doll.Rig"]
    hand = np.array(rig.matrix_world @ rig.data.bones["hand_l"].head_local)
    made = run("character.deliver", label="doll_dress", format=kind)
    assert made.ok, made.message
    assert (sorted(o.name for o in bpy.data.objects), len(bpy.data.meshes), len(bpy.data.scenes)) == before
    assert made.outputs["shapes"] == ["eyeBlinkL", "eyeBlinkR", "jawOpen"]
    path = Path(made.outputs["path"])
    assert json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))["joints"] == 26

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    load = {"fbx": bpy.ops.import_scene.fbx, "glb": bpy.ops.import_scene.gltf, "usdc": bpy.ops.wm.usd_import}
    load[kind](filepath=str(path))
    (back,) = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert {"root", "pelvis", "spine_05", "hand_l", "ball_r"} <= {b.name for b in back.data.bones}
    assert np.allclose(np.array(back.matrix_world @ back.data.bones["hand_l"].head_local), hand, atol=1e-3)
    skinned = [o for o in bpy.data.objects if any(m.type == "ARMATURE" for m in o.modifiers)]
    assert len(skinned) == made.outputs["meshes"]
    keys = [k for o in skinned if o.data.shape_keys for k in o.data.shape_keys.key_blocks[1:]]
    assert all(k.value == 0 for k in keys)
    shapes = {k.name for k in keys}
    if "没有 USD 库" in made.message:  # the bpy module has no pxr; Blender itself has
        shapes = {name.rstrip("0123456789") for name in shapes}
    assert shapes == {"eyeBlinkL", "eyeBlinkR", "jawOpen"}


def test_a_posed_character_away_from_the_origin_is_delivered_at_rest(run):
    assert run("recipe.build", name="doll_dress").ok
    assert run("character.rig", label="doll_dress", names="doll").ok  # these rigs still hang parts on bones
    first = _loaded(run)
    root = bpy.data.objects["doll_dress.Doll.Rig"]
    while root.parent:
        root = root.parent
    root.location.x += 5
    root.rotation_euler.z += 0.5
    assert run("character.pose", label="doll_dress", turns='{"head": [0, 0, 40], "hips": [20, 0, 0]}').ok
    second = _loaded(run)
    assert first.keys() == second.keys()
    for name in first:
        assert np.allclose(first[name], second[name], atol=1e-4), name


def _loaded(run):
    """Points of every mesh and shape key in a delivered file, by name."""
    made = run("character.deliver", label="doll_dress", format="fbx")
    assert made.ok, made.message
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=made.outputs["path"])
    new = [o for o in bpy.data.objects if o not in before]
    out = {}
    for obj in new:
        if obj.type != "MESH":
            continue
        name = made.outputs["file"] + obj.name.split(".0")[0]
        out[name] = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
        for key in obj.data.shape_keys.key_blocks[1:] if obj.data.shape_keys else []:
            out[f"{name}:{key.name}"] = np.array([obj.matrix_world @ p.co for p in key.data])
    for obj in new:
        bpy.data.objects.remove(obj)
    return out
