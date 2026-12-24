"""Blender --background --factory-startup --python-exit-code 1 --python tests/test_usd.py"""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy

base = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'tools'))
import MRelay
from MRelay import usd_io

MRelay.register()
manual = not hasattr(bpy.types.WindowManager, "mrelay_usd")
if manual:
    usd_io.register()


def make_scene(scene):
    mesh = scene.objects["Cube"]
    mesh.name = "Tile"
    pivot = bpy.data.objects.new("Orbit", None)
    scene.collection.objects.link(pivot)
    mesh.parent = pivot
    mat = bpy.data.materials.new("Lagoon")
    if not mat.node_tree:
        mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.07, 0.65, 0.44, 1)
    mesh.data.materials.clear()
    mesh.data.materials.append(mat)
    scene.frame_start = 1
    scene.frame_end = 4
    mesh.location.x = 0
    mesh.keyframe_insert(data_path="location", frame=1)
    mesh.location.x = 3
    mesh.keyframe_insert(data_path="location", frame=4)
    scene.frame_set(2)
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    return mesh


def verify(scene):
    meshes = [o for o in scene.objects if o.type == "MESH"]
    assert len(meshes) == 1
    obj = meshes[0]
    assert len(obj.data.polygons) == 6
    assert obj.parent and "Orbit" in obj.parent.name, [(o.name, o.type) for o in scene.objects]
    assert scene.camera and scene.camera.type == "CAMERA"
    assert any(o.type == "LIGHT" for o in scene.objects)
    assert obj.active_material and "Lagoon" in obj.active_material.name
    shader = next(n for n in obj.active_material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    assert abs(shader.inputs["Base Color"].default_value[1] - 0.65) < 0.01
    assert (scene.frame_start, scene.frame_end) == (1, 4)
    scene.frame_set(1)
    start = obj.matrix_world.translation.copy()
    scene.frame_set(4)
    delta = (obj.matrix_world.translation - start).length
    assert abs(delta - 3) < 1e-4, delta


try:
    with TemporaryDirectory(dir=base / "tests") as tmp:
        wm = bpy.context.window_manager
        wm.mrelay.root = tmp
        source = bpy.context.scene
        tile = make_scene(source)
        before = set(source.objects)
        for fmt in usd_io.FORMATS:
            directory = Path(tmp) / fmt
            path = usd_io.export_usd(bpy.context, directory=directory, fmt=fmt, animation=True)
            assert path == directory / ("Scene." + fmt)
            assert source.frame_current == 2
            meta = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
            check = meta["validation"]
            assert check["animated_attributes"] and check["prim_types"]["Material"] >= 1
            assert check["prim_types"]["Camera"] == 1
            assert check["prim_types"]["Mesh"] == 1
            assert any(item["sha256"] == sha256(path.read_bytes()).hexdigest() for item in meta["files"])
            try:
                usd_io.export_usd(bpy.context, directory=directory)
            except FileExistsError:
                pass
            else:
                raise AssertionError("no-clobber failed")
            scene = usd_io.import_usd(bpy.context, path)
            assert bpy.context.scene == scene and source != scene
            verify(scene)
            bpy.context.window.scene = source
            assert set(source.objects) == before
            print("USD_ROUNDTRIP", fmt, check)
        bpy.ops.object.select_all(action="DESELECT")
        tile.select_set(True)
        wm.mrelay_usd.fmt = "usda"
        wm.mrelay_usd.materials = False
        assert bpy.ops.mrelay.usd(action="SELECTION") == {"FINISHED"}
        selected = usd_io.inspect_usd(wm.mrelay_usd.source)
        assert "Camera" not in selected["prim_types"] and "Material" not in selected["prim_types"]
        assert selected["prim_types"]["Mesh"] == 1
        assert bpy.ops.mrelay.usd(action="IMPORT") == {"FINISHED"}
        assert not bpy.context.scene.camera
        bpy.context.window.scene = source
        library = bpy.data.collections.new("InstancedFurniture")
        library.objects.link(tile)
        for x in (5, 10):
            instance = bpy.data.objects.new("GroupedTile", None)
            instance.instance_type = "COLLECTION"
            instance.instance_collection = library
            instance.location.x = x
            source.collection.objects.link(instance)
        for enabled in (True, False):
            result = usd_io.export_usd(bpy.context, cameras=False, lights=False, instances=enabled)
            actual = usd_io.inspect_usd(result)
            assert "Camera" not in actual["prim_types"]
            assert not any(t.endswith("Light") for t in actual["prim_types"])
            if enabled:
                assert actual["instances"] >= 2 and actual["prototype_types"]["Mesh"] >= 1
            else:
                assert actual["instances"] == 0 and actual["prim_types"]["Mesh"] == 3
        print("MRELAY_USD_OK")
finally:
    if manual:
        usd_io.unregister()
    MRelay.unregister()
