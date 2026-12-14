"""Delivery operations under Blender's bpy wheel: `/home/claude/bpyenv/bin/python -m pytest tests/blender`."""

import importlib.util
import json
import struct
import sys
from hashlib import sha256
from pathlib import Path

import pytest

bpy = pytest.importorskip("bpy")
import addon_utils  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HAS_PXR = importlib.util.find_spec("pxr") is not None
needs_pxr = pytest.mark.skipif(not HAS_PXR, reason="USD inspection needs the pxr module")


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    sys.path.insert(0, str(REPO / "src"))
    assert addon_utils.enable("mrelay", default_set=True, handle_error=None) is not None
    prefs = bpy.context.preferences.addons["mrelay"].preferences
    root = tmp_path_factory.mktemp("project").resolve()
    prefs.project_root = str(root)
    yield root
    addon_utils.disable("mrelay")


def run(op, params, root, actor="agent"):
    from mrelay.core.ops import REGISTRY

    return REGISTRY.invoke(
        op,
        params,
        bpy.context,
        actor=actor,
        log_path=root / ".mrelay" / "runs.jsonl",
        project_root=root,
    )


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


def verify_imported(scene):
    meshes = [o for o in scene.objects if o.type == "MESH"]
    assert len(meshes) == 1
    obj = meshes[0]
    assert len(obj.data.polygons) == 6
    assert obj.parent and "Orbit" in obj.parent.name
    assert scene.camera and scene.camera.type == "CAMERA"
    assert any(o.type == "LIGHT" for o in scene.objects)
    assert obj.active_material and "Lagoon" in obj.active_material.name
    shader = next(n for n in obj.active_material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    assert abs(shader.inputs["Base Color"].default_value[1] - 0.65) < 0.01
    assert (scene.frame_start, scene.frame_end) == (1, 4)
    scene.frame_set(1)
    start = obj.matrix_world.translation.copy()
    scene.frame_set(4)
    assert abs((obj.matrix_world.translation - start).length - 3) < 1e-4


@needs_pxr
def test_usd_export_manifest_roundtrip_and_import(project):
    source = bpy.context.scene
    make_scene(source)
    before = set(source.objects)
    for fmt in ("usd", "usda", "usdc", "usdz"):
        directory = project / "usd" / fmt
        result = run(
            "delivery.usd_export", {"format": fmt, "animation": True, "directory": str(directory)}, project
        )
        assert result.ok, result.message
        path = Path(result.outputs["path"])
        assert path == directory / ("Scene." + fmt)
        assert source.frame_current == 2
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
        check = manifest["validation"]
        assert check["animated_attributes"] and check["prim_types"]["Mesh"] == 1
        assert any(item["sha256"] == sha256(path.read_bytes()).hexdigest() for item in manifest["files"])
        again = run("delivery.usd_export", {"format": fmt, "directory": str(directory)}, project)
        assert not again.ok
        imported = run("delivery.usd_import", {"path": str(path)}, project)
        assert imported.ok, imported.message
        scene = bpy.data.scenes[imported.outputs["scene"]]
        verify_imported(scene)
        bpy.context.window.scene = source
        assert set(source.objects) == before


@needs_pxr
def test_usd_selection_and_instances(project):
    source = bpy.context.scene
    tile = source.objects["Tile"]
    bpy.ops.object.select_all(action="DESELECT")
    tile.select_set(True)
    result = run("delivery.usd_export", {"format": "usda", "materials": False, "selection": True}, project)
    assert result.ok, result.message
    described = run("delivery.usd_describe", {"path": result.outputs["path"]}, project)
    assert described.ok
    library = bpy.data.collections.new("InstancedFurniture")
    library.objects.link(tile)
    for x in (5, 10):
        instance = bpy.data.objects.new("GroupedTile", None)
        instance.instance_type = "COLLECTION"
        instance.instance_collection = library
        instance.location.x = x
        source.collection.objects.link(instance)
    for enabled in (True, False):
        out = run(
            "delivery.usd_export",
            {"cameras": False, "lights": False, "instances": enabled, "format": "usdc"},
            project,
        )
        assert out.ok, out.message
        actual = out.outputs["prim_types"]
        assert "Camera" not in actual
        assert not any(t.endswith("Light") for t in actual)
        if enabled:
            assert actual.get("Mesh", 0) >= 1
        else:
            assert actual["Mesh"] == 3


@pytest.mark.skipif(not HAS_PXR, reason="composition needs pxr")
def test_composition_reference_payload_and_variant(project):
    from pxr import Usd, UsdGeom

    source_dir = project / "assets"
    source_dir.mkdir(exist_ok=True)
    for n, geo in [("A", UsdGeom.Cube), ("B", UsdGeom.Sphere)]:
        stage = Usd.Stage.CreateNew(str(source_dir / (n + ".usda")))
        stage.SetDefaultPrim(geo.Define(stage, "/Part").GetPrim())
        stage.GetRootLayer().Save()
    for kind in ("REFERENCE", "PAYLOAD", "VARIANT"):
        result = run(
            "delivery.usd_compose",
            {"source": str(source_dir / "A.usda"), "second": str(source_dir / "B.usda"), "kind": kind},
            project,
        )
        assert result.ok, result.message
        shot = Path(result.outputs["path"])
        stage = Usd.Stage.Open(str(shot))
        assert not stage.GetCompositionErrors()
        if kind == "VARIANT":
            assert stage.GetPrimAtPath("/World/Asset").GetTypeName() == "Cube"
            switched = run("delivery.usd_variant", {"shot": str(shot), "variant": "B"}, project)
            assert switched.ok, switched.message
            stage = Usd.Stage.Open(str(shot))
            assert stage.GetPrimAtPath("/World/Asset").GetTypeName() == "Sphere"
        else:
            assert stage.GetPrimAtPath("/World/Asset_2").GetTypeName() == "Sphere"
        del stage


def test_variant_refuses_files_outside_project(project, tmp_path):
    outside = tmp_path / "Shot.usda"
    outside.write_text("#usda 1.0\n", encoding="utf8")
    result = run("delivery.usd_variant", {"shot": str(outside), "variant": "A"}, project)
    assert not result.ok
    assert "outside the project folder" in result.message


def test_export_refuses_directory_outside_project(project, tmp_path):
    result = run("delivery.usd_export", {"format": "usda", "directory": str(tmp_path / "elsewhere")}, project)
    assert not result.ok and "outside the project folder" in result.message


def psd_layers(path: Path) -> list[str]:
    data = path.read_bytes()
    assert data.startswith(b"8BPS")
    assert struct.unpack_from(">h", data, 42)[0] < 0
    names = []
    pos = 44
    count = abs(struct.unpack_from(">h", data, 42)[0])
    for _ in range(count):
        *_, nch = struct.unpack_from(">iiiiH", data, pos)
        pos += 18 + 6 * nch + 8
        (extra_len,) = struct.unpack_from(">I", data, pos + 4)
        pos += 8
        extra = data[pos : pos + extra_len]
        idx = extra.index(b"8BIMluni")
        (chars,) = struct.unpack_from(">I", extra, idx + 12)
        names.append(extra[idx + 16 : idx + 16 + 2 * chars].decode("utf-16-be"))
        pos += extra_len
    return names


def test_psd_export_layers_and_blender_reads_it(project):
    scene = bpy.context.scene
    bpy.data.objects.remove(bpy.data.objects["Cube"], do_unlink=True)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 64
    scene.render.resolution_y = 48
    scene.render.resolution_percentage = 100
    scene.camera.location = (0, -7, 4)
    scene.camera.rotation_euler = (-scene.camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 4.6
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(0, -0.04, 0.36), segments=24, ring_count=12)
    ball = bpy.context.object
    ball.name = "02_橙球"
    bpy.ops.mesh.primitive_torus_add(major_radius=1.2, minor_radius=0.4, location=(0, 0, 0))
    ring = bpy.context.object
    ring.name = "01_青环"
    bpy.ops.object.select_all(action="DESELECT")
    ring.select_set(True)
    ball.select_set(True)
    scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    result = run("delivery.psd_export", {}, project)
    assert result.ok, result.message
    psd = Path(result.outputs["path"])
    assert psd_layers(psd) == ["01_青环", "02_橙球"]
    manifest = json.loads((psd.parent / "manifest.json").read_text(encoding="utf8"))
    assert manifest["layers_bottom_first"] == ["01_青环", "02_橙球"]
    preview = bpy.data.images.load(str(psd), check_existing=False)
    assert tuple(preview.size) == (64, 48)
    bpy.data.images.remove(preview)


def test_exr_export_channels(project):
    from mrelay.delivery import logic

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.resolution_x = scene.render.resolution_y = 32
    scene.render.resolution_percentage = 100
    for depth in ("16", "32"):
        result = run("delivery.exr_export", {"depth": depth}, project)
        assert result.ok, result.message
        channels = logic.exr_channels(Path(result.outputs["path"]))
        assert channels["ViewLayer.Combined.R"] == ("HALF" if depth == "16" else "FLOAT")
        assert not logic.missing_passes(channels)


def test_exchange_live2d_and_obj_roundtrip(project):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.resolution_x = scene.render.resolution_y = 32
    scene.render.resolution_percentage = 100
    cube = scene.objects.get("Cube") or next(o for o in scene.objects if o.type == "MESH")
    cube.name = "01_背面"
    bpy.ops.object.select_all(action="DESELECT")
    cube.select_set(True)
    result = run("delivery.exchange_export", {"target": "Houdini"}, project)
    assert result.ok, result.message
    folder = Path(result.outputs["path"]).parent
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    assert manifest["objects"] == [cube.name]
    assert Path(result.outputs["path"]).read_text(encoding="utf8").count("\no ") == 1
    live = run("delivery.exchange_export", {"target": "Live2D"}, project)
    assert live.ok, live.message
    live_folder = Path(live.outputs["path"]).parent
    assert json.loads((live_folder / "manifest.json").read_text(encoding="utf8"))["layers_bottom_first"] == [
        cube.name
    ]


def test_human_writes_are_confined_too(project, tmp_path):
    result = run("delivery.psd_export", {"directory": str(tmp_path / "psd")}, project, actor="human")
    assert not result.ok and "outside the project folder" in result.message
