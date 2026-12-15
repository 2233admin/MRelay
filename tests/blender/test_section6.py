"""Section 六 remainder against a real Blender session: tidy, image checks, node graphs, build, add-ons."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.geometry.ops import build_mesh  # noqa: E402


def run(ident, raw=None, *, actor="human"):
    ctx = SimpleNamespace(scene=bpy.context.scene, window=None)
    return REGISTRY.invoke(
        ident,
        raw or {},
        ctx,
        actor=actor,
        log_path=prefs.project_root() / ".mrelay" / "runs.jsonl",
        project_root=prefs.project_root(),
    )


@pytest.fixture(autouse=True)
def factory_scene(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    yield


def _mesh_object(name, verts, location=(0, 0, 0)):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], [])
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    return obj


def test_tidy_recentres_stray_origin_and_keeps_world_position():
    cube = [(x, y, z) for x in (5, 6) for y in (5, 6) for z in (5, 6)]
    obj = _mesh_object("Stray", cube)
    before = [tuple(obj.matrix_world @ v.co) for v in obj.data.vertices]
    out = run("scene.tidy", {"objects": "Stray"})
    assert out.ok and out.outputs["centred"] == ["Stray"]
    after = [tuple(obj.matrix_world @ v.co) for v in obj.data.vertices]
    assert np.allclose(before, after, atol=1e-5)
    local = np.array([tuple(v.co) for v in obj.data.vertices])
    assert np.allclose(local.mean(axis=0), 0, atol=1e-5)


def test_tidy_keeps_origin_on_the_box():
    _mesh_object("Hinge", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    out = run("scene.tidy", {"objects": "Hinge"})
    assert out.outputs["centred"] == []


def test_tidy_groups_a_holder_of_parts_and_skips_imported_ones():
    holder = bpy.data.objects.new("Holder", None)
    bpy.context.scene.collection.objects.link(holder)
    for name in ("A", "B"):
        part = _mesh_object(name, [(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        part.parent = holder
    out = run("scene.tidy", {"objects": "Holder"})
    assert out.outputs["grouped"] == ["Holder"]
    assert holder.get("mrelay_group") is True
    again = run("scene.tidy", {"objects": "Holder"})
    assert again.outputs["grouped"] == []


def test_image_inspect_reports_size_and_content_box(tmp_path):
    img = bpy.data.images.new("Probe", width=8, height=6, alpha=True)
    px = np.zeros((6, 8, 4), dtype=np.float32)
    px[2:4, 1:5] = (1, 0, 0, 1)
    img.pixels.foreach_set(np.flipud(px).reshape(-1))
    path = prefs.project_root() / "probe.png"
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    out = run("image.inspect", {"path": str(path)})
    assert out.ok
    assert out.outputs["size"] == [8, 6]
    assert out.outputs["content_box"] == {"x": 1, "y": 2, "width": 4, "height": 2}
    assert out.outputs["touches_edges"] == []


def test_image_compare_crop_matches_its_own_crop(tmp_path):
    img = bpy.data.images.new("Src", width=10, height=10, alpha=True)
    rng = np.random.default_rng(0)
    px = rng.random((10, 10, 4), dtype=np.float32)
    px[..., 3] = 1.0
    img.pixels.foreach_set(np.flipud(px).reshape(-1))
    src = prefs.project_root() / "src.png"
    img.filepath_raw = str(src)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    out = run(
        "image.compare_crop",
        {"source": str(src), "crop": str(src), "x": 0, "y": 0, "width": 10, "height": 10},
    )
    assert out.ok and out.outputs["match"] is True


def test_nodes_read_and_edit_a_material_as_one_undoable_batch():
    mat = bpy.data.materials.new("Paint")
    ops = [
        {"op": "add_node", "type": "ShaderNodeRGB", "name": "Colour"},
        {"op": "set_inputs", "node": "Colour", "inputs": {}}
        if False
        else {"op": "remove_node", "node": "Colour"},
        {"op": "add_node", "type": "ShaderNodeRGB", "name": "Colour"},
    ]
    out = run("nodes.edit", {"kind": "material", "name": "Paint", "operations": json.dumps(ops)})
    assert out.ok, out.message
    names = {n.name for n in mat.node_tree.nodes}
    assert "Colour" in names
    read = run("nodes.read", {"kind": "material", "name": "Paint"})
    assert any(n["name"] == "Colour" for n in read.outputs["nodes"])


def test_nodes_edit_sets_values_and_links_and_reports_partial_failure():
    mat = bpy.data.materials.new("Link")
    ops = [
        {"op": "add_node", "type": "ShaderNodeMixRGB", "name": "Mix"},
        {"op": "set_inputs", "node": "Mix", "inputs": {"Fac": 0.25}},
        {
            "op": "link",
            "from_node": "Principled BSDF",
            "from_socket": "BSDF",
            "to_node": "Mix",
            "to_socket": "Color1",
        },
    ]
    assert run("nodes.edit", {"kind": "material", "name": "Link", "operations": json.dumps(ops)}).ok
    assert mat.node_tree.nodes["Mix"].inputs["Fac"].default_value == pytest.approx(0.25)
    bad = [{"op": "add_node", "type": "ShaderNodeMixRGB", "name": "X"}, {"op": "remove_node", "node": "Nope"}]
    out = run("nodes.edit", {"kind": "material", "name": "Link", "operations": json.dumps(bad)})
    assert not out.ok and "第 1 项失败" in out.message


def test_nodes_reject_python_and_unknown_types():
    bpy.data.materials.new("Safe")
    bad = [{"op": "add_node", "type": "ShaderNodeDoesNotExist", "name": "x"}]
    out = run("nodes.edit", {"kind": "material", "name": "Safe", "operations": json.dumps(bad)})
    assert not out.ok
    assert run("nodes.edit", {"kind": "material", "name": "Safe", "operations": "exec(1)"}).ok is False


def test_build_validate_then_apply_creates_collections_and_materials():
    spec = {
        "items": [
            {
                "name": "Wall",
                "shape": "box",
                "size": [4, 0.2, 3],
                "location": [0, 0, 1.5],
                "collection": "Walls",
            },
            {
                "name": "Ball",
                "shape": "sphere",
                "size": [1, 1, 1],
                "location": [2, 0, 0.5],
                "color": [1, 0.2, 0.1],
            },
        ]
    }
    raw = {"spec": json.dumps(spec)}
    assert run("build.validate", raw).outputs["count"] == 2
    out = run("build.apply", raw)
    assert out.ok, out.message
    wall = bpy.data.objects["Wall"]
    assert "Walls" in [c.name for c in wall.users_collection]
    assert bpy.data.objects["Ball"].data.materials
    again = run("build.apply", raw)
    assert not again.ok and "同名" in again.message


def test_build_mesh_reuses_geometry_shapes():
    mesh = bpy.data.meshes.new("Torus")
    build_mesh(mesh, "torus", (2, 2, 0.5))
    assert len(mesh.vertices) > 0


def test_scene_addons_lists_read_only_and_enabled_filter():
    everything = run("scene.addons").outputs["addons"]
    enabled = run("scene.addons", {"enabled_only": True}).outputs["addons"]
    assert all({"module", "name", "version", "enabled"} <= set(row) for row in everything)
    assert {row["module"] for row in enabled} <= {row["module"] for row in everything}
    assert all(row["enabled"] for row in enabled)
