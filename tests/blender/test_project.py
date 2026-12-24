from pathlib import Path

import bpy
import pytest
from bpy_extras import anim_utils
from mathutils import Vector

from mrelay.core.ops import REGISTRY


def _png(path):
    image = bpy.data.images.new("Inbox", width=8, height=8)
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def test_ingest_then_import_result_as_separate_scene(enabled):
    inbox = Path(enabled.project_root)
    (inbox / "inbox").mkdir(exist_ok=True)
    _png(inbox / "inbox" / "ref.png")
    assert bpy.ops.mrelay.project_ingest_inbox() == {"FINISHED"}
    jobs = REGISTRY.invoke("project.list_jobs", {}, bpy.context, actor="agent").outputs["jobs"]
    assert len(jobs) == 1 and jobs[0]["name"] == "ref.png"
    before = len(bpy.data.scenes)
    assert bpy.ops.mrelay.project_import_result(job=jobs[0]["id"], separate=True) == {"FINISHED"}
    assert len(bpy.data.scenes) == before + 1
    assert bpy.context.window.scene.name.startswith("Relay · ")
    assert any(o.type == "EMPTY" and o.empty_display_type == "IMAGE" for o in bpy.context.scene.objects)


def test_import_rejects_unknown_job(enabled):
    with pytest.raises(RuntimeError):
        bpy.ops.mrelay.project_import_result(job="0" * 16, separate=False)


def test_export_snapshot_needs_selection(enabled):
    bpy.ops.object.select_all(action="DESELECT")
    with pytest.raises(RuntimeError):
        bpy.ops.mrelay.project_snapshot(mode="EXPORT_GLB")


def test_import_file_human_any_path_agent_confined(enabled, tmp_path):
    outside = tmp_path / "pick.png"
    _png(outside)
    assert bpy.ops.mrelay.project_import_file(source=str(outside)) == {"FINISHED"}
    root = Path(enabled.project_root)
    assert any(
        job["name"] == "pick.png"
        for job in REGISTRY.invoke("project.list_jobs", {}, bpy.context, actor="agent").outputs["jobs"]
    )
    result = REGISTRY.invoke(
        "project.import_file", {"source": str(outside)}, bpy.context, actor="agent", project_root=root
    )
    assert not result.ok and "outside the project folder" in result.message


def test_import_result_drops_imported_mesh_in(enabled):
    inbox = Path(enabled.project_root)
    (inbox / "inbox").mkdir(exist_ok=True)
    (inbox / "inbox" / "tri.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    assert bpy.ops.mrelay.project_ingest_inbox() == {"FINISHED"}
    jobs = REGISTRY.invoke("project.list_jobs", {}, bpy.context, actor="agent").outputs["jobs"]
    job = next(j["id"] for j in jobs if j["name"] == "tri.obj")
    before = set(bpy.context.scene.objects)
    assert bpy.ops.mrelay.project_import_result(job=job, separate=False, drop_in=True) == {"FINISHED"}
    (mesh,) = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    channelbag = anim_utils.animdata_get_channelbag_for_assigned_slot(mesh.animation_data)
    assert [(c.data_path, c.array_index) for c in channelbag.fcurves] == [("location", 2)]


OBJ_CUBE = """v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
f 1 4 3 2
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
"""


def test_place_asset_stands_on_surface_under_cursor(enabled):
    root = Path(enabled.project_root)
    obj_path = root / "cube.obj"
    obj_path.write_text(OBJ_CUBE, encoding="utf-8")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, -1))
    bpy.context.active_object.name = "Floor"
    bpy.context.scene.cursor.location = (0.5, -0.25, 9.0)
    result = REGISTRY.invoke(
        "project.place_asset", {"source": str(obj_path)}, bpy.context, actor="agent", project_root=root
    )
    assert result.ok, result.message
    placed = [bpy.data.objects[name] for name in result.outputs["objects"]]
    low = min((ob.matrix_world @ Vector(c)).z for ob in placed for c in ob.bound_box)
    assert abs(low) < 1e-5


def test_place_asset_without_surface_rolls_back(enabled):
    root = Path(enabled.project_root)
    obj_path = root / "cube2.obj"
    obj_path.write_text(OBJ_CUBE, encoding="utf-8")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    before = len(bpy.data.objects)
    bpy.context.scene.cursor.location = (100.0, 100.0, 9.0)
    result = REGISTRY.invoke(
        "project.place_asset", {"source": str(obj_path)}, bpy.context, actor="agent", project_root=root
    )
    assert not result.ok and "表面" in result.message
    assert len(bpy.data.objects) == before


def test_place_asset_drop_in_is_skipped_when_not_registered(enabled):
    root = Path(enabled.project_root)
    obj_path = root / "cube3.obj"
    obj_path.write_text(OBJ_CUBE, encoding="utf-8")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, -1))
    bpy.context.scene.cursor.location = (0.5, 0.5, 4.0)
    result = REGISTRY.invoke(
        "project.place_asset",
        {"source": str(obj_path), "drop_in": True},
        bpy.context,
        actor="agent",
        project_root=root,
    )
    assert result.ok and "已加落地动画" in result.message, result.message
