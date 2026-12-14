from pathlib import Path

import bpy
import pytest
from bpy_extras import anim_utils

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
