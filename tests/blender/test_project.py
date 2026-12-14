import bpy
import pytest

from mrelay.core.ops import REGISTRY


def _png(path):
    image = bpy.data.images.new("Inbox", width=8, height=8)
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def test_ingest_then_import_result_as_separate_scene(enabled):
    inbox = bpy.path.abspath(enabled.project_root) and __import__("pathlib").Path(enabled.project_root)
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
