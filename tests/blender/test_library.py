"""Asset library operations inside Blender: thumbnails, drop, export and bundle, rename, theme, autosave."""

import json
from pathlib import Path
from types import SimpleNamespace

import bpy
import pytest
from mathutils import Vector

from mrelay.core.ops import REGISTRY
from mrelay.project import library, logic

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


def _png(path: Path, size=(40, 20)):
    image = bpy.data.images.new("T", width=size[0], height=size[1])
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)
    return path


def _run(ident, values, actor="human", root=None):
    return REGISTRY.invoke(ident, values, bpy.context, actor=actor, project_root=root)


def _ingest_file(enabled, name, writer):
    root = Path(enabled.project_root)
    (root / "inbox").mkdir(exist_ok=True)
    path = root / "inbox" / name
    writer(path)
    assert bpy.ops.mrelay.project_ingest_inbox() == {"FINISHED"}
    return next(r["id"] for r in library.records(root) if r["name"] == name)


def test_operations_are_registered_with_agent_gating():
    for ident in ("library.list", "library.favorite", "library.tag", "library.thumbnail", "library.export"):
        assert REGISTRY.get(ident).id == ident
    assert REGISTRY.get("library.purge").agent is False
    assert REGISTRY.get("library.purge").effect == "destructive"
    assert REGISTRY.get("library.drop").agent is False


def test_file_handler_accepts_view3d_drops_only(enabled):
    handler = bpy.types.MRELAY_FH_asset_drop
    assert handler.bl_import_operator == "mrelay.asset_file_drop"
    assert ".glb" in handler.bl_file_extensions.split(";")
    assert handler.poll_drop(SimpleNamespace(area=SimpleNamespace(type="VIEW_3D"))) is True
    assert handler.poll_drop(SimpleNamespace(area=SimpleNamespace(type="NODE_EDITOR"))) is False


def test_favourites_tags_remove_restore_and_purge(enabled):
    ident = _ingest_file(enabled, "fav.png", lambda p: _png(p))
    assert _run("library.favorite", {"ids": ident, "favorite": True}).ok
    assert _run("library.tag", {"ids": ident, "tags": "wood, oak", "mode": "add"}).ok
    listed = _run("library.list", {"scope": "live"}).outputs["assets"]
    row = next(a for a in listed if a["id"] == ident)
    assert row["favorite"] is True and row["tags"] == ["wood", "oak"]
    assert _run("library.remove", {"ids": ident}).ok
    assert _run("library.list", {"scope": "removed"}).outputs["assets"][0]["id"] == ident
    assert _run("library.restore", {"ids": ident}).ok
    assert _run("library.remove", {"ids": ident}).ok
    root = Path(enabled.project_root)
    folder = root / "jobs" / ident
    assert folder.exists()
    purge = REGISTRY.invoke("library.purge", {"ids": ident}, bpy.context, actor="agent", project_root=root)
    assert not purge.ok  # purge is human only
    assert not _run("library.purge", {"ids": ident}).ok  # needs the explicit confirmation
    assert _run("library.purge", {"ids": ident, "confirm": True}).ok
    assert not folder.exists()


def test_thumbnail_scales_image_and_renders_model(enabled):
    image_id = _ingest_file(enabled, "thumb.png", lambda p: _png(p, size=(400, 100)))
    result = _run("library.thumbnail", {"ids": image_id, "size": 64})
    assert result.ok, result.message
    root = Path(enabled.project_root)
    thumb = root / library.thumb_relpath(image_id)
    assert thumb.is_file()
    check = bpy.data.images.load(str(thumb), check_existing=False)
    try:
        assert tuple(check.size[:]) == (64, 16)
    finally:
        bpy.data.images.remove(check)
    assert library.get(root, image_id)["thumb"] == library.thumb_relpath(image_id)

    model_id = _ingest_file(enabled, "cube.obj", lambda p: p.write_text(OBJ_CUBE, encoding="utf-8"))
    rendered = _run("library.thumbnail", {"ids": model_id, "size": 48})
    assert rendered.ok, rendered.message
    assert (root / library.thumb_relpath(model_id)).stat().st_size > 0
    assert not [o for o in bpy.data.objects if o.name.startswith("MRelay thumbnail")]


def test_video_thumbnail_needs_registered_ffmpeg(enabled):
    video_id = _ingest_file(enabled, "clip.mp4", lambda p: p.write_bytes(b"not really a video"))
    result = _run("library.thumbnail", {"ids": video_id})
    assert not result.ok and "ffmpeg" in result.message


def test_rename_batch_conflicts_then_undo(enabled):
    first = _ingest_file(enabled, "one.png", lambda p: _png(p))
    second = _ingest_file(enabled, "two.png", lambda p: _png(p))
    result = _run("library.rename", {"pattern": "frame-{n:02d}", "ids": f"{first},{second}"})
    assert result.ok, result.message
    root = Path(enabled.project_root)
    assert library.get(root, first)["name"] == "frame-01"
    assert library.get(root, second)["name"] == "frame-02"
    undo = _run("library.rename_undo", {"batch": result.outputs["batch"]})
    assert undo.ok and library.get(root, first)["name"] == "one.png"


def test_export_zip_then_bundle_import_into_another_project(enabled, tmp_path):
    ident = _ingest_file(enabled, "bundle.png", lambda p: _png(p))
    _run("library.tag", {"ids": ident, "tags": "hero", "mode": "set"})
    _run("library.favorite", {"ids": ident, "favorite": True})
    exported = _run("library.export", {"ids": ident, "mode": "ZIP"})
    assert exported.ok, exported.message
    zip_path = Path(exported.outputs["path"])
    assert zip_path.is_file() and zip_path.is_relative_to(Path(enabled.project_root))

    other = tmp_path / "other-project"
    (other / "inbox").mkdir(parents=True)
    unrelated = _png(other / "inbox" / "unrelated.png")
    previous = enabled.project_root
    enabled.project_root = str(other)
    try:
        imported = REGISTRY.invoke(
            "library.bundle_import", {"source": str(zip_path)}, bpy.context, actor="human"
        )
        assert imported.ok, imported.message
        restored = next(r for r in library.records(other) if r["name"] == "bundle.png")
        assert restored["favorite"] is True and restored["tags"] == ["hero"]
        assert [r["name"] for r in library.records(other)] == ["bundle.png"]
        assert unrelated.is_file()
        pending = [p.name for p in library.pending_inbox(other)]
        assert pending == ["unrelated.png"], pending
    finally:
        enabled.project_root = previous


def test_drop_image_and_mesh_into_scene(enabled):
    root = Path(enabled.project_root)
    png = _png(root / "dropped.png")
    before = len(bpy.data.objects)
    assert _run("library.drop", {"source": str(png)}).ok
    assert len(bpy.data.objects) == before + 1
    obj = root / "dropped.obj"
    obj.write_text(OBJ_CUBE, encoding="utf-8")
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 0, 0))
    bpy.context.scene.cursor.location = (2.0, 3.0, 5.0)
    result = _run("library.drop", {"source": str(obj)})
    assert result.ok, result.message
    placed = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name.startswith("input")]
    assert placed, [o.name for o in bpy.context.scene.objects]


def _pointer_ray(values=(3.0, 4.0, 10.0), direction=(0.0, 0.0, -1.0)):
    ox, oy, oz = values
    dx, dy, dz = direction
    return {"has_ray": True, "ox": ox, "oy": oy, "oz": oz, "dx": dx, "dy": dy, "dz": dz}


def test_drop_lands_under_pointer_ray_on_ground(enabled):
    root = Path(enabled.project_root)
    obj = root / "pointer.obj"
    obj.write_text(OBJ_CUBE, encoding="utf-8")
    bpy.context.scene.cursor.location = (-7.0, -7.0, 9.0)
    values = {"source": str(obj), **_pointer_ray()}
    result = _run("library.drop", values)
    assert result.ok, result.message
    placed = [bpy.data.objects[name] for name in result.outputs["objects"]]
    assert placed
    xs = [c[0] for o in placed for c in (o.matrix_world @ Vector(corner) for corner in o.bound_box)]
    ys = [c[1] for o in placed for c in (o.matrix_world @ Vector(corner) for corner in o.bound_box)]
    zs = [c[2] for o in placed for c in (o.matrix_world @ Vector(corner) for corner in o.bound_box)]
    assert (min(xs) + max(xs)) / 2 == pytest.approx(3.0, abs=1e-3)
    assert (min(ys) + max(ys)) / 2 == pytest.approx(4.0, abs=1e-3)
    assert min(zs) == pytest.approx(0.0, abs=1e-3)


def test_drop_without_pointer_in_background_uses_cursor(enabled):
    root = Path(enabled.project_root)
    png = _png(root / "cursor.png")
    bpy.context.scene.cursor.location = (2.0, 3.0, 0.0)
    before = set(bpy.data.objects)
    assert _run("library.drop", {"source": str(png)}).ok
    new = [o for o in bpy.data.objects if o not in before]
    assert new and new[0].location.x == pytest.approx(2.0, abs=1e-3)
    assert new[0].location.y == pytest.approx(3.0, abs=1e-3)


def test_drop_refuses_unsupported_file(enabled):
    root = Path(enabled.project_root)
    text = root / "notes.txt"
    text.write_text("hello", encoding="utf-8")
    assert not _run("library.drop", {"source": str(text)}).ok


def test_relink_refuses_path_outside_project_for_agents(enabled, tmp_path):
    root = Path(enabled.project_root)
    result = REGISTRY.invoke(
        "library.relink", {"search": str(tmp_path)}, bpy.context, actor="agent", project_root=root
    )
    assert not result.ok and "outside the project folder" in result.message


def test_theme_plan_assembles_parametric_box(enabled):
    plan = {
        "style": "industrial",
        "slots": [
            {
                "id": "wall",
                "name": "Wall",
                "kind": "model",
                "route": "parametric",
                "recipe": "box",
                "size": [4, 0.2, 3],
            }
        ],
    }
    created = _run("library.theme_create", {"name": "Plant", "plan": json.dumps(plan)})
    assert created.ok, created.message
    assembled = _run("library.theme_assemble", {"collection": created.outputs["collection"], "slot": "wall"})
    assert assembled.ok, assembled.message
    obj = bpy.data.objects[assembled.outputs["object"]]
    dims = Vector(obj.dimensions)
    assert dims.x == pytest.approx(4.0, abs=1e-5) and dims.z == pytest.approx(3.0, abs=1e-5)


def test_autosave_writes_recovery_copy_inside_project(enabled):
    root = Path(enabled.project_root)
    result = _run("library.autosave", {})
    assert result.ok, result.message
    written = Path(result.outputs["path"])
    assert written.is_file() and written.is_relative_to(root / ".mrelay" / "autosave")


def test_prompt_references_resolve_names(enabled):
    ident = _ingest_file(enabled, "Oak Chair.png", lambda p: _png(p))
    result = _run("library.prompt_refs", {"text": "a room with @{oak chair}, @missing", "limit": 1})
    assert result.ok
    assert result.outputs["refs"][0]["id"] == ident
    assert result.outputs["unresolved"] == ["missing"]
    assert result.outputs["limit"] == "ok"


def test_logic_ids_are_exact(enabled):
    assert logic.job_folder(Path(enabled.project_root), "a" * 16).name == "a" * 16
