"""Scene context and scene tools against a real Blender session (background mode)."""

from types import SimpleNamespace

import pytest

bpy = pytest.importorskip("bpy")

from mrelay.agent.scene_context import ops as sc  # noqa: E402
from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402

WORK = "Scene"


def work():
    return bpy.data.scenes[WORK]


def run(ident, raw=None):
    ctx = SimpleNamespace(scene=work(), window=None)
    return REGISTRY.invoke(
        ident,
        raw or {},
        ctx,
        actor="human",
        log_path=prefs.project_root() / ".mrelay" / "runs.jsonl",
        project_root=prefs.project_root(),
    )


@pytest.fixture(autouse=True)
def factory_scene(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    yield


def test_context_header_names_scene_and_selection():
    out = run("scene.context").outputs
    assert "Scene" in out["prompt"] and out["prompt"].startswith("# Blender session")
    assert out["fields"]["scene_name"] == WORK
    assert out["fields"]["object_count"] == len(work().objects)


def test_object_tree_pages_cover_all_rows():
    total = None
    seen, offset = [], 0
    while True:
        out = run("observe.objects", {"offset": offset, "limit": 2}).outputs
        total = out["total"]
        seen.extend(r["object"] for r in out["rows"])
        if out["next_offset"] >= total:
            break
        offset = out["next_offset"]
    assert len(seen) == total
    assert {"Cube", "Light", "Camera"} <= set(seen)


def test_object_detail_lists_modifiers_and_children():
    cube = work().objects["Cube"]
    mod = cube.modifiers.new("Bevel", "BEVEL")
    mod.width = 0.05
    mod.segments = 3
    detail = run("observe.object_detail", {"object": "Cube"}).outputs
    assert detail["type"] == "MESH" and detail["children_count"] == 0
    assert detail["modifiers"][0]["type"] == "BEVEL"
    assert "width=0.05" in detail["modifiers"][0]["summary"]


def test_object_detail_unknown_object_is_error():
    result = run("observe.object_detail", {"object": "Nope"})
    assert result.ok is False and "没有物体" in result.message


def test_window_layout_background_has_no_windows():
    result = run("observe.window_layout")
    assert result.ok is True and isinstance(result.outputs["areas"], list)


def test_settings_round_trip_and_reject_bad_range():
    assert run("scene.settings").outputs["frame_end"] == work().frame_end
    assert run("scene.set_settings", {"frame_end": 120}).ok is True
    assert work().frame_end == 120
    bad = run("scene.set_settings", {"frame_start": 200, "frame_end": 10})
    assert bad.ok is False and "before frame_start" in bad.message
    assert work().frame_end == 120


def test_render_engine_must_be_a_known_enum():
    result = run("scene.set_settings", {"render_engine": "NOT_AN_ENGINE"})
    assert result.ok is False
    engine = sc._engines()[0]
    assert run("scene.set_settings", {"render_engine": engine}).ok is True


def test_collection_new_move_and_remove_keep_objects():
    assert run("scene.collection_new", {"name": "Props"}).ok is True
    assert run("scene.collection_move", {"objects": "Cube", "collection": "Props"}).ok is True
    props = bpy.data.collections["Props"]
    assert "Cube" in [o.name for o in props.objects]
    assert "Cube" not in [o.name for o in work().collection.objects]
    removed = run("scene.collection_remove", {"name": "Props"})
    assert removed.ok is True and "Props" not in bpy.data.collections
    assert "Cube" in [o.name for o in work().collection.objects]


def test_scene_collection_cannot_be_removed():
    result = run("scene.collection_remove", {"name": work().collection.name})
    assert result.ok is False


def test_find_matches_name_and_type():
    names = {m["name"] for m in run("scene.find", {"query": "cu"}).outputs["matches"]}
    assert names == {"Cube"}
    lights = run("scene.find", {"type": "LIGHT"}).outputs["matches"]
    assert [m["name"] for m in lights] == ["Light"]


def test_apply_modifier_changes_mesh_and_removes_modifier():
    cube = work().objects["Cube"]
    before = len(cube.data.vertices)
    cube.modifiers.new("Bevel", "BEVEL").width = 0.1
    result = run("geometry.apply_modifier", {"object": "Cube", "modifier": "Bevel"})
    assert result.ok is True, result.message
    assert len(cube.modifiers) == 0
    assert len(cube.data.vertices) > before


def test_blend_summary_counts_and_no_missing_files():
    out = run("project.blend_summary").outputs
    assert out["counts"]["objects"] >= 3
    assert out["missing"] == []
