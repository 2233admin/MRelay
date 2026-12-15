"""Section six remainder: modification preview, view navigation, theme store, background build."""

import json
import time
from types import SimpleNamespace

import pytest

bpy = pytest.importorskip("bpy")

from mrelay.agent.observe import ops as obs  # noqa: E402
from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402

SPHERE = {"op": "geometry.add_primitive", "params": {"shape": "sphere", "pos_x": 3.0}}


def run(ident, raw=None, actor="human", window=None):
    ctx = SimpleNamespace(scene=bpy.data.scenes["Scene"], window=window, screen=None)
    return REGISTRY.invoke(
        ident,
        raw or {},
        ctx,
        actor=actor,
        log_path=prefs.project_root() / ".mrelay" / "runs.jsonl",
        project_root=prefs.project_root(),
    )


@pytest.fixture(autouse=True)
def fresh(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    yield


def test_preview_reports_changes_and_leaves_scene_and_sandboxes_alone():
    before = {o.name for o in bpy.data.scenes["Scene"].objects}
    result = run("scene.preview_changes", {"steps_json": json.dumps([SPHERE])})
    assert result.ok, result.message
    diff = result.outputs["diff"]
    assert len(diff["added"]) == 1
    assert result.outputs["applied"] is False
    assert {o.name for o in bpy.data.scenes["Scene"].objects} == before
    assert not [s for s in bpy.data.scenes if s.get(obs.SANDBOX)]


def test_preview_sees_modifier_changes_through_digests():
    cube = bpy.data.scenes["Scene"].objects["Cube"]
    cube.modifiers.new("Bevel", "BEVEL").width = 0.1
    step = {"op": "geometry.apply_modifier", "params": {"object": "Cube", "modifier": "Bevel"}}
    result = run("scene.preview_changes", {"steps_json": json.dumps([step])})
    assert result.ok, result.message
    assert "Cube" in result.outputs["diff"]["touched"]
    assert "Bevel" in [m.name for m in cube.modifiers]


def test_preview_refuses_writes_outside_squad_effects():
    step = {"op": "project.save_blend", "params": {}}
    result = run("scene.preview_changes", {"steps_json": json.dumps([step])})
    assert not result.ok


def test_view_frame_is_a_no_op_with_message_in_background():
    result = run("view.frame_object", {"object": "Cube"})
    assert result.ok
    assert result.outputs == {"changed": False} or result.outputs.get("changed") is False
    assert "后台" in result.message


def test_view_workspace_is_a_no_op_without_window():
    result = run("view.workspace", {"name": "Layout"})
    assert result.ok and result.outputs.get("changed") is False


def test_theme_save_load_list_remove_round_trip():
    plan = {
        "style": "Industrial",
        "assumptions": [],
        "slots": [{"id": "module", "name": "Wall", "kind": "model", "route": "parametric", "recipe": "box"}],
        "scenes": [],
    }
    saved = run("theme.save", {"collection": "factory", "plan_json": json.dumps(plan)})
    assert saved.ok, saved.message
    loaded = run("theme.load", {"collection": "factory"})
    assert loaded.outputs["digest"] == saved.outputs["digest"]
    listed = run("theme.list").outputs["collections"]
    assert [row["collection"] for row in listed] == ["factory"]
    assert run("theme.remove", {"collection": "factory"}).ok
    assert run("theme.load", {"collection": "factory"}).ok is False


def test_theme_refuses_an_invalid_plan_and_writes_nothing():
    bad = {
        "style": "x",
        "assumptions": [],
        "slots": [{"id": "a", "name": "A", "kind": "sound"}],
        "scenes": [],
    }
    result = run("theme.save", {"collection": "broken", "plan_json": json.dumps(bad)})
    assert not result.ok
    assert not (prefs.project_root() / ".mrelay" / "themes" / "broken.json").exists()


def test_background_start_needs_a_blender_binary():
    spec = json.dumps(
        {
            "items": [
                {
                    "name": "Cube_bg",
                    "shape": "box",
                    "size": [1, 1, 1],
                    "location": [0, 0, 0],
                    "rotation": [0, 0, 0],
                    "collection": "",
                    "color": None,
                }
            ]
        }
    )
    result = run("background.start", {"spec": spec})
    if bpy.app.binary_path:
        pytest.skip("a real Blender binary is available; see the live test below")
    assert not result.ok
    assert "可执行文件" in result.message


def test_background_build_lands_after_a_real_run():
    binary = bpy.app.binary_path
    if not binary or "blender" not in str(binary).lower():
        pytest.skip("no Blender executable in this environment")
    spec = json.dumps(
        {
            "items": [
                {
                    "name": "BgCube",
                    "shape": "box",
                    "size": [1, 1, 1],
                    "location": [2, 0, 0],
                    "rotation": [0, 0, 0],
                    "collection": "",
                    "color": [0.9, 0.2, 0.2],
                }
            ]
        }
    )
    started = run("background.start", {"spec": spec})
    assert started.ok, started.message
    job = started.outputs["job"]
    state = "running"
    deadline = time.monotonic() + 180
    while state == "running" and time.monotonic() < deadline:
        time.sleep(1)
        state = run("background.status", {"job": job}).outputs["state"]
    assert state == "done"
    landed = run("background.land", {"job": job})
    assert landed.ok and "BgCube" in landed.outputs["objects"]


def test_worker_script_builds_and_saves_a_file(tmp_path):
    """The fixed worker runs under any bpy Python; this exercises its build and save without procenv."""
    import subprocess
    import sys
    from pathlib import Path

    worker = Path(__file__).resolve().parents[2] / "src" / "mrelay" / "agent" / "background" / "worker.py"
    spec = tmp_path / "spec.json"
    out = tmp_path / "result.blend"
    spec.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "name": "BgCube",
                        "shape": "box",
                        "size": [1, 1, 1],
                        "location": [2, 0, 0],
                        "rotation": [0, 0, 0],
                        "collection": "Built",
                        "color": [0.9, 0.2, 0.2],
                    },
                    {
                        "name": "BgRing",
                        "shape": "torus",
                        "size": [1, 1, 1],
                        "location": [0, 2, 0],
                        "rotation": [0, 0, 0],
                        "collection": "",
                        "color": None,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, str(worker), "--", str(spec), str(out)],
        capture_output=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-800:]
    assert out.is_file()
    with bpy.data.libraries.load(str(out), link=False) as (source, _target):
        names = set(source.objects)
        collections = set(source.collections)
    assert {"BgCube", "BgRing"} <= names
    assert "Built" in collections
