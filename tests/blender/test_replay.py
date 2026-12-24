"""Replay playback must not write RNA or fire depsgraph updates on idle or unchanged ticks."""

import importlib.util
import json
from pathlib import Path

import pytest

bpy = pytest.importorskip("bpy")
VIEWER = Path(__file__).resolve().parents[2] / "src" / "mrelay" / "automation" / "viewer.py"


def load_viewer_module():
    spec = importlib.util.spec_from_file_location("mrelay_viewer_under_test", VIEWER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_replay(folder: Path, count: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(count):
        name = f"{folder.parent.name}-R{index}"
        scene = bpy.data.scenes.new(name)
        target = folder / f"{index:04}.blend"
        bpy.data.libraries.write(str(target), {scene}, fake_user=True)
        rows.append({"scene": name, "role": f"step{index}", "file": target.name})
        bpy.data.scenes.remove(scene)
    (folder / "frames.json").write_text(json.dumps(rows), encoding="utf-8")


def test_idle_ticks_do_not_touch_depsgraph(enabled, tmp_path):
    module = load_viewer_module()
    build_replay(tmp_path / "replay", 4)
    viewer = module.Viewer(tmp_path / "replay")
    viewer.show(0)
    calls = []

    def count(scene, depsgraph):
        calls.append(1)

    bpy.app.handlers.depsgraph_update_post.append(count)
    try:
        # Paused: advance must return None and never write anything.
        viewer.slot()["paused"] = True
        before = len(calls)
        results = [viewer.advance() for _ in range(200)]
        assert results == [None] * 200
        assert len(calls) == before

        # Playing but not yet due: the timer waits for the deadline instead of polling.
        viewer.slot()["paused"] = False
        viewer.slot()["deadline"] = module.time.monotonic() + 3600
        before = len(calls)
        waits = [viewer.advance() for _ in range(200)]
        assert all(wait is not None and wait > 0 for wait in waits)
        assert len(calls) == before

        # Finished: the timer stops itself.
        viewer.show(len(viewer.frames) - 1)
        viewer.slot()["deadline"] = 0.0
        assert viewer.advance() is None
        assert viewer.slot()["paused"] is True
    finally:
        bpy.app.handlers.depsgraph_update_post.remove(count)


def test_playback_steps_once_per_deadline(enabled, tmp_path):
    module = load_viewer_module()
    build_replay(tmp_path / "replay", 3)
    viewer = module.Viewer(tmp_path / "replay")
    viewer.show(0)
    for expected in (1, 2):
        viewer.slot()["deadline"] = 0.0
        assert viewer.advance() is not None
        assert viewer.slot()["index"] == expected
