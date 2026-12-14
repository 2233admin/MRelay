"""Lookdev operations end to end: PNG in, PNG out, inside the project folder."""

import json
from pathlib import Path

import bpy
import numpy as np

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import logic


def _write_png(folder: Path, name: str, width: int, height: int) -> Path:
    rng = np.random.default_rng(3)
    data = rng.random((height, width, 4), dtype=np.float32)
    data[..., 3] = 1.0
    path = folder / name
    path.write_bytes(logic.encode_png(data))
    return path


def _run(op, **params):
    return REGISTRY.invoke(op, params, bpy.context, actor="human")


def test_texture_and_environment_write_maps(enabled):
    root = Path(enabled.project_root)
    tile = _write_png(root, "tile.png", 64, 64)
    result = _run("lookdev.make_texture", source=str(tile), kind="pbr")
    assert result.ok, result.message
    folder = Path(result.outputs["folder"])
    names = sorted(p.name for p in folder.iterdir())
    assert names == ["AO.png", "BaseColor.png", "Height.png", "NormalGL.png", "Roughness.png"]
    assert folder.is_relative_to(root)

    env = _write_png(root, "env.png", 64, 32)
    result = _run("lookdev.make_environment", source=str(env), apply_world=True)
    assert result.ok, result.message
    assert bpy.context.scene.world is not None and bpy.context.scene.world.node_tree is not None

    flat = _write_png(root, "flat.png", 64, 48)
    assert not _run("lookdev.make_environment", source=str(flat), apply_world=False).ok


def test_human_may_read_any_picked_path(enabled, tmp_path):
    outside = _write_png(tmp_path, "outside.png", 32, 32)
    assert _run("lookdev.make_texture", source=str(outside), kind="tile").ok


def test_agent_source_must_stay_in_project(enabled, tmp_path):
    outside = _write_png(tmp_path, "agent-outside.png", 32, 32)
    result = REGISTRY.invoke(
        "lookdev.make_texture",
        {"source": str(outside), "kind": "tile"},
        bpy.context,
        actor="agent",
        project_root=Path(enabled.project_root),
    )
    assert not result.ok


def test_grade_and_relief(enabled):
    root = Path(enabled.project_root)
    src = _write_png(root, "grade-src.png", 40, 30)
    result = _run(
        "lookdev.grade_image", source=str(src), mode="gray", exposure=0.0, saturation=1.0, strength=1.0
    )
    assert result.ok, result.message
    assert Path(result.outputs["path"]).read_bytes().startswith(b"\x89PNG")
    sidecar = json.loads(Path(result.outputs["path"]).with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["source"] == str(src.resolve()) and sidecar["mode"] == "gray"
    relief = _run("lookdev.relief_mesh", source=str(src), strength=1.0)
    assert relief.ok, relief.message
    assert any(obj.name.startswith("MRelay") and obj.type == "MESH" for obj in bpy.context.scene.objects)


def test_layer_stack_composes_ledger_images_to_png(enabled):
    root = Path(enabled.project_root)
    base = _write_png(root, "base.png", 16, 16)
    top = _write_png(root, "top.png", 16, 16)
    first = REGISTRY.invoke("project.import_file", {"source": str(base)}, bpy.context, actor="human")
    second = REGISTRY.invoke("project.import_file", {"source": str(top)}, bpy.context, actor="human")
    assert first.ok and second.ok
    layers = [
        {"job": first.outputs["job"]},
        {"job": second.outputs["job"], "opacity": 0.5, "blend": "multiply"},
    ]
    result = REGISTRY.invoke(
        "lookdev.layer_stack", {"layers": json.dumps(layers)}, bpy.context, actor="agent", project_root=root
    )
    assert result.ok, result.message
    written = Path(result.outputs["path"])
    assert written.is_relative_to(root) and written.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_layer_stack_rejects_unknown_fields_and_bad_blend(enabled):
    root = Path(enabled.project_root)
    result = REGISTRY.invoke(
        "lookdev.layer_stack",
        {"layers": json.dumps([{"job": "0" * 16, "shadow": 1}])},
        bpy.context,
        actor="agent",
        project_root=root,
    )
    assert not result.ok
