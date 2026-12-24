"""Run with Blender's Python: `python -m pytest tests/blender` inside an env that has the bpy 5.3 wheel."""

from pathlib import Path

import pytest

bpy = pytest.importorskip("bpy")

REPO = Path(__file__).resolve().parents[2]


def test_operator_generated_and_runs(enabled, tmp_path):
    target = tmp_path / "new_root"
    assert bpy.ops.mrelay.project_set_root(root=str(target)) == {"FINISHED"}
    assert Path(enabled.project_root) == target.resolve()
    log = target / ".mrelay" / "runs.jsonl"
    assert not log.exists() or "project.set_root" in log.read_text()


def test_panel_registered(enabled):
    assert hasattr(bpy.types, "MRELAY_PT_project")


def test_online_access_off_blocks_remote(enabled):
    from mrelay.blender import prefs
    from mrelay.core import egress

    enabled.remote_hosts = "api.example.com"
    policy = prefs.egress_policy()
    if bpy.app.online_access:
        pytest.skip("online access enabled in this build")
    with pytest.raises(egress.EgressDenied, match="online access"):
        egress.request(policy, "GET", "https://api.example.com/", feature="t")


def test_every_operation_registers_in_blender(enabled):
    from mrelay.blender.operators import idname
    from mrelay.core.ops import REGISTRY

    missing = [
        op.id for op in REGISTRY.all() if not hasattr(bpy.types, "MRELAY_OT_" + op.id.replace(".", "_"))
    ]
    assert not missing, missing
    assert all(idname(op).count(".") == 1 for op in REGISTRY.all())


def test_tool_schema_exported_for_mcp(enabled):
    import json

    from mrelay.agent import logic
    from mrelay.core.ops import REGISTRY

    schema = Path(enabled.project_root) / ".mrelay" / "tool_schemas.json"
    logic.export_tool_schemas(REGISTRY, schema)
    assert schema.is_file()
    names = {tool["name"] for tool in json.loads(schema.read_text(encoding="utf-8"))["tools"]}
    assert "plan.run_next" in names and "plan.approve" not in names
