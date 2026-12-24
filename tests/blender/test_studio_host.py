"""MRelay falls back to its own panels when the Studio cannot load; these tests make that a failure."""

from pathlib import Path

import bpy
import pytest


@pytest.fixture(autouse=True)
def studio(enabled):
    import mrelay

    assert mrelay._infheart is not None, "Studio did not load; see the traceback above"


def test_studio_and_backend_are_registered():
    assert bpy.ops.bas.open_ai_studio.get_rna_type()
    for name in ("mrelay", "mr_studio", "mr_run", "mrelay_ui"):
        assert hasattr(bpy.types.WindowManager, name), name
    for name in ("MRELAY_PT_studio", "MRELAY_PT_plan", "MRELAY_STUDIO_OT_workspace"):
        assert hasattr(bpy.types, name), name


def test_backend_panels_fold_under_one_parent():
    from mrelay.infheart.native.production.shots import MR_PT_shots

    assert MR_PT_shots.bl_parent_id == "MRELAY_PT_studio"
    assert "DEFAULT_CLOSED" in MR_PT_shots.bl_options


def test_backend_reads_the_host_preferences(enabled):
    from mrelay.infheart.native.production import studio
    from mrelay.infheart.src.acp_settings import native_command

    assert studio._HOST_ID == "mrelay"
    assert enabled.mr_external == "builtin"
    assert native_command(enabled) == ("", "[]")
    enabled.mr_external = "claude"
    assert native_command(enabled)[0].endswith("npx")
    enabled.mr_external = "builtin"


def test_agent_sees_the_modeling_tools_and_skill():
    from types import SimpleNamespace

    from mrelay.infheart.native.mcp.studio_tools import StudioTools
    from mrelay.infheart.src.studio.agent.skills import registry

    tools = StudioTools(lambda: True, None).get_openai_tools(SimpleNamespace(interaction_mode="execute"))
    names = {t["function"]["name"] for t in tools}
    assert {"mrelay_pipeline_gate", "mrelay_model_step", "mrelay_production"} <= names
    assert "agent_skills" in Path(registry.__file__).read_text(encoding="utf-8")
