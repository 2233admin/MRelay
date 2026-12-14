"""Run with Blender's Python: `python -m pytest tests/blender` inside an env that has the bpy 5.3 wheel."""

import sys
from pathlib import Path

import pytest

bpy = pytest.importorskip("bpy")
import addon_utils  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def enabled(tmp_path_factory):
    sys.path.insert(0, str(REPO / "src"))
    mod = addon_utils.enable("mrelay", default_set=True, handle_error=None)
    assert mod is not None
    prefs = bpy.context.preferences.addons["mrelay"].preferences
    prefs.project_root = str(tmp_path_factory.mktemp("project"))
    yield prefs
    addon_utils.disable("mrelay")


def test_operator_generated_and_runs(enabled, tmp_path):
    target = tmp_path / "new_root"
    assert bpy.ops.mrelay.project_set_root(root=str(target)) == {"FINISHED"}
    assert Path(enabled.project_root) == target.resolve()
    log = target / ".mrelay" / "runs.jsonl"
    assert not log.exists() or "project.set_root" in log.read_text()


def test_panel_registered(enabled):
    assert hasattr(bpy.types, "MRELAY_PT_main")


def test_online_access_off_blocks_remote(enabled):
    from mrelay.blender import prefs
    from mrelay.core import egress

    enabled.remote_hosts = "api.example.com"
    policy = prefs.egress_policy()
    if bpy.app.online_access:
        pytest.skip("online access enabled in this build")
    with pytest.raises(egress.EgressDenied, match="online access"):
        egress.request(policy, "GET", "https://api.example.com/", feature="t")
