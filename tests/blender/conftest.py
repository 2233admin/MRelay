import sys
from pathlib import Path

import pytest

bpy = pytest.importorskip("bpy")
import addon_utils  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


@pytest.fixture(scope="session")
def enabled(tmp_path_factory):
    mod = addon_utils.enable("mrelay", default_set=True, handle_error=None)
    assert mod is not None
    prefs = bpy.context.preferences.addons["mrelay"].preferences
    prefs.project_root = str(tmp_path_factory.mktemp("project"))
    yield prefs
    addon_utils.disable("mrelay")
