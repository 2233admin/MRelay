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


@pytest.fixture(scope="module", autouse=True)
def fresh_module(request, tmp_path_factory):
    """Each test module starts from the factory scene with its own project folder."""
    prefs = request.getfixturevalue("enabled")
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    root = tmp_path_factory.mktemp("project")
    prefs.project_root = str(root)
    yield
